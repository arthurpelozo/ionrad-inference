"""Prepare, run, resume, and aggregate the publication-gated IonRad v3.1 grid.

The Sobol design and emulator use the six coordinates that uniquely generate
the baseline Cloudy model.  BPASS burst age and stellar metallicity remain
latent source-generator coordinates; photon-hardness ratios are derived from
posterior draws and are never substituted for the full source SED.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import qmc

from production_grid_v2 import (
    LINE_SPECS,
    TARGET_NUMERATORS,
    line_list_text,
    parse_composition,
    parse_lines,
    sha256_file,
)
from provenance_v3 import atomic_replace, file_sha256, verify_manifest
from source_hardness_v3 import HardnessInterpolator


GENERATOR_FEATURES = [
    "oh12",
    "logU",
    "logNO",
    "lognH",
    "source_logAgeYr",
    "stellar_logZ_absolute",
]
EMULATOR_FEATURES = GENERATOR_FEATURES.copy()
TIMEOUT_RETRY_MULTIPLIER = 3


def load_config(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != 3:
        raise ValueError("IonRad v3.1 requires configuration schema_version 3.")
    return value


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    atomic_replace(temporary, path)


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def _sobol(power: int, seed: int, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    sampler = qmc.Sobol(d=len(lower), scramble=True, seed=seed)
    return qmc.scale(sampler.random_base2(m=power), lower, upper)


def design_frame(config: dict) -> pd.DataFrame:
    grid = config["grid"]
    axes = grid["axes"]
    design = grid["design"]
    lower = np.asarray([axes[name][0] for name in GENERATOR_FEATURES], dtype=float)
    upper = np.asarray([axes[name][1] for name in GENERATOR_FEATURES], dtype=float)
    train = _sobol(int(design["training_sobol_power"]), int(design["training_seed"]), lower, upper)
    if design.get("include_center_and_axis_anchors", True):
        center = (lower + upper) / 2
        anchors = [center]
        for axis in range(len(lower)):
            for endpoint in (lower[axis], upper[axis]):
                point = center.copy()
                point[axis] = endpoint
                anchors.append(point)
        train = np.vstack((train, anchors))
    validation = _sobol(
        int(design["validation_sobol_power"]), int(design["validation_seed"]), lower, upper
    )
    recovery = _sobol(
        int(design["recovery_sobol_power"]), int(design["recovery_seed"]), lower, upper
    )
    blocks = []
    for role, purpose, values in (
        ("training", "training_or_cell_holdout", train),
        ("validation", "emulator_validation", validation),
        ("validation", "posterior_recovery", recovery),
    ):
        block = pd.DataFrame(values, columns=GENERATOR_FEATURES)
        block.insert(0, "role", role)
        block.insert(1, "validation_purpose", purpose)
        blocks.append(block)
    frame = pd.concat(blocks, ignore_index=True).drop_duplicates(GENERATOR_FEATURES)
    source = HardnessInterpolator.from_csv(Path(config["paths"]["source_hardness_table"]))
    hardness = source.evaluate(frame.source_logAgeYr.to_numpy(), frame.stellar_logZ_absolute.to_numpy())
    frame["h_He"] = hardness.h_He.to_numpy()
    frame["h_Oplus"] = hardness.h_Oplus.to_numpy()
    frame["h_Neplus"] = hardness.h_Neplus.to_numpy()
    frame["h_Heplus"] = hardness.h_Heplus.to_numpy()
    for name, bounds in config["grid"]["derived_hardness_bounds"].items():
        low, high = map(float, bounds)
        if not frame[name].between(low, high, inclusive="both").all():
            raise RuntimeError(
                f"Physical BPASS design leaves configured derived {name} bounds."
            )
    counters = {"training": 0, "validation": 0}
    identifiers = []
    for role in frame.role:
        prefix = "tr" if role == "training" else "va"
        identifiers.append(f"{prefix}{counters[role]:05d}")
        counters[role] += 1
    frame.insert(0, "model_id", identifiers)
    return frame.reset_index(drop=True)


def expected_counts(config: dict) -> dict[str, int]:
    design = config["grid"]["design"]
    anchors = 1 + 2 * len(GENERATOR_FEATURES) if design.get("include_center_and_axis_anchors", True) else 0
    return {
        "training": 2 ** int(design["training_sobol_power"]) + anchors,
        "validation": 2 ** int(design["validation_sobol_power"]) + 2 ** int(design["recovery_sobol_power"]),
    }


def expected_purposes(config: dict) -> dict[str, int]:
    design = config["grid"]["design"]
    return {
        "training_or_cell_holdout": expected_counts(config)["training"],
        "emulator_validation": 2 ** int(design["validation_sobol_power"]),
        "posterior_recovery": 2 ** int(design["recovery_sobol_power"]),
    }


def model_input(row: dict, config: dict) -> str:
    grid = config["grid"]
    if grid["scientific_design_status"] != "ACCEPTED_FOR_PRODUCTION":
        raise RuntimeError("Scientific design has not been accepted for production.")
    target_logoh = float(row["oh12"]) - 12.0
    gas_metal_scale = float(row["oh12"]) - float(grid["solar_oh12"])
    target_logno = float(row["logNO"])
    base_log_nh = float(grid["solar_oh12"]) - 12.0 + target_logno
    dust = grid["dust"]
    lines = [
        f"title IonRad v3 production {row['model_id']} role={row['role']}",
        (
            f"table star \"{config['paths']['bpass_ascii']}\" "
            f"{10.0 ** float(row['source_logAgeYr']):.10g} "
            f"{float(row['stellar_logZ_absolute']):.8f}"
        ),
        f"ionization parameter {float(row['logU']):.8f}",
        f"hden {float(row['lognH']):.8f}",
        f"abundances {grid['abundance_set']} no grains",
        f"metals {gas_metal_scale + float(dust['metal_scale_compensation_dex']):.8f} log",
        f"element nitrogen abundance {base_log_nh + float(dust['nitrogen_compensation_dex']):.8f} log",
        f"metals deplete {dust['prescription']} Fstar={float(dust['fstar']):.3f} limit 1.000",
        f"grains {dust['grains']} {gas_metal_scale + float(dust['metal_scale_compensation_dex']):.8f} log",
    ]
    density_law = grid["density_law"]
    if density_law == "constant_gas_pressure":
        lines.append("constant gas pressure")
    elif density_law == "constant_total_pressure":
        lines.append("constant pressure")
    elif density_law != "constant_density":
        raise ValueError(f"Unsupported density law {density_law!r}.")
    if grid["geometry"] == "sphere":
        lines.append("sphere")
    elif grid["geometry"] != "open":
        raise ValueError(f"Unsupported geometry {grid['geometry']!r}.")
    lines.extend(
        [
            f"stop temperature {float(grid['stopping']['temperature_K']):.0f} K",
            f"stop efrac {np.log10(float(grid['stopping']['electron_fraction'])):.8f}",
            "iterate to convergence",
            "print last",
            "print zone 10000",
            f"save line list \"{row['model_id']}.lin\" \"line_list.dat\" last no hash column absolute",
        ]
    )
    return "\n".join(lines) + "\n"


def prepare(config_path: Path, root_override: Path | None = None, limit: int | None = None) -> pd.DataFrame:
    config = load_config(config_path)
    manifest_file = Path(config["paths"]["code_manifest"])
    ok, detail = verify_manifest(manifest_file)
    if not ok:
        raise RuntimeError(f"Code differs from the preflight freeze: {detail}")
    root = root_override or Path(config["paths"]["grid_root"])
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.csv"
    old_by_id = {}
    if manifest_path.exists():
        old = pd.read_csv(manifest_path, keep_default_na=False)
        old_by_id = {row["model_id"]: row for row in old.to_dict(orient="records")}
    design = design_frame(config)
    if limit is not None:
        design = design.iloc[:limit].copy()
    config_hash = sha256_file(config_path)
    code_hash = file_sha256(manifest_file)
    source_hash = sha256_file(Path(config["paths"]["source_hardness_table"]))
    rows = []
    for row in design.to_dict(orient="records"):
        model_dir = root / "models" / row["model_id"]
        model_dir.mkdir(parents=True, exist_ok=True)
        input_path = model_dir / f"{row['model_id']}.in"
        input_path.write_text(model_input(row, config), encoding="utf-8")
        (model_dir / "line_list.dat").write_text(line_list_text().replace("v2", "v3"), encoding="utf-8")
        record = {
            **row,
            "target_gas_logOH": float(row["oh12"]) - 12.0,
            "target_gas_logNO": float(row["logNO"]),
            "cloudy_version": str(config["grid"]["cloudy_version"]),
            "config_sha256": config_hash,
            "code_manifest_sha256": code_hash,
            "produced_with_code_manifest_sha256": "",
            "source_hardness_sha256": source_hash,
            "input_path": str(input_path),
            "input_sha256": sha256_file(input_path),
            "output_path": str(model_dir / f"{row['model_id']}.out"),
            "line_path": str(model_dir / f"{row['model_id']}.lin"),
            "status": "prepared",
            "failure_reason": "",
        }
        previous = old_by_id.get(row["model_id"])
        if previous and previous.get("input_sha256") == record["input_sha256"] and previous.get("config_sha256") == config_hash:
            output_path, line_path = Path(previous.get("output_path", "")), Path(previous.get("line_path", ""))
            reusable = previous.get("status") == "success" and output_path.is_file() and line_path.is_file()
            reusable &= reusable and previous.get("output_sha256") == sha256_file(output_path)
            reusable &= reusable and previous.get("line_sha256") == sha256_file(line_path)
            if reusable:
                record = {**previous}
                record["produced_with_code_manifest_sha256"] = previous.get(
                    "produced_with_code_manifest_sha256"
                ) or previous.get("code_manifest_sha256", "")
                record["code_manifest_sha256"] = code_hash
                record["provenance_reuse_reason"] = (
                    "input, output, and line checksums verified across an orchestration-only code update"
                )
            elif previous.get("status") == "failed" and "timeout" in str(
                previous.get("failure_reason", "")
            ).lower():
                record["status"] = "failed"
                record["failure_reason"] = str(previous.get("failure_reason", ""))
                record["previous_timeout_seconds"] = previous.get("runtime_seconds", "")
        rows.append(record)
    manifest = pd.DataFrame(rows)
    atomic_csv(manifest, manifest_path)
    atomic_json(
        {
            "config": str(config_path),
            "config_sha256": config_hash,
            "code_manifest_sha256": code_hash,
            "source_hardness_sha256": source_hash,
            "expected_full_design_counts": expected_counts(config),
            "expected_validation_purpose_counts": expected_purposes(config),
            "prepared_counts": manifest.role.value_counts().to_dict(),
            "limited_preflight_design": limit is not None,
            "source_support": "rectangular latent BPASS generator coordinates; every point maps to an interpolated binary-burst spectrum",
            "timeout_retry_policy": {
                "trigger": "only after the configured per-model timeout",
                "maximum_attempts_per_fresh_model": 2,
                "extended_timeout_multiplier": TIMEOUT_RETRY_MULTIPLIER,
                "physical_input_changed": False,
            },
        },
        root / "design_metadata.json",
    )
    return manifest


def run_one(row: dict, root: Path, config: dict) -> dict:
    model_id = row["model_id"]
    model_dir = root / "models" / model_id
    output_path, line_path = model_dir / f"{model_id}.out", model_dir / f"{model_id}.lin"
    started = time.perf_counter()
    base_timeout = int(config["grid"]["execution"]["timeout_seconds_per_model"])
    resumed_timeout = row.get("status") == "failed" and "timeout" in str(
        row.get("failure_reason", "")
    ).lower()
    attempt_timeouts = (
        [base_timeout * TIMEOUT_RETRY_MULTIPLIER]
        if resumed_timeout
        else [base_timeout, base_timeout * TIMEOUT_RETRY_MULTIPLIER]
    )
    exit_code, failure = -9, "per-model timeout exceeded"
    attempt_count = 0
    timeout_retry_used = bool(resumed_timeout)
    last_timeout = attempt_timeouts[0]
    for attempt, timeout_seconds in enumerate(attempt_timeouts):
        for stale in (output_path, line_path):
            if stale.exists():
                stale.unlink()
        attempt_count += 1
        last_timeout = timeout_seconds
        try:
            completed = subprocess.run(
                ["wsl.exe", config["paths"]["cloudy_executable"], "-r", model_id],
                cwd=model_dir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            exit_code, failure = completed.returncode, completed.stderr.strip()
            break
        except subprocess.TimeoutExpired:
            exit_code = -9
            failure = f"per-model timeout exceeded after {timeout_seconds} seconds"
            if attempt + 1 < len(attempt_timeouts):
                timeout_retry_used = True
                continue
            break
    runtime = time.perf_counter() - started
    output_text = output_path.read_text(encoding="utf-8", errors="replace") if output_path.exists() else ""
    pairs = re.findall(r"Iteration\s+(\d+)\s+of\s+(\d+)", output_text)
    converged = bool(exit_code == 0 and "Cloudy exited OK" in output_text and pairs and pairs[-1][0] == pairs[-1][1] and "PROBLEM DISASTER" not in output_text)
    actual_oh, actual_no = parse_composition(output_text)
    abundance_ok = bool(
        np.isfinite(actual_oh)
        and np.isfinite(actual_no)
        and abs(actual_oh - float(row["target_gas_logOH"])) <= 0.003
        and abs(actual_no - float(row["target_gas_logNO"])) <= 0.003
    )
    values = {}
    if line_path.exists():
        try:
            values = parse_lines(line_path)
        except ValueError as error:
            failure = f"{failure}; {error}".strip("; ")
    positive = bool(values) and all(np.isfinite(value) and value > 0 for value in values.values())
    success = converged and abundance_ok and positive
    return {
        "model_id": model_id,
        "exit_code": exit_code,
        "runtime_seconds": runtime,
        "attempt_count": attempt_count,
        "timeout_retry_used": timeout_retry_used,
        "last_attempt_timeout_seconds": last_timeout,
        "cloudy_converged": converged,
        "actual_logOH": actual_oh,
        "actual_logNO": actual_no,
        "abundance_verified": abundance_ok,
        "line_count": len(values),
        "finite_positive_lines": positive,
        "output_sha256": sha256_file(output_path) if output_path.exists() else "",
        "line_sha256": sha256_file(line_path) if line_path.exists() else "",
        "produced_with_code_manifest_sha256": row["code_manifest_sha256"],
        "status": "success" if success else "failed",
        "failure_reason": "" if success else (failure or "convergence, abundance, or line gate failed"),
    }


def execute(config_path: Path, root_override: Path | None = None, max_models: int | None = None) -> None:
    config = load_config(config_path)
    free_gb = shutil.disk_usage(Path.cwd()).free / 1024**3
    if free_gb < float(config["resources"]["minimum_free_disk_gb"]):
        raise RuntimeError(f"Insufficient free disk space: {free_gb:.2f} GB.")
    root = root_override or Path(config["paths"]["grid_root"])
    manifest_path = root / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Prepare the grid before execution.")
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    config_hash = sha256_file(config_path)
    code_path = Path(config["paths"]["code_manifest"])
    ok, detail = verify_manifest(code_path)
    if not ok or set(manifest.config_sha256) != {config_hash} or set(manifest.code_manifest_sha256) != {file_sha256(code_path)}:
        raise RuntimeError(f"Production provenance is stale: {detail}")
    for row in manifest.to_dict(orient="records"):
        input_path = Path(row["input_path"])
        if not input_path.exists() or sha256_file(input_path) != row["input_sha256"]:
            raise RuntimeError(f"Input checksum failed for {row['model_id']}.")
    pending = manifest[manifest.status != "success"]
    if max_models is not None:
        pending = pending.iloc[:max_models]
    if pending.empty:
        print("No pending models.")
        return
    index = {value: i for i, value in manifest.model_id.items()}
    stop_path = root / "STOP_REQUESTED"
    if stop_path.exists():
        stop_path.unlink()
    pending_rows = iter(pending.to_dict(orient="records"))

    def submit_next(pool, futures) -> None:
        if stop_path.exists():
            return
        try:
            row = next(pending_rows)
        except StopIteration:
            return
        futures[pool.submit(run_one, row, root, config)] = row["model_id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=int(config["grid"]["execution"]["workers"])) as pool:
        futures = {}
        for _ in range(int(config["grid"]["execution"]["workers"])):
            submit_next(pool, futures)
        while futures:
            finished, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:
                futures.pop(future)
                result = future.result()
                row_index = index[result["model_id"]]
                for key, value in result.items():
                    manifest.at[row_index, key] = value
                atomic_csv(manifest, manifest_path)
                print(f"{result['model_id']}: {result['status']} ({result['runtime_seconds']:.1f} s)", flush=True)
                submit_next(pool, futures)
    if stop_path.exists():
        print("Graceful stop completed; rerun the same command to resume.")


def aggregate(config_path: Path, root_override: Path | None = None) -> dict:
    config = load_config(config_path)
    root = root_override or Path(config["paths"]["grid_root"])
    manifest = pd.read_csv(root / "manifest.csv", keep_default_na=False)
    expected_roles, expected_uses = expected_counts(config), expected_purposes(config)
    roles, uses = manifest.role.value_counts().to_dict(), manifest.validation_purpose.value_counts().to_dict()
    if roles != expected_roles or uses != expected_uses or not (manifest.status == "success").all():
        raise RuntimeError(f"Grid incomplete: roles={roles}/{expected_roles}, purposes={uses}/{expected_uses}, pending={int((manifest.status != 'success').sum())}.")
    rows = []
    for row in manifest.to_dict(orient="records"):
        output_path, line_path = Path(row["output_path"]), Path(row["line_path"])
        if sha256_file(output_path) != row["output_sha256"] or sha256_file(line_path) != row["line_sha256"]:
            raise RuntimeError(f"Output checksum failed for {row['model_id']}.")
        rows.append({**row, **parse_lines(line_path)})
    grid = pd.DataFrame(rows)
    for target, numerator in TARGET_NUMERATORS.items():
        grid[target] = np.log10(grid[numerator] / grid.Hb_flux)
    grid_path = root / "production_grid.csv.gz"
    grid.to_csv(grid_path, index=False, compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    config_hash = sha256_file(config_path)
    code_hash = file_sha256(Path(config["paths"]["code_manifest"]))
    summary = {
        "schema_version": 1,
        "scientific_role": "IonRad v3 production plus independent-validation Cloudy grid",
        "full_design_complete": True,
        "all_models_successful": True,
        "counts_by_role": roles,
        "counts_by_validation_purpose": uses,
        "generator_features": GENERATOR_FEATURES,
        "emulator_features": EMULATOR_FEATURES,
        "targets": list(TARGET_NUMERATORS),
        "maximum_gas_logOH_error_dex": float((manifest.actual_logOH - manifest.target_gas_logOH).abs().max()),
        "maximum_gas_logNO_error_dex": float((manifest.actual_logNO - manifest.target_gas_logNO).abs().max()),
        "runtime_seconds": {
            "sum": float(pd.to_numeric(manifest.runtime_seconds).sum()),
            "median": float(pd.to_numeric(manifest.runtime_seconds).median()),
            "maximum": float(pd.to_numeric(manifest.runtime_seconds).max()),
        },
        "manifest_sha256": sha256_file(root / "manifest.csv"),
        "grid_sha256": sha256_file(grid_path),
        "source_support": "latent BPASS binary-burst generator coordinates",
        "config_sha256": config_hash,
        "code_manifest_sha256": code_hash,
        "observable_domain_validation_required": True,
        "production_grid_authorized_for_emulator_training": False,
    }
    atomic_json(summary, root / "production_grid_summary.json")
    return summary


def status(config_path: Path, root_override: Path | None = None) -> dict:
    config = load_config(config_path)
    root = root_override or Path(config["paths"]["grid_root"])
    path = root / "manifest.csv"
    if not path.exists():
        return {"state": "not_prepared", "expected": expected_counts(config)}
    manifest = pd.read_csv(path, keep_default_na=False)
    completed = manifest[manifest.status == "success"]
    pending = len(manifest) - len(completed)
    median = float(pd.to_numeric(completed.runtime_seconds).median()) if len(completed) else None
    eta = pending * median / int(config["grid"]["execution"]["workers"]) if median else None
    return {
        "state": "complete" if not pending else "running_or_paused",
        "models_total": len(manifest),
        "counts_by_status": manifest.status.value_counts().to_dict(),
        "median_runtime_seconds": median,
        "estimated_remaining_wall_seconds": eta,
        "aggregate_exists": (root / "production_grid.csv.gz").exists(),
        "stop_requested": (root / "STOP_REQUESTED").exists(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "aggregate", "status"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--root")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-models", type=int)
    parser.add_argument("--confirm-full-run", default="")
    args = parser.parse_args()
    config_path = Path(args.config)
    root = Path(args.root) if args.root else None
    if args.action == "prepare":
        print(json.dumps({"prepared": len(prepare(config_path, root, args.limit))}, indent=2))
    elif args.action == "run":
        config = load_config(config_path)
        expected_confirmation = str(config["inference"]["full_launch_confirmation"])
        if root is None and args.confirm_full_run != expected_confirmation:
            raise RuntimeError(
                f"The production grid requires --confirm-full-run {expected_confirmation}."
            )
        execute(config_path, root, args.max_models)
    elif args.action == "aggregate":
        print(json.dumps(aggregate(config_path, root), indent=2))
    else:
        print(json.dumps(status(config_path, root), indent=2))


if __name__ == "__main__":
    main()
