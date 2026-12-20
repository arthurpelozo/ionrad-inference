"""Prepare, execute, resume, and validate the IonRad v2 production Cloudy grid.

Preparing inputs is non-computational. Executing the full grid is intentionally a
separate explicit command so the user controls when the long calculation starts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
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

from provenance_v2 import verify_manifest


FEATURES = ["oh12", "logU", "logNO", "lognH", "logAgeYr"]
LINE_SPECS = [
    ("Ha_flux", "H  1  6562.80A air"),
    ("Hb_flux", "H  1  4861.32A air"),
    ("Hg_flux", "H  1  4340.46A air"),
    ("Hd_flux", "H  1  4101.73A air"),
    ("OIII_5007", "O  3  5006.84A air"),
    ("OIII_4363", "O  3  4363.21A air"),
    ("NII_6584", "N  2  6583.45A air"),
    ("OII_3726", "O  2  3726.03A air"),
    ("OII_3729", "O  2  3728.81A air"),
    ("SII_6717", "S  2  6716.44A air"),
    ("SII_6731", "S  2  6730.82A air"),
    ("OI_6300", "Blnd  6300A air"),
    ("HeI_5876", "Blnd  5875.66A air"),
    ("ArIII_7135", "Ar 3  7135.79A air"),
    ("NeIII_3869", "Ne 3  3868.76A air"),
]
TARGET_NUMERATORS = {
    "Ha_Hb": "Ha_flux",
    "Hg_Hb": "Hg_flux",
    "Hd_Hb": "Hd_flux",
    "OIII5007_Hb": "OIII_5007",
    "OIII4363_Hb": "OIII_4363",
    "NII6584_Hb": "NII_6584",
    "OII3726_Hb": "OII_3726",
    "OII3729_Hb": "OII_3729",
    "SII6717_Hb": "SII_6717",
    "SII6731_Hb": "SII_6731",
    "OI6300_Hb": "OI_6300",
    "HeI5876_Hb": "HeI_5876",
    "ArIII7135_Hb": "ArIII_7135",
    "NeIII3869_Hb": "NeIII_3869",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported or missing configuration schema_version.")
    return config


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def line_list_text() -> str:
    return "# IonRad v2 production optical line list\n" + "\n".join(
        specification for _, specification in LINE_SPECS
    ) + "\n"


def stellar_logz(oh12: float, config: dict) -> float:
    grid = config["grid"]
    value = np.log10(float(grid["stellar_solar_Z"])) + (
        oh12 - float(grid["solar_oh12"])
    )
    return float(np.clip(value, -5.0, -1.4))


def design_frame(config: dict) -> pd.DataFrame:
    grid = config["grid"]
    lower = np.array([grid["axes"][name][0] for name in FEATURES], dtype=float)
    upper = np.array([grid["axes"][name][1] for name in FEATURES], dtype=float)
    design = grid["design"]

    train_sampler = qmc.Sobol(
        d=len(FEATURES), scramble=True, seed=int(design["training_seed"])
    )
    train = qmc.scale(
        train_sampler.random_base2(m=int(design["training_sobol_power"])),
        lower,
        upper,
    )
    if design.get("include_center_and_axis_anchors", True):
        center = (lower + upper) / 2.0
        anchors = [center]
        for axis in range(len(FEATURES)):
            low = center.copy()
            high = center.copy()
            low[axis] = lower[axis]
            high[axis] = upper[axis]
            anchors.extend([low, high])
        train = np.vstack([train, np.asarray(anchors)])

    validation_sampler = qmc.Sobol(
        d=len(FEATURES), scramble=True, seed=int(design["validation_seed"])
    )
    validation = qmc.scale(
        validation_sampler.random_base2(m=int(design["validation_sobol_power"])),
        lower,
        upper,
    )
    recovery_sampler = qmc.Sobol(
        d=len(FEATURES), scramble=True, seed=int(design["recovery_seed"])
    )
    recovery = qmc.scale(
        recovery_sampler.random_base2(m=int(design["recovery_sobol_power"])),
        lower,
        upper,
    )

    frames = []
    for role, purpose, values in (
        ("training", "training_or_cell_holdout", train),
        ("validation", "emulator_validation", validation),
        ("validation", "posterior_recovery", recovery),
    ):
        frame = pd.DataFrame(values, columns=FEATURES)
        frame.insert(0, "role", role)
        frame.insert(1, "validation_purpose", purpose)
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(FEATURES, keep="first").reset_index(drop=True)
    result["stellar_logZ_absolute"] = result["oh12"].map(
        lambda value: stellar_logz(float(value), config)
    )

    training_count = 0
    validation_count = 0
    identifiers = []
    for role in result["role"]:
        if role == "training":
            identifiers.append(f"tr{training_count:05d}")
            training_count += 1
        else:
            identifiers.append(f"va{validation_count:04d}")
            validation_count += 1
    result.insert(0, "model_id", identifiers)
    return result


def model_input(row: dict, config: dict) -> str:
    grid = config["grid"]
    solar_oh12 = float(grid["solar_oh12"])
    gas_logz = float(row["oh12"]) - solar_oh12
    base_log_nh = (solar_oh12 - 12.0) + float(row["logNO"])
    age_years = 10.0 ** float(row["logAgeYr"])
    return "\n".join(
        [
            f"title IonRad v2 production {row['model_id']} role={row['role']}",
            (
                f"table star \"{config['paths']['bpass_ascii']}\" "
                f"{age_years:.10g} {float(row['stellar_logZ_absolute']):.6f}"
            ),
            f"ionization parameter {float(row['logU']):.6f}",
            f"hden {float(row['lognH']):.6f}",
            f"abundances {grid['abundance_set']}",
            f"metals {gas_logz:.6f} log",
            f"element nitrogen abundance {base_log_nh:.6f} log",
            "# Primary gas-phase O/H model: no grains and no depletion",
            f"stop temperature {float(grid['stopping']['temperature_K']):.0f} K",
            f"stop efrac {np.log10(float(grid['stopping']['electron_fraction'])):.6f}",
            "iterate to convergence",
            "print last",
            "print zone 10000",
            (
                f"save line list \"{row['model_id']}.lin\" "
                "\"line_list.dat\" last no hash column absolute"
            ),
        ]
    ) + "\n"


def expected_counts(config: dict) -> dict[str, int]:
    design = config["grid"]["design"]
    anchors = 1 + 2 * len(FEATURES) if design.get(
        "include_center_and_axis_anchors", True
    ) else 0
    return {
        "training": 2 ** int(design["training_sobol_power"]) + anchors,
        "validation": (
            2 ** int(design["validation_sobol_power"])
            + 2 ** int(design["recovery_sobol_power"])
        ),
    }


def expected_validation_purposes(config: dict) -> dict[str, int]:
    return {
        "training_or_cell_holdout": expected_counts(config)["training"],
        "emulator_validation": 2 ** int(config["grid"]["design"]["validation_sobol_power"]),
        "posterior_recovery": 2 ** int(config["grid"]["design"]["recovery_sobol_power"]),
    }


def prepare(config_path: Path, root_override: Path | None, limit: int | None) -> pd.DataFrame:
    config = load_config(config_path)
    code_manifest_path = Path(config["paths"]["code_manifest"])
    code_ok, detail = verify_manifest(code_manifest_path)
    if not code_ok:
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
    rows = []
    for row in design.to_dict(orient="records"):
        model_dir = root / "models" / row["model_id"]
        model_dir.mkdir(parents=True, exist_ok=True)
        input_path = model_dir / f"{row['model_id']}.in"
        input_path.write_text(model_input(row, config), encoding="utf-8")
        (model_dir / "line_list.dat").write_text(line_list_text(), encoding="utf-8")
        record = {
            **row,
            "cloudy_version": str(config["grid"]["cloudy_version"]),
            "cloudy_executable_sha256": config["checksums"]["cloudy_executable_sha256"],
            "bpass_ascii_sha256": config["checksums"]["bpass_ascii_sha256"],
            "config_sha256": config_hash,
            "code_manifest_sha256": sha256_file(code_manifest_path),
            "input_path": str(input_path),
            "input_sha256": sha256_file(input_path),
            "output_path": str(model_dir / f"{row['model_id']}.out"),
            "line_path": str(model_dir / f"{row['model_id']}.lin"),
            "status": "prepared",
            "failure_reason": "",
        }
        previous = old_by_id.get(row["model_id"])
        if (
            previous
            and previous.get("input_sha256") == record["input_sha256"]
            and previous.get("config_sha256") == config_hash
        ):
            if previous.get("status") != "success":
                record = previous
            else:
                old_output = Path(previous.get("output_path", ""))
                old_line = Path(previous.get("line_path", ""))
                reusable = bool(
                    old_output.is_file()
                    and old_line.is_file()
                    and previous.get("output_sha256") == sha256_file(old_output)
                    and previous.get("line_sha256") == sha256_file(old_line)
                )
                if reusable:
                    record = previous
        rows.append(record)
    manifest = pd.DataFrame(rows)
    atomic_csv(manifest, manifest_path)
    metadata = {
        "config": str(config_path),
        "config_sha256": config_hash,
        "code_manifest_sha256": sha256_file(code_manifest_path),
        "expected_full_design_counts": expected_counts(config),
        "expected_validation_purpose_counts": expected_validation_purposes(config),
        "prepared_counts": manifest["role"].value_counts().to_dict(),
        "limited_preflight_design": limit is not None,
    }
    (root / "design_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return manifest


def parse_composition(output_text: str) -> tuple[float, float]:
    marker = output_text.find("Gas Phase Chemical Composition")
    if marker < 0:
        return np.nan, np.nan
    block = output_text[marker : marker + 1800]
    nitrogen = re.search(r"\bN\s*:\s*(-?\d+\.\d+)", block)
    oxygen = re.search(r"\bO\s*:\s*(-?\d+\.\d+)", block)
    if not nitrogen or not oxygen:
        return np.nan, np.nan
    log_nh = float(nitrogen.group(1))
    log_oh = float(oxygen.group(1))
    return log_oh, log_nh - log_oh


def parse_lines(path: Path) -> dict[str, float]:
    values = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.lower().startswith("iteration"):
            continue
        try:
            values.append(float(line.split()[-1]))
        except (ValueError, IndexError):
            continue
    if len(values) != len(LINE_SPECS):
        raise ValueError(f"expected {len(LINE_SPECS)} line values, found {len(values)}")
    return {name: value for (name, _), value in zip(LINE_SPECS, values)}


def run_one(row: dict, root: Path, config: dict) -> dict:
    model_id = row["model_id"]
    model_dir = root / "models" / model_id
    output_path = model_dir / f"{model_id}.out"
    line_path = model_dir / f"{model_id}.lin"
    # A retry must never be allowed to validate stale output from an earlier attempt.
    for stale in (output_path, line_path):
        if stale.exists():
            stale.unlink()
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            ["wsl.exe", config["paths"]["cloudy_executable"], "-r", model_id],
            cwd=model_dir,
            capture_output=True,
            text=True,
            timeout=int(config["grid"]["execution"]["timeout_seconds_per_model"]),
            check=False,
        )
        exit_code = completed.returncode
        failure = completed.stderr.strip()
    except subprocess.TimeoutExpired:
        exit_code = -9
        failure = "per-model timeout exceeded"
    runtime = time.perf_counter() - start
    output_text = output_path.read_text(
        encoding="utf-8", errors="replace"
    ) if output_path.exists() else ""
    pairs = re.findall(r"Iteration\s+(\d+)\s+of\s+(\d+)", output_text)
    converged = (
        exit_code == 0
        and "Cloudy exited OK" in output_text
        and bool(pairs)
        and pairs[-1][0] == pairs[-1][1]
        and "PROBLEM DISASTER" not in output_text
    )
    actual_logoh, actual_logno = parse_composition(output_text)
    abundance_verified = (
        np.isfinite(actual_logoh)
        and np.isfinite(actual_logno)
        and abs(actual_logoh - (float(row["oh12"]) - 12.0)) <= 0.002
        and abs(actual_logno - float(row["logNO"])) <= 0.002
    )
    line_count = 0
    positive = False
    if line_path.exists():
        try:
            line_values = parse_lines(line_path)
            line_count = len(line_values)
            positive = all(np.isfinite(value) and value > 0 for value in line_values.values())
        except ValueError as error:
            failure = f"{failure}; {error}".strip("; ")
    success = converged and abundance_verified and positive
    if not success and not failure:
        failure = "one or more convergence, abundance, or line-output gates failed"
    return {
        "model_id": model_id,
        "exit_code": exit_code,
        "runtime_seconds": runtime,
        "cloudy_converged": converged,
        "actual_logOH": actual_logoh,
        "actual_logNO": actual_logno,
        "abundance_verified": abundance_verified,
        "line_count": line_count,
        "finite_positive_lines": positive,
        "output_sha256": sha256_file(output_path) if output_path.exists() else "",
        "line_sha256": sha256_file(line_path) if line_path.exists() else "",
        "status": "success" if success else "failed",
        "failure_reason": failure,
    }


def execute(config_path: Path, root_override: Path | None, max_models: int | None) -> None:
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
    if set(manifest["config_sha256"]) != {config_hash}:
        raise RuntimeError("Manifest configuration hash is stale; prepare the grid again.")
    code_manifest_path = Path(config["paths"]["code_manifest"])
    code_ok, detail = verify_manifest(code_manifest_path)
    if not code_ok or set(manifest["code_manifest_sha256"]) != {sha256_file(code_manifest_path)}:
        raise RuntimeError(f"Production code freeze failed: {detail}")
    for row in manifest.to_dict(orient="records"):
        input_path = Path(row["input_path"])
        if not input_path.exists() or sha256_file(input_path) != row["input_sha256"]:
            raise RuntimeError(f"Input checksum failed for {row['model_id']}.")
    pending = manifest[manifest["status"] != "success"]
    if max_models is not None:
        pending = pending.iloc[:max_models]
    if pending.empty:
        print("No pending models.")
        return
    workers = int(config["grid"]["execution"]["workers"])
    index_by_id = {value: index for index, value in manifest["model_id"].items()}
    stop_path = root / "STOP_REQUESTED"
    if stop_path.exists():
        stop_path.unlink()
    pending_rows = iter(pending.to_dict(orient="records"))

    def submit_next(pool, futures) -> bool:
        if stop_path.exists():
            return False
        try:
            row = next(pending_rows)
        except StopIteration:
            return False
        futures[pool.submit(run_one, row, root, config)] = row["model_id"]
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for _ in range(workers):
            if not submit_next(pool, futures):
                break
        while futures:
            finished, _ = concurrent.futures.wait(
                futures, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in finished:
                futures.pop(future)
                result = future.result()
                index = index_by_id[result["model_id"]]
                for key, value in result.items():
                    manifest.at[index, key] = value
                atomic_csv(manifest, manifest_path)
                print(
                    f"{result['model_id']}: {result['status']} "
                    f"({result['runtime_seconds']:.1f} s)",
                    flush=True,
                )
                submit_next(pool, futures)
    if stop_path.exists():
        print("Graceful stop completed; rerun the same command to resume pending models.")


def add_targets(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for target, numerator in TARGET_NUMERATORS.items():
        result[target] = np.log10(result[numerator] / result["Hb_flux"])
    return result


def aggregate(config_path: Path, root_override: Path | None) -> dict:
    config = load_config(config_path)
    root = root_override or Path(config["paths"]["grid_root"])
    manifest = pd.read_csv(root / "manifest.csv", keep_default_na=False)
    config_hash = sha256_file(config_path)
    code_manifest_path = Path(config["paths"]["code_manifest"])
    code_ok, detail = verify_manifest(code_manifest_path)
    if (
        not code_ok
        or set(manifest["config_sha256"]) != {config_hash}
        or set(manifest["code_manifest_sha256"]) != {sha256_file(code_manifest_path)}
    ):
        raise RuntimeError(f"Grid provenance is stale: {detail}")
    counts = expected_counts(config)
    actual_roles = manifest["role"].value_counts().to_dict()
    full_design = all(actual_roles.get(role, 0) == count for role, count in counts.items())
    purpose_counts = manifest["validation_purpose"].value_counts().to_dict()
    purpose_design = purpose_counts == expected_validation_purposes(config)
    all_success = bool((manifest["status"] == "success").all())
    if not full_design or not purpose_design or not all_success:
        raise RuntimeError(
            "Production grid is incomplete: "
            f"roles={actual_roles}, expected={counts}, "
            f"purposes={purpose_counts}, expected_purposes={expected_validation_purposes(config)}, "
            f"failed_or_pending={int((manifest['status'] != 'success').sum())}."
        )
    rows = []
    for row in manifest.to_dict(orient="records"):
        output_path = Path(row["output_path"])
        line_path = Path(row["line_path"])
        if (
            not output_path.exists()
            or not line_path.exists()
            or sha256_file(output_path) != row["output_sha256"]
            or sha256_file(line_path) != row["line_sha256"]
        ):
            raise RuntimeError(f"Output checksum failed for {row['model_id']}.")
        values = parse_lines(Path(row["line_path"]))
        rows.append({**row, **values})
    grid = add_targets(pd.DataFrame(rows))
    grid_path = root / "production_grid.csv.gz"
    grid.to_csv(
        grid_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    summary = {
        "scientific_role": "IonRad v2 production and independent-validation Cloudy grid",
        "full_design_complete": True,
        "all_models_successful": True,
        "counts_by_role": actual_roles,
        "counts_by_validation_purpose": purpose_counts,
        "features": FEATURES,
        "targets": list(TARGET_NUMERATORS),
        "runtime_seconds": {
            "sum": float(pd.to_numeric(manifest["runtime_seconds"]).sum()),
            "median": float(pd.to_numeric(manifest["runtime_seconds"]).median()),
            "maximum": float(pd.to_numeric(manifest["runtime_seconds"]).max()),
        },
        "manifest_sha256": sha256_file(root / "manifest.csv"),
        "grid_sha256": sha256_file(grid_path),
        "config_sha256": config_hash,
        "code_manifest_sha256": sha256_file(code_manifest_path),
        "observable_domain_validation_required": True,
        "production_grid_authorized_for_emulator_training": False,
    }
    (root / "production_grid_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def status(config_path: Path, root_override: Path | None) -> dict:
    config = load_config(config_path)
    root = root_override or Path(config["paths"]["grid_root"])
    manifest_path = root / "manifest.csv"
    if not manifest_path.exists():
        return {"state": "not_prepared", "expected": expected_counts(config)}
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    state_counts = manifest["status"].value_counts().to_dict()
    completed = manifest[manifest["status"] == "success"]
    median_runtime = (
        float(pd.to_numeric(completed["runtime_seconds"]).median())
        if not completed.empty
        else None
    )
    pending = int(len(manifest) - len(completed))
    workers = int(config["grid"]["execution"]["workers"])
    eta_seconds = pending * median_runtime / workers if median_runtime else None
    return {
        "state": "complete" if pending == 0 else "running_or_paused",
        "models_total": int(len(manifest)),
        "counts_by_status": state_counts,
        "counts_by_role": manifest["role"].value_counts().to_dict(),
        "median_runtime_seconds": median_runtime,
        "estimated_remaining_wall_seconds": eta_seconds,
        "aggregate_exists": (root / "production_grid.csv.gz").exists(),
        "stop_requested": (root / "STOP_REQUESTED").exists(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "aggregate", "status"])
    parser.add_argument("--config", default="config/galaxy.yaml")
    parser.add_argument("--root")
    parser.add_argument("--limit", type=int, help="Preflight-only design truncation")
    parser.add_argument("--max-models", type=int, help="Execute at most this many pending models")
    args = parser.parse_args()
    config_path = Path(args.config)
    root = Path(args.root) if args.root else None
    if args.action == "prepare":
        manifest = prepare(config_path, root, args.limit)
        print(json.dumps({"prepared": len(manifest), "root": str(root or load_config(config_path)["paths"]["grid_root"])}, indent=2))
    elif args.action == "run":
        if args.limit is not None:
            raise ValueError("--limit belongs to prepare; use --max-models for run.")
        execute(config_path, root, args.max_models)
    elif args.action == "aggregate":
        print(json.dumps(aggregate(config_path, root), indent=2))
    else:
        print(json.dumps(status(config_path, root), indent=2))


if __name__ == "__main__":
    main()
