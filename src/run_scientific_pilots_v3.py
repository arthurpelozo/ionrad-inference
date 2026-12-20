"""Run matched Cloudy pilots for the IonRad v3 scientific assumptions."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import qmc

from production_grid_v2 import LINE_SPECS, TARGET_NUMERATORS, line_list_text, parse_composition, parse_lines


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_config(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != 1:
        raise ValueError("Unsupported scientific-pilot configuration schema.")
    return value


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def stellar_logz(oh12: float, offset: float, config: dict) -> float:
    cloudy = config["cloudy"]
    value = np.log10(float(cloudy["stellar_solar_Z"])) + (
        oh12 - float(cloudy["solar_oh12"])
    ) + offset
    return float(np.clip(value, -5.0, -1.39794000867204))


def anchors(config: dict) -> pd.DataFrame:
    axes = config["anchors"]["axes"]
    names = list(axes)
    lower = np.asarray([axes[name][0] for name in names], dtype=float)
    upper = np.asarray([axes[name][1] for name in names], dtype=float)
    sampler = qmc.Sobol(d=len(names), scramble=True, seed=int(config["anchors"]["seed"]))
    values = qmc.scale(
        sampler.random_base2(m=int(config["anchors"]["sobol_power"])), lower, upper
    )
    frame = pd.DataFrame(values, columns=names)
    frame.insert(0, "anchor_id", [f"a{index:02d}" for index in range(len(frame))])
    return frame


def source_command(row: dict, variant: dict, config: dict) -> tuple[str, float, float]:
    source = variant.get("source", "burst_binary")
    filename = config["paths"][source]
    offset = float(variant.get("stellar_logZ_offset", 0.0))
    logz = float(
        variant.get(
            "stellar_logZ_absolute",
            stellar_logz(float(row["oh12"]), offset, config),
        )
    )
    if not -5.0 <= logz <= -1.39794000867204:
        raise ValueError("The requested absolute BPASS stellar metallicity is outside Cloudy's table-star support.")
    source_time = float(
        variant.get("source_time_yr", 10.0 ** float(row["logAgeYr"]))
    )
    return f'table star "{filename}" {source_time:.10g} {logz:.8f}', source_time, logz


def model_input(
    row: dict,
    variant: dict,
    config: dict,
    model_id: str,
    dust_compensation: dict[str, dict] | None = None,
) -> tuple[str, dict]:
    cloudy = config["cloudy"]
    source, source_time, logz = source_command(row, variant, config)
    target_logoh = float(row["oh12"]) - 12.0
    target_logno = float(row["logNO"])
    gas_metal_scale = float(row["oh12"]) - float(cloudy["solar_oh12"])
    base_nh = (float(cloudy["solar_oh12"]) - 12.0) + target_logno
    dust_fstar = variant.get("dust_fstar", config.get("matched_baseline", {}).get("dust_fstar"))
    oh_compensation = 0.0
    no_compensation = 0.0
    if dust_fstar is not None:
        if dust_compensation is None:
            raise RuntimeError("Dust compensation is required for a depleted model.")
        key = f"{float(dust_fstar):.3f}"
        if key not in dust_compensation:
            raise RuntimeError(f"No calibrated dust compensation for F*={key}.")
        oh_compensation = float(dust_compensation[key]["metal_scale_compensation_dex"])
        no_compensation = float(dust_compensation[key]["nitrogen_compensation_dex"])

    lines = [
        f"title IonRad v3 scientific pilot {model_id}",
        source,
        f"ionization parameter {float(row['logU']):.8f}",
        f"hden {float(row['lognH']):.8f}",
        f"abundances {cloudy['abundance_set']} no grains",
        f"metals {gas_metal_scale + oh_compensation:.8f} log",
        f"element nitrogen abundance {base_nh + no_compensation:.8f} log",
    ]
    if "sulfur_offset_dex" in variant:
        lines.append(
            f"element sulphur scale factor {10.0 ** float(variant['sulfur_offset_dex']):.8f}"
        )
    if "neon_offset_dex" in variant:
        lines.append(
            f"element scale factor neon {10.0 ** float(variant['neon_offset_dex']):.8f}"
        )
    if "carbon_offset_dex" in variant:
        lines.append(
            f"element carbon scale factor {10.0 ** float(variant['carbon_offset_dex']):.8f}"
        )
    if "helium_offset_dex" in variant:
        lines.append(
            f"element helium scale factor {10.0 ** float(variant['helium_offset_dex']):.8f}"
        )
    if "argon_offset_dex" in variant:
        lines.append(
            f"element argon scale factor {10.0 ** float(variant['argon_offset_dex']):.8f}"
        )
    if dust_fstar is not None:
        lines.extend(
            [
                f"metals deplete Jenkins2009 Fstar={float(dust_fstar):.3f} limit 1.000",
                f"grains {config['dust_calibration']['grains']} {gas_metal_scale + oh_compensation:.8f} log",
            ]
        )
    structure = variant.get("structure", "constant_density")
    if structure == "constant_gas_pressure":
        lines.append("constant gas pressure")
    elif structure == "constant_total_pressure":
        lines.append("constant pressure")
    elif structure != "constant_density":
        raise ValueError(f"Unsupported structure {structure!r}.")
    geometry = variant.get("geometry", "open")
    if geometry == "sphere":
        lines.append("sphere")
    elif geometry != "open":
        raise ValueError(f"Unsupported geometry {geometry!r}.")
    boundedness = variant.get("boundedness", "ionization_bounded")
    lines.append(f"stop temperature {float(cloudy['stop_temperature_K']):.0f} K")
    if boundedness == "ionization_bounded":
        lines.append(
            f"stop efrac {np.log10(float(cloudy['stop_electron_fraction'])):.8f}"
        )
    elif boundedness == "lyman_tau_1":
        lines.append("stop Lyman optical depth 0")
    else:
        raise ValueError(f"Unsupported boundedness {boundedness!r}.")
    lines.extend(
        [
            "iterate to convergence",
            "print last",
            "print zone 10000",
            f'save line list "{model_id}.lin" "line_list.dat" last no hash column absolute',
        ]
    )
    metadata = {
        "source_time_yr": source_time,
        "stellar_logZ_absolute": logz,
        "target_gas_logOH": target_logoh,
        "target_gas_logNO": target_logno,
        "metal_scale_compensation_dex": oh_compensation,
        "nitrogen_compensation_dex": no_compensation,
    }
    return "\n".join(lines) + "\n", metadata


def execute_one(record: dict, config: dict) -> dict:
    model_id = record["model_id"]
    model_dir = Path(record["input_path"]).parent
    output_path = Path(record["output_path"])
    line_path = Path(record["line_path"])
    for stale in (output_path, line_path):
        if stale.exists():
            stale.unlink()
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            ["wsl.exe", config["paths"]["cloudy_executable"], "-r", model_id],
            cwd=model_dir,
            capture_output=True,
            text=True,
            timeout=int(config["cloudy"]["timeout_seconds"]),
            check=False,
        )
        exit_code = completed.returncode
        failure = completed.stderr.strip()
    except subprocess.TimeoutExpired:
        exit_code = -9
        failure = "per-model timeout exceeded"
    runtime = time.perf_counter() - started
    output_text = output_path.read_text(encoding="utf-8", errors="replace") if output_path.exists() else ""
    pairs = re.findall(r"Iteration\s+(\d+)\s+of\s+(\d+)", output_text)
    converged = bool(
        exit_code == 0
        and "Cloudy exited OK" in output_text
        and pairs
        and pairs[-1][0] == pairs[-1][1]
        and "PROBLEM DISASTER" not in output_text
    )
    actual_logoh, actual_logno = parse_composition(output_text)
    values = {}
    if line_path.exists():
        try:
            values = parse_lines(line_path)
        except ValueError as error:
            failure = f"{failure}; {error}".strip("; ")
    positive = bool(values) and all(np.isfinite(value) and value > 0 for value in values.values())
    success = converged and np.isfinite(actual_logoh) and np.isfinite(actual_logno) and positive
    return {
        **record,
        "exit_code": exit_code,
        "runtime_seconds": runtime,
        "cloudy_converged": converged,
        "actual_gas_logOH": actual_logoh,
        "actual_gas_logNO": actual_logno,
        "gas_logOH_error_dex": actual_logoh - float(record["target_gas_logOH"]),
        "gas_logNO_error_dex": actual_logno - float(record["target_gas_logNO"]),
        "finite_positive_lines": positive,
        "status": "success" if success else "failed",
        "failure_reason": "" if success else (failure or "Cloudy/convergence/line gate failed"),
        "output_sha256": sha256(output_path) if output_path.exists() else "",
        "line_sha256": sha256(line_path) if line_path.exists() else "",
        **values,
    }


def _write_model(root: Path, model_id: str, text: str) -> tuple[Path, Path, Path]:
    model_dir = root / "models" / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    input_path = model_dir / f"{model_id}.in"
    input_path.write_text(text, encoding="utf-8")
    (model_dir / "line_list.dat").write_text(line_list_text(), encoding="utf-8")
    return input_path, model_dir / f"{model_id}.out", model_dir / f"{model_id}.lin"


def calibrate_dust(config: dict, config_path: Path) -> dict:
    root = Path(config["paths"]["root"]) / "dust_calibration"
    reference = dict(config["dust_calibration"]["reference"])
    tolerance = float(config["dust_calibration"]["tolerance_dex"])
    maximum = int(config["dust_calibration"]["maximum_iterations"])
    results = {}
    history = []
    states = {
        f"{float(fstar):.3f}": {
            "fstar": float(fstar),
            "oh_compensation": 0.0,
            "no_compensation": 0.0,
            "done": False,
            "final": None,
        }
        for fstar in config["dust_calibration"]["fstar_values"]
    }
    for iteration in range(maximum):
        records = []
        for key, state in states.items():
            if state["done"]:
                continue
            fstar = state["fstar"]
            model_id = f"cal_f{int(round(float(fstar) * 100)):03d}_i{iteration}"
            variant = {"source": "burst_binary", "dust_fstar": float(fstar)}
            compensation = {
                key: {
                    "metal_scale_compensation_dex": state["oh_compensation"],
                    "nitrogen_compensation_dex": state["no_compensation"],
                }
            }
            text, metadata = model_input(reference, variant, config, model_id, compensation)
            input_path, output_path, line_path = _write_model(root, model_id, text)
            record = {
                "model_id": model_id,
                "fstar": float(fstar),
                "iteration": iteration,
                **reference,
                **metadata,
                "input_path": str(input_path),
                "input_sha256": sha256(input_path),
                "output_path": str(output_path),
                "line_path": str(line_path),
            }
            records.append((key, record))
        if not records:
            break
        by_id = {record["model_id"]: key for key, record in records}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(records)) as pool:
            futures = {
                pool.submit(execute_one, record, config): record["model_id"]
                for _, record in records
            }
            for future in concurrent.futures.as_completed(futures):
                final = future.result()
                key = by_id[final["model_id"]]
                state = states[key]
                history.append(final)
                print(
                    f"{final['model_id']}: {final['status']} "
                    f"dOH={final['gas_logOH_error_dex']:+.4f} "
                    f"dNO={final['gas_logNO_error_dex']:+.4f}",
                    flush=True,
                )
                if final["status"] != "success":
                    raise RuntimeError(f"Dust calibration failed: {final['failure_reason']}")
                state["final"] = final
                oh_error = float(final["gas_logOH_error_dex"])
                no_error = float(final["gas_logNO_error_dex"])
                state["done"] = abs(oh_error) <= tolerance and abs(no_error) <= tolerance
                if not state["done"]:
                    state["oh_compensation"] -= oh_error
                    state["no_compensation"] -= no_error
    for key, state in states.items():
        final = state["final"]
        if final is None or not state["done"]:
            raise RuntimeError(f"Dust calibration did not converge for F*={state['fstar']}.")
        results[key] = {
            "metal_scale_compensation_dex": float(final["metal_scale_compensation_dex"]),
            "nitrogen_compensation_dex": float(final["nitrogen_compensation_dex"]),
            "realized_gas_logOH_error_dex": float(final["gas_logOH_error_dex"]),
            "realized_gas_logNO_error_dex": float(final["gas_logNO_error_dex"]),
            "iterations": int(final["iteration"]) + 1,
        }
    root.mkdir(parents=True, exist_ok=True)
    atomic_csv(pd.DataFrame(history), root / "calibration_history.csv")
    summary = {
        "schema_version": 1,
        "scientific_role": "Jenkins depletion compensation at fixed realized gas O/H and N/O",
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "tolerance_dex": tolerance,
        "compensation": results,
    }
    (root / "dust_compensation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_dust_compensation(config: dict, config_path: Path | None = None) -> dict:
    path = Path(config["paths"]["root"]) / "dust_calibration" / "dust_compensation.json"
    if not path.exists():
        raise FileNotFoundError("Run calibrate-dust before preparing matched pilots.")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if config_path is not None and summary.get("config_sha256") != sha256(config_path):
        raise RuntimeError("Dust calibration predates the current pilot configuration; rerun calibrate-dust.")
    return summary["compensation"]


def prepare(config: dict, config_path: Path) -> pd.DataFrame:
    root = Path(config["paths"]["root"]) / "matched"
    manifest_path = root / "manifest.csv"
    old_by_id = {}
    if manifest_path.exists():
        old = pd.read_csv(manifest_path, keep_default_na=False)
        old_by_id = {row["model_id"]: row for row in old.to_dict(orient="records")}
    compensation = load_dust_compensation(config, config_path)
    anchor_frame = anchors(config)
    rows = []
    for anchor in anchor_frame.to_dict(orient="records"):
        for variant in config["variants"]:
            model_id = f"{anchor['anchor_id']}_{variant['id']}"
            text, metadata = model_input(anchor, variant, config, model_id, compensation)
            input_path, output_path, line_path = _write_model(root, model_id, text)
            record = {
                    "model_id": model_id,
                    "anchor_id": anchor["anchor_id"],
                    "variant_id": variant["id"],
                    **anchor,
                    **metadata,
                    "input_path": str(input_path),
                    "input_sha256": sha256(input_path),
                    "output_path": str(output_path),
                    "line_path": str(line_path),
                    "status": "prepared",
                    "failure_reason": "",
                }
            previous = old_by_id.get(model_id)
            if previous and previous.get("input_sha256") == record["input_sha256"]:
                old_output = Path(previous.get("output_path", ""))
                old_line = Path(previous.get("line_path", ""))
                reusable = bool(
                    previous.get("status") == "success"
                    and old_output.is_file()
                    and old_line.is_file()
                    and previous.get("output_sha256") == sha256(old_output)
                    and previous.get("line_sha256") == sha256(old_line)
                )
                if reusable:
                    record = previous
            rows.append(record)
    manifest = pd.DataFrame(rows)
    root.mkdir(parents=True, exist_ok=True)
    atomic_csv(manifest, manifest_path)
    (root / "design.json").write_text(
        json.dumps(
            {
                "config": str(config_path),
                "config_sha256": sha256(config_path),
                "anchors": len(anchor_frame),
                "variants": len(config["variants"]),
                "models": len(manifest),
                "line_count": len(LINE_SPECS),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


def run(config: dict) -> pd.DataFrame:
    root = Path(config["paths"]["root"]) / "matched"
    manifest_path = root / "manifest.csv"
    design_path = root / "design.json"
    if not design_path.exists():
        raise FileNotFoundError("Prepare the matched pilots before running them.")
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    design = json.loads(design_path.read_text(encoding="utf-8"))
    configured_path = Path(design["config"])
    if design.get("config_sha256") != sha256(configured_path):
        raise RuntimeError("Matched-pilot configuration changed after preparation; prepare again.")
    pending = manifest[manifest.status != "success"].to_dict(orient="records")
    index = {value: i for i, value in manifest.model_id.items()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(config["cloudy"]["workers"])) as pool:
        futures = {pool.submit(execute_one, row, config): row["model_id"] for row in pending}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            row_index = index[result["model_id"]]
            for key, value in result.items():
                manifest.at[row_index, key] = value
            atomic_csv(manifest, manifest_path)
            print(f"{result['model_id']}: {result['status']} ({result['runtime_seconds']:.1f} s)", flush=True)
    return manifest


def summarize(config: dict, config_path: Path) -> dict:
    root = Path(config["paths"]["root"]) / "matched"
    manifest_path = root / "manifest.csv"
    design_path = root / "design.json"
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    design = json.loads(design_path.read_text(encoding="utf-8"))
    if design.get("config_sha256") != sha256(config_path):
        raise RuntimeError("Matched-pilot design predates the current pilot configuration.")
    expected_variants = {value["id"] for value in config["variants"]}
    observed_variants = set(manifest.variant_id)
    expected_models = int(design["anchors"]) * len(expected_variants)
    if len(manifest) != expected_models or observed_variants != expected_variants or manifest.model_id.duplicated().any():
        raise RuntimeError("Matched-pilot manifest does not exactly match the configured design.")
    if (manifest.status != "success").any():
        raise RuntimeError(f"{int((manifest.status != 'success').sum())} pilot models failed or remain pending.")
    tolerance = float(config["dust_calibration"]["tolerance_dex"])
    dust_rows = manifest[manifest.variant_id.str.startswith("dust_")]
    abundance_passed = bool(
        (dust_rows.gas_logOH_error_dex.abs() <= tolerance).all()
        and (dust_rows.gas_logNO_error_dex.abs() <= tolerance).all()
    )
    target_names = list(TARGET_NUMERATORS)
    for target, numerator in TARGET_NUMERATORS.items():
        manifest[target] = np.log10(manifest[numerator] / manifest["Hb_flux"])
    baseline = manifest[manifest.variant_id == "baseline"].set_index("anchor_id")
    comparison_rows = []
    decisions = {}
    thresholds = config["decision_thresholds"]
    for variant_id, group in manifest[manifest.variant_id != "baseline"].groupby("variant_id"):
        group = group.set_index("anchor_id")
        delta = group[target_names] - baseline.loc[group.index, target_names]
        absolute = delta.abs()
        maximum = float(absolute.to_numpy().max())
        median = float(np.median(absolute.to_numpy()))
        line_max = {name: float(absolute[name].max()) for name in target_names}
        if maximum <= float(thresholds["negligible_maximum_line_shift_dex"]):
            classification = "negligible_in_pilot"
        elif median >= float(thresholds["material_median_line_shift_dex"]) or maximum >= float(thresholds["material_maximum_line_shift_dex"]):
            classification = "material_requires_recovery_or_model_family"
        else:
            classification = "intermediate_global_sensitivity"
        decisions[variant_id] = {
            "classification": classification,
            "median_absolute_shift_all_lines_anchors_dex": median,
            "maximum_absolute_shift_dex": maximum,
            "maximum_absolute_shift_by_line_dex": line_max,
        }
        for anchor_id in delta.index:
            record = {"anchor_id": anchor_id, "variant_id": variant_id}
            record.update({f"delta_{name}_dex": float(delta.loc[anchor_id, name]) for name in target_names})
            comparison_rows.append(record)
    comparison = pd.DataFrame(comparison_rows)
    atomic_csv(comparison, root / "matched_line_shifts.csv")
    summary = {
        "schema_version": 1,
        "scientific_role": "matched one-factor Cloudy systematic validation",
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "models": len(manifest),
        "anchors": int(manifest.anchor_id.nunique()),
        "variants": int(manifest.variant_id.nunique()),
        "all_models_successful": True,
        "dust_fixed_gas_abundance_gate_passed": abundance_passed,
        "maximum_dust_gas_logOH_error_dex": float(dust_rows.gas_logOH_error_dex.abs().max()),
        "maximum_dust_gas_logNO_error_dex": float(dust_rows.gas_logNO_error_dex.abs().max()),
        "decision_thresholds": thresholds,
        "variant_decisions": decisions,
        "manifest_sha256": sha256(manifest_path),
        "comparison_sha256": sha256(root / "matched_line_shifts.csv"),
    }
    (root / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not abundance_passed:
        raise RuntimeError("Fixed-gas-abundance gate failed for dust pilots.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["calibrate-dust", "prepare", "run", "summarize", "all"])
    parser.add_argument("--config", default="config/scientific_validation_v3.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    if args.action in {"calibrate-dust", "all"}:
        print(json.dumps(calibrate_dust(config, config_path), indent=2), flush=True)
    if args.action in {"prepare", "all"}:
        print(json.dumps({"prepared": len(prepare(config, config_path))}, indent=2), flush=True)
    if args.action in {"run", "all"}:
        run(config)
    if args.action in {"summarize", "all"}:
        print(json.dumps(summarize(config, config_path), indent=2), flush=True)


if __name__ == "__main__":
    main()
