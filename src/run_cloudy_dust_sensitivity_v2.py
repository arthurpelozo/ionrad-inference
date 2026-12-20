"""Matched dusty/depleted Cloudy anchors for the IonRad v2 systematic bracket."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inference_v2 import load_config, sha256_file
from run_cloudy_bpass_pilot_v2 import RATIO_COLUMNS
from run_cloudy_pilot_v2 import add_ratios, line_list_text, parse_composition, parse_lines


def anchors(config: dict) -> pd.DataFrame:
    source = Path(config["dust_sensitivity"]["anchors_source"])
    if not source.exists():
        raise FileNotFoundError("The completed BPASS single/binary pilot is required.")
    frame = pd.read_csv(source)
    frame = frame[frame["evolution_family"] == "binary"].sort_values("pair_id")
    if len(frame) != 3:
        raise RuntimeError(f"Expected three binary BPASS anchors, found {len(frame)}.")
    return frame


def model_input(row: dict, config: dict, model_id: str) -> str:
    grid = config["grid"]
    sensitivity = config["dust_sensitivity"]
    gas_logz = float(row["oh12"]) - float(grid["solar_oh12"])
    base_log_nh = (float(grid["solar_oh12"]) - 12.0) + float(row["logNO"])
    return "\n".join(
        [
            f"title IonRad v2 dust/depletion sensitivity {model_id}",
            (
                f"table star \"{config['paths']['bpass_ascii']}\" "
                f"{float(row['age_yr']):.10g} {float(row['stellar_logZ_absolute']):.6f}"
            ),
            f"ionization parameter {float(row['logU']):.6f}",
            f"hden {float(row['lognH']):.6f}",
            f"abundances {grid['abundance_set']} no grains",
            f"metals {gas_logz:.6f} log",
            f"element nitrogen abundance {base_log_nh:.6f} log",
            (
                "metals deplete Jenkins2009 "
                f"Fstar={float(sensitivity['jenkins_fstar']):.3f} "
                f"limit {float(sensitivity['depletion_factor_upper_limit']):.3f}"
            ),
            f"grains {sensitivity['grains']} {gas_logz:.6f} log",
            f"stop temperature {float(grid['stopping']['temperature_K']):.0f} K",
            f"stop efrac {np.log10(float(grid['stopping']['electron_fraction'])):.6f}",
            "iterate to convergence",
            "print last",
            "print zone 10000",
            (
                f"save line list \"{model_id}.lin\" "
                "\"line_list.dat\" last no hash column absolute"
            ),
        ]
    ) + "\n"


def prepare(config: dict) -> pd.DataFrame:
    root = Path(config["dust_sensitivity"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, row in enumerate(anchors(config).to_dict(orient="records")):
        model_id = f"dust{number:02d}"
        model_dir = root / "models" / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        input_path = model_dir / f"{model_id}.in"
        input_path.write_text(model_input(row, config, model_id), encoding="utf-8")
        (model_dir / "line_list.dat").write_text(line_list_text(), encoding="utf-8")
        rows.append(
            {
                "model_id": model_id,
                "pair_id": row["pair_id"],
                "oh12": row["oh12"],
                "logU": row["logU"],
                "logNO": row["logNO"],
                "lognH": row["lognH"],
                "age_yr": row["age_yr"],
                "stellar_logZ_absolute": row["stellar_logZ_absolute"],
                "config_sha256": sha256_file(Path("config/galaxy.yaml")),
                "input_path": str(input_path),
                "input_sha256": sha256_file(input_path),
                "output_path": str(model_dir / f"{model_id}.out"),
                "line_path": str(model_dir / f"{model_id}.lin"),
                "status": "prepared",
                "failure_reason": "",
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(root / "manifest.csv", index=False)
    return manifest


def run_one(row: dict, config: dict) -> tuple[dict, dict]:
    model_id = row["model_id"]
    model_dir = Path(row["input_path"]).parent
    output_path = Path(row["output_path"])
    line_path = Path(row["line_path"])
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
            timeout=int(config["grid"]["execution"]["timeout_seconds_per_model"]),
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
    line_values = {}
    if line_path.exists():
        try:
            line_values = parse_lines(line_path)
        except ValueError as error:
            failure = f"{failure}; {error}".strip("; ")
    positive = bool(line_values) and all(np.isfinite(value) and value > 0 for value in line_values.values())
    success = converged and np.isfinite(actual_logoh) and np.isfinite(actual_logno) and positive
    if not success and not failure:
        failure = "one or more convergence, composition, or line-output gates failed"
    return (
        {
            "model_id": model_id,
            "exit_code": exit_code,
            "runtime_seconds": runtime,
            "cloudy_converged": converged,
            "actual_gas_logOH": actual_logoh,
            "actual_gas_logNO": actual_logno,
            "finite_positive_lines": positive,
            "output_sha256": sha256_file(output_path) if output_path.exists() else "",
            "line_sha256": sha256_file(line_path) if line_path.exists() else "",
            "status": "success" if success else "failed",
            "failure_reason": failure,
        },
        line_values,
    )


def execute(config: dict) -> pd.DataFrame:
    root = Path(config["dust_sensitivity"]["root"])
    manifest = pd.read_csv(root / "manifest.csv", keep_default_na=False)
    pending = manifest[manifest["status"] != "success"]
    outputs = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, len(pending))) as pool:
        futures = {pool.submit(run_one, row, config): row["model_id"] for row in pending.to_dict(orient="records")}
        for future in concurrent.futures.as_completed(futures):
            record, lines = future.result()
            outputs[record["model_id"]] = lines
            index = manifest.index[manifest["model_id"] == record["model_id"]][0]
            for key, value in record.items():
                manifest.at[index, key] = value
            manifest.to_csv(root / "manifest.csv", index=False)
            print(f"{record['model_id']}: {record['status']} ({record['runtime_seconds']:.1f} s)", flush=True)
    grid_rows = []
    for row in manifest[manifest["status"] == "success"].to_dict(orient="records"):
        lines = outputs.get(row["model_id"]) or parse_lines(Path(row["line_path"]))
        grid_rows.append({**row, **lines})
    grid = add_ratios(pd.DataFrame(grid_rows)) if grid_rows else pd.DataFrame()
    grid.to_csv(root / "dust_depletion_grid.csv", index=False)
    return grid


def summarize(config: dict) -> dict:
    root = Path(config["dust_sensitivity"]["root"])
    dusty = pd.read_csv(root / "dust_depletion_grid.csv")
    primary = anchors(config)
    merged = primary.merge(dusty, on="pair_id", suffixes=("_primary", "_dust"), validate="one_to_one")
    comparison = merged[["pair_id", "model_id_primary", "model_id_dust", "oh12_primary", "logU_primary", "age_yr_primary"]].copy()
    maximum = {}
    for ratio in RATIO_COLUMNS:
        delta = merged[f"{ratio}_dust"] - merged[f"{ratio}_primary"]
        comparison[f"delta_{ratio}_dex"] = delta
        maximum[ratio] = float(np.max(np.abs(delta)))
    comparison.to_csv(root / "matched_dust_depletion_differences.csv", index=False)
    threshold = float(config["dust_sensitivity"]["material_difference_threshold_dex"])
    manifest = pd.read_csv(root / "manifest.csv")
    current_anchors = anchors(config).to_dict(orient="records")
    inputs_match = True
    for number, anchor in enumerate(current_anchors):
        model_id = f"dust{number:02d}"
        manifest_row = manifest[manifest["model_id"] == model_id]
        if len(manifest_row) != 1:
            inputs_match = False
            continue
        input_path = Path(manifest_row.iloc[0]["input_path"])
        inputs_match &= bool(
            input_path.exists()
            and input_path.read_text(encoding="utf-8") == model_input(anchor, config, model_id)
            and manifest_row.iloc[0]["input_sha256"] == sha256_file(input_path)
        )
    summary = {
        "scientific_role": "three-anchor matched grains-plus-depletion systematic bracket",
        "models_expected": 3,
        "models_successful": int(len(dusty)),
        "all_models_successful": bool(
            len(dusty) == 3
            and (manifest["status"] == "success").all()
            and inputs_match
        ),
        "physical_inputs_match_current_config": bool(inputs_match),
        "depletion_law": f"Jenkins2009 Fstar={config['dust_sensitivity']['jenkins_fstar']} limit {config['dust_sensitivity']['depletion_factor_upper_limit']}",
        "grain_model": config["dust_sensitivity"]["grains"],
        "maximum_absolute_dust_minus_primary_difference_dex": maximum,
        "ratios_exceeding_material_threshold": {name: value for name, value in maximum.items() if value >= threshold},
        "interpretation": "This is a matched systematic bracket, not a substitute production grid; inferred-parameter sensitivity must be reported before publication.",
        "manifest_sha256": sha256_file(root / "manifest.csv"),
        "grid_sha256": sha256_file(root / "dust_depletion_grid.csv"),
        "comparison_sha256": sha256_file(root / "matched_dust_depletion_differences.csv"),
        "anchor_source_sha256": sha256_file(Path(config["dust_sensitivity"]["anchors_source"])),
        "config_sha256": sha256_file(Path("config/galaxy.yaml")),
    }
    (root / "dust_depletion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "summarize", "all"])
    parser.add_argument("--config", default="config/galaxy.yaml")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    if args.action in {"prepare", "all"}:
        print(f"Prepared {len(prepare(config))} dust/depletion anchors.")
    if args.action in {"run", "all"}:
        execute(config)
    if args.action in {"summarize", "all"}:
        value = summarize(config)
        print(json.dumps(value, indent=2))
        if not value["all_models_successful"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
