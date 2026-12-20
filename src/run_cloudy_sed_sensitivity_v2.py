"""Run matched blackbody versus WM-basic atmosphere sensitivity models."""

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

from run_cloudy_pilot_v2 import (
    add_ratios,
    line_list_text,
    parse_composition,
    parse_lines,
    sha256_file,
)


RATIO_COLUMNS = [
    "OIII5007_Hb", "NII6584_Ha", "OII3727_Hb", "OIII4363_5007",
    "SII6717_Ha", "SII6731_Ha", "SII6717_6731", "OI6300_Ha",
    "HeI5876_Hb", "ArIII7135_Hb", "NeIII3869_Hb", "Hd_Hb", "Hg_Hb",
]


def model_input(model: dict, config: dict) -> str:
    solar_oh12 = float(config["solar_oh12"])
    logz = float(model["oh12"]) - solar_oh12
    base_log_nh = (solar_oh12 - 12.0) + float(model["logNO"])
    return "\n".join([
        f"title IonRad v2 WM-basic sensitivity {model['model_id']}",
        (
            "table star wmbasic "
            f"{model['hardness_K']:.0f} {model['stellar_logg']:.3f} "
            f"{model['stellar_logZ']:.5f}"
        ),
        f"ionization parameter {model['logU']:.5f}",
        f"hden {model['lognH']:.5f}",
        "abundances GASS10",
        f"metals {logz:.5f} log",
        f"element nitrogen abundance {base_log_nh:.5f} log",
        "stop temperature 100 K",
        "stop efrac -2",
        "iterate to convergence",
        "print last",
        "print zone 10000",
        f"save line list \"{model['model_id']}.lin\" \"line_list.dat\" last no hash column absolute",
    ]) + "\n"


def prepare(root: Path, config: dict) -> pd.DataFrame:
    rows = []
    for model in config["models"]:
        model_dir = root / "models" / model["model_id"]
        model_dir.mkdir(parents=True, exist_ok=True)
        input_path = model_dir / f"{model['model_id']}.in"
        input_path.write_text(model_input(model, config), encoding="utf-8")
        (model_dir / "line_list.dat").write_text(line_list_text(), encoding="utf-8")
        rows.append({
            **model,
            "cloudy_version": config["cloudy_version"],
            "cloudy_executable_sha256": config["cloudy_executable_sha256"],
            "atmosphere_archive_sha256": config["atmosphere_archive_sha256"],
            "input_path": str(input_path),
            "input_sha256": sha256_file(input_path),
            "output_path": str(model_dir / f"{model['model_id']}.out"),
            "line_path": str(model_dir / f"{model['model_id']}.lin"),
            "status": "prepared",
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "manifest.csv", index=False)
    return frame


def run_one(row: dict, root: Path, config: dict) -> tuple[dict, dict]:
    model_id = row["model_id"]
    model_dir = root / "models" / model_id
    output_path = model_dir / f"{model_id}.out"
    line_path = model_dir / f"{model_id}.lin"
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            ["wsl.exe", config["cloudy_executable"], "-r", model_id],
            cwd=model_dir,
            capture_output=True,
            text=True,
            timeout=int(config["timeout_seconds_per_model"]),
            check=False,
        )
        exit_code = completed.returncode
        failure = completed.stderr.strip()
    except subprocess.TimeoutExpired:
        exit_code = -9
        failure = "per-model timeout exceeded"
    runtime = time.perf_counter() - started
    text = output_path.read_text(encoding="utf-8", errors="replace") if output_path.exists() else ""
    pairs = re.findall(r"Iteration\s+(\d+)\s+of\s+(\d+)", text)
    converged = (
        exit_code == 0
        and "Cloudy exited OK" in text
        and bool(pairs)
        and pairs[-1][0] == pairs[-1][1]
        and "PROBLEM DISASTER" not in text
    )
    actual_logoh, actual_logno = parse_composition(text)
    abundance_verified = (
        np.isfinite(actual_logoh)
        and np.isfinite(actual_logno)
        and abs(actual_logoh - (float(row["oh12"]) - 12.0)) <= 0.002
        and abs(actual_logno - float(row["logNO"])) <= 0.002
    )
    line_values = {}
    if line_path.exists():
        try:
            line_values = parse_lines(line_path)
        except ValueError as exc:
            failure = f"{failure}; {exc}".strip("; ")
    positive = bool(line_values) and all(np.isfinite(v) and v > 0 for v in line_values.values())
    success = converged and abundance_verified and positive
    if not success and not failure:
        failure = "one or more sensitivity-model gates failed"
    result = {
        "model_id": model_id,
        "exit_code": exit_code,
        "runtime_seconds": runtime,
        "cloudy_converged": converged,
        "actual_logOH": actual_logoh,
        "actual_logNO": actual_logno,
        "abundance_verified": abundance_verified,
        "finite_positive_lines": positive,
        "output_sha256": sha256_file(output_path) if output_path.exists() else "",
        "line_sha256": sha256_file(line_path) if line_path.exists() else "",
        "status": "success" if success else "failed",
        "failure_reason": failure,
    }
    return result, line_values


def execute(root: Path, config: dict) -> pd.DataFrame:
    manifest = pd.read_csv(root / "manifest.csv")
    results = []
    line_by_id = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(config["workers"])) as pool:
        futures = {
            pool.submit(run_one, row, root, config): row["model_id"]
            for row in manifest.to_dict(orient="records")
        }
        for future in concurrent.futures.as_completed(futures):
            result, line_values = future.result()
            results.append(result)
            line_by_id[result["model_id"]] = line_values
            print(f"{result['model_id']}: {result['status']} ({result['runtime_seconds']:.1f} s)", flush=True)
    by_id = {row["model_id"]: row for row in results}
    for index, row in manifest.iterrows():
        result = by_id[row["model_id"]]
        for key, value in result.items():
            manifest.at[index, key] = value
    manifest.to_csv(root / "manifest.csv", index=False)
    grid_rows = []
    for _, row in manifest[manifest["status"] == "success"].iterrows():
        record = row.to_dict()
        record.update(line_by_id[row["model_id"]])
        grid_rows.append(record)
    grid = add_ratios(pd.DataFrame(grid_rows)) if grid_rows else pd.DataFrame()
    grid.to_csv(root / "wmbasic_grid.csv", index=False)
    return grid


def compare(root: Path, blackbody_grid_path: Path) -> dict:
    wmbasic = pd.read_csv(root / "wmbasic_grid.csv")
    blackbody = pd.read_csv(blackbody_grid_path)
    merged = wmbasic.merge(
        blackbody,
        left_on="matched_blackbody_model_id",
        right_on="model_id",
        suffixes=("_wmbasic", "_blackbody"),
        validate="one_to_one",
    )
    comparison = pd.DataFrame({
        "wmbasic_model_id": merged["model_id_wmbasic"],
        "blackbody_model_id": merged["model_id_blackbody"],
    })
    max_delta = {}
    for ratio in RATIO_COLUMNS:
        delta = merged[f"{ratio}_wmbasic"] - merged[f"{ratio}_blackbody"]
        comparison[f"delta_{ratio}_dex"] = delta
        max_delta[ratio] = float(np.max(np.abs(delta)))
    comparison.to_csv(root / "matched_ratio_differences.csv", index=False)
    summary = {
        "scientific_role": "SED sensitivity test; not a production grid",
        "matched_models": int(len(comparison)),
        "all_models_successful": bool(len(comparison) == len(wmbasic) == 3),
        "maximum_absolute_WMbasic_minus_blackbody_difference_dex": max_delta,
        "production_consequence": "A blackbody-only forward model is not accepted if scientifically used ratios show material SED dependence.",
    }
    (root / "sed_sensitivity_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", default="runs/ionrad_v2_20260825/gate_b/sed_sensitivity"
    )
    parser.add_argument("--config", default="sed_config.json")
    parser.add_argument(
        "--blackbody-grid",
        default="runs/ionrad_v2_20260825/gate_b/pilot_blackbody_hardness/pilot_grid.csv",
    )
    args = parser.parse_args()
    root = Path(args.root)
    config = json.loads((root / args.config).read_text(encoding="utf-8"))
    prepare(root, config)
    execute(root, config)
    summary = compare(root, Path(args.blackbody_grid))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
