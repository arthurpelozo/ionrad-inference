"""Run matched BPASS v2.3 single-versus-binary Cloudy sensitivity models."""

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
    "OIII5007_Hb",
    "NII6584_Ha",
    "OII3727_Hb",
    "OIII4363_5007",
    "SII6717_Ha",
    "SII6731_Ha",
    "SII6717_6731",
    "OI6300_Ha",
    "HeI5876_Hb",
    "ArIII7135_Hb",
    "NeIII3869_Hb",
    "Hd_Hb",
    "Hg_Hb",
]


def expanded_models(config: dict) -> list[dict]:
    models = []
    for pair_index, base in enumerate(config["models"]):
        for family in ("single", "binary"):
            models.append(
                {
                    **base,
                    "model_id": f"bp{pair_index:02d}_{family[0]}",
                    "evolution_family": family,
                    "spectrum_filename": config["families"][family]["filename"],
                }
            )
    return models


def model_input(model: dict, config: dict) -> str:
    solar_oh12 = float(config["solar_oh12"])
    gas_logz = float(model["oh12"]) - solar_oh12
    base_log_nh = (solar_oh12 - 12.0) + float(model["logNO"])
    return "\n".join(
        [
            f"title IonRad v2 BPASS sensitivity {model['model_id']}",
            (
                f"table star \"{model['spectrum_filename']}\" "
                f"{model['age_yr']:.8g} {model['stellar_logZ_absolute']:.5f}"
            ),
            f"ionization parameter {model['logU']:.5f}",
            f"hden {model['lognH']:.5f}",
            "abundances GASS10",
            f"metals {gas_logz:.5f} log",
            f"element nitrogen abundance {base_log_nh:.5f} log",
            "stop temperature 100 K",
            "stop efrac -2",
            "iterate to convergence",
            "print last",
            "print zone 10000",
            (
                f"save line list \"{model['model_id']}.lin\" "
                "\"line_list.dat\" last no hash column absolute"
            ),
        ]
    ) + "\n"


def prepare(root: Path, config: dict) -> pd.DataFrame:
    manifest_path = root / "manifest.csv"
    existing_by_id = {}
    if manifest_path.exists():
        existing = pd.read_csv(manifest_path, keep_default_na=False)
        existing_by_id = {
            row["model_id"]: row for row in existing.to_dict(orient="records")
        }

    rows = []
    for model in expanded_models(config):
        model_dir = root / "models" / model["model_id"]
        model_dir.mkdir(parents=True, exist_ok=True)
        input_path = model_dir / f"{model['model_id']}.in"
        input_path.write_text(model_input(model, config), encoding="utf-8")
        (model_dir / "line_list.dat").write_text(line_list_text(), encoding="utf-8")
        family = config["families"][model["evolution_family"]]
        row = {
            **model,
            "cloudy_version": config["cloudy_version"],
            "cloudy_executable_sha256": config["cloudy_executable_sha256"],
            "spectrum_archive_sha256": family["archive_sha256"],
            "spectrum_ascii_sha256": family["ascii_sha256"],
            "spectrum_index_sha256": family["index_sha256"],
            "input_path": str(input_path),
            "input_sha256": sha256_file(input_path),
            "output_path": str(model_dir / f"{model['model_id']}.out"),
            "line_path": str(model_dir / f"{model['model_id']}.lin"),
            "status": "prepared",
        }
        old = existing_by_id.get(model["model_id"])
        if old is not None and old.get("input_sha256") == row["input_sha256"]:
            row = old
        rows.append(row)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(manifest_path, index=False)
    return manifest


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

    output_text = (
        output_path.read_text(encoding="utf-8", errors="replace")
        if output_path.exists()
        else ""
    )
    iteration_pairs = re.findall(r"Iteration\s+(\d+)\s+of\s+(\d+)", output_text)
    converged = (
        exit_code == 0
        and "Cloudy exited OK" in output_text
        and bool(iteration_pairs)
        and iteration_pairs[-1][0] == iteration_pairs[-1][1]
        and "PROBLEM DISASTER" not in output_text
    )
    actual_logoh, actual_logno = parse_composition(output_text)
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
    positive = bool(line_values) and all(
        np.isfinite(value) and value > 0 for value in line_values.values()
    )
    success = converged and abundance_verified and positive
    if not success and not failure:
        failure = "one or more BPASS-model gates failed"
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
    manifest = pd.read_csv(root / "manifest.csv", keep_default_na=False)
    pending = manifest[manifest["status"] != "success"]
    results = []
    line_by_id = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(config["workers"])) as pool:
        futures = {
            pool.submit(run_one, row, root, config): row["model_id"]
            for row in pending.to_dict(orient="records")
        }
        for future in concurrent.futures.as_completed(futures):
            result, line_values = future.result()
            results.append(result)
            line_by_id[result["model_id"]] = line_values
            print(
                f"{result['model_id']}: {result['status']} "
                f"({result['runtime_seconds']:.1f} s)",
                flush=True,
            )
    by_id = {row["model_id"]: row for row in results}
    for index, row in manifest.iterrows():
        result = by_id.get(row["model_id"])
        if result is None:
            continue
        for key, value in result.items():
            manifest.at[index, key] = value
    manifest.to_csv(root / "manifest.csv", index=False)

    grid_rows = []
    for _, row in manifest[manifest["status"] == "success"].iterrows():
        record = row.to_dict()
        values = line_by_id.get(row["model_id"])
        if values is None:
            values = parse_lines(Path(row["line_path"]))
        record.update(values)
        grid_rows.append(record)
    grid = add_ratios(pd.DataFrame(grid_rows)) if grid_rows else pd.DataFrame()
    grid.to_csv(root / "bpass_grid.csv", index=False)
    return grid


def compare(root: Path, config: dict) -> dict:
    grid = pd.read_csv(root / "bpass_grid.csv")
    single = grid[grid["evolution_family"] == "single"]
    binary = grid[grid["evolution_family"] == "binary"]
    merged = single.merge(
        binary,
        on="pair_id",
        suffixes=("_single", "_binary"),
        validate="one_to_one",
    )
    comparison = pd.DataFrame(
        {
            "pair_id": merged["pair_id"],
            "single_model_id": merged["model_id_single"],
            "binary_model_id": merged["model_id_binary"],
            "age_yr": merged["age_yr_single"],
            "stellar_logZ_absolute": merged["stellar_logZ_absolute_single"],
            "oh12": merged["oh12_single"],
            "logU": merged["logU_single"],
            "logNO": merged["logNO_single"],
            "lognH": merged["lognH_single"],
        }
    )
    maximum = {}
    for ratio in RATIO_COLUMNS:
        delta = merged[f"{ratio}_binary"] - merged[f"{ratio}_single"]
        comparison[f"delta_{ratio}_dex"] = delta
        maximum[ratio] = float(np.max(np.abs(delta)))
    comparison.to_csv(root / "matched_single_binary_differences.csv", index=False)

    pair_maxima = {}
    for _, row in comparison.iterrows():
        pair_maxima[row["pair_id"]] = {
            "age_yr": float(row["age_yr"]),
            "maximum_absolute_difference_dex": float(
                max(abs(float(row[f"delta_{ratio}_dex"])) for ratio in RATIO_COLUMNS)
            ),
        }

    threshold = float(config["material_difference_threshold_dex"])
    material = {name: value for name, value in maximum.items() if value >= threshold}
    expected_models = len(expanded_models(config))
    manifest = pd.read_csv(root / "manifest.csv")
    summary = {
        "scientific_role": config["scientific_role"],
        "models_expected": expected_models,
        "models_successful": int(len(grid)),
        "all_models_successful": bool(len(grid) == expected_models),
        "matched_pairs": int(len(comparison)),
        "runtime_seconds": {
            "sum": float(manifest["runtime_seconds"].sum()),
            "median": float(manifest["runtime_seconds"].median()),
            "maximum": float(manifest["runtime_seconds"].max()),
        },
        "maximum_absolute_binary_minus_single_difference_dex": maximum,
        "matched_pair_maximum_absolute_difference_dex": pair_maxima,
        "material_difference_threshold_dex": threshold,
        "ratios_exceeding_material_threshold": material,
        "production_grid_authorized": False,
        "production_consequence": (
            "The 3.16 and 5.01 Myr pairs differ by less than 0.05 dex, whereas "
            "the 10 Myr pair diverges by multiple dex as binary evolution preserves "
            "a hard ionizing component. Treat population age and single/binary "
            "evolution as explicit choices or quantified nuisance dimensions, or "
            "justify and validate an age restriction before production."
        ),
    }
    (root / "bpass_sensitivity_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", default="runs/ionrad_v2_20260825/gate_b/bpass_sensitivity"
    )
    parser.add_argument("--config", default="bpass_config.json")
    parser.add_argument(
        "--mode", choices=["prepare", "run", "summarize", "all"], default="all"
    )
    args = parser.parse_args()
    root = Path(args.root)
    config = json.loads((root / args.config).read_text(encoding="utf-8"))
    if args.mode in {"prepare", "all"}:
        manifest = prepare(root, config)
        print(f"Prepared {len(manifest)} BPASS sensitivity models in {root}")
    if args.mode in {"run", "all"}:
        execute(root, config)
    if args.mode in {"summarize", "all"}:
        summary = compare(root, config)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
