"""Importance-reweighted prior, calibration, extinction, and [O I] checks."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
import pandas as pd
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import FluxPosterior, build_flux_observation, load_artifacts
from provenance_v3 import verify_manifest


def weighted_quantile(values: np.ndarray, weights: np.ndarray, probability: float) -> float:
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    return float(np.interp(probability, cumulative, values))


def required_columns(targets: list[str]) -> list[str]:
    columns = {"Hb_flux", "Hb_err"}
    for target in targets:
        columns.update(TARGET_OBSERVATIONS[target][:2])
    return sorted(columns)


def load_records(root: Path) -> list[dict]:
    records = []
    for database in sorted(root.glob("shard_*.sqlite")):
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        query = "SELECT row_index,status,q16_json,q50_json,q84_json,posterior_dtype,posterior_shape_json,posterior_zlib FROM results"
        columns = [value[0] for value in connection.execute(query).description]
        records.extend(dict(zip(columns, values)) for values in connection.execute(query))
        connection.close()
    return records


def variant_configs(config: dict) -> dict[str, tuple[dict, bool]]:
    settings = config["v31_validation"]["robustness"]["small_stage_sensitivity"]
    prior = copy.deepcopy(config)
    prior["inference"]["prior_sensitivity_normal"] = settings["weak_normal_prior"]
    cal3, cal5 = copy.deepcopy(config), copy.deepcopy(config)
    cal3["inference"]["calibration_fractional_floor"] = 0.03
    cal5["inference"]["calibration_fractional_floor"] = 0.05
    calzetti = copy.deepcopy(config)
    calzetti["inference"]["extinction_law_id"] = "Calzetti00"
    calzetti["inference"]["extinction_rv"] = 4.05
    tilt = copy.deepcopy(config)
    tilt["inference"]["calibration_log_wavelength_tilt_sigma"] = float(
        settings["wavelength_tilt_sigma_sensitivity"]
    )
    return {
        "weak_normal_prior": (prior, False),
        "calibration_floor_3pct": (cal3, False),
        "calibration_floor_5pct": (cal5, False),
        "calzetti_attenuation": (calzetti, False),
        "wavelength_correlated_calibration_tilt": (tilt, False),
        "omit_OI6300": (config, True),
    }


def run(config: dict, config_path: Path, stage: str) -> dict:
    artifacts = load_artifacts(config, config_path)
    root = Path(config["paths"]["survey_root"]) / f"stage_{stage}"
    validation = json.loads((root / "stage_validation.json").read_text(encoding="utf-8"))
    if validation.get("stage_gate_passed") is not True:
        raise RuntimeError(f"Baseline stage {stage} did not pass validation.")
    records = load_records(root)
    if len(records) != int(stage) or any(record["status"] != "success" for record in records):
        raise RuntimeError(f"Stage {stage} is incomplete for sensitivity analysis.")
    observation_table = pd.read_csv(Path(config["paths"]["selected_catalog"]), usecols=required_columns(artifacts.targets))
    names = artifacts.features + ["ebv", "log_flux_scale"]
    variants = variant_configs(config)
    outputs = []
    for record in records:
        dtype = np.dtype(record["posterior_dtype"])
        shape = tuple(json.loads(record["posterior_shape_json"]))
        samples = np.frombuffer(zlib.decompress(record["posterior_zlib"]), dtype=dtype).reshape(shape).astype(float).reshape(-1, len(names))
        row = observation_table.iloc[int(record["row_index"])].copy()
        baseline_observation = build_flux_observation(row, artifacts.targets, int(config["inference"]["minimum_usable_lines"]), config)
        baseline = FluxPosterior(baseline_observation, artifacts, config)
        baseline_logp = np.asarray([baseline(theta) for theta in samples])
        q16, q50, q84 = (np.asarray(json.loads(record[key]), dtype=float) for key in ("q16_json", "q50_json", "q84_json"))
        width = np.maximum((q84 - q16) / 2.0, 1e-6)
        for variant_name, (variant_config, omit_oi) in variants.items():
            variant_row = row.copy()
            if omit_oi:
                flux, error, _ = TARGET_OBSERVATIONS["OI6300_Hb"]
                variant_row[flux], variant_row[error] = np.nan, np.nan
            observation = build_flux_observation(variant_row, artifacts.targets, int(variant_config["inference"]["minimum_usable_lines"]), variant_config)
            posterior = FluxPosterior(observation, artifacts, variant_config)
            alternative_logp = np.asarray([posterior(theta) for theta in samples])
            log_weights = alternative_logp - baseline_logp
            finite = np.isfinite(log_weights)
            if not finite.any():
                weights = np.full(len(samples), 1.0 / len(samples))
                ess = 0.0
            else:
                log_weights[~finite] = -np.inf
                weights = np.exp(log_weights - np.max(log_weights))
                weights /= weights.sum()
                ess = float(1.0 / np.sum(weights**2))
            alternative_median = np.asarray([weighted_quantile(samples[:, index], weights, 0.5) for index in range(len(names))])
            standardized = np.abs(alternative_median - q50) / width
            for index, name in enumerate(names):
                outputs.append({"stage": stage, "row_index": int(record["row_index"]), "variant": variant_name, "parameter": name, "importance_ess": ess, "absolute_median_shift_in_baseline_sigma": float(standardized[index])})
    frame = pd.DataFrame(outputs)
    frame.to_csv(root / "sensitivity_importance_metrics.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    settings = config["v31_validation"]["robustness"]["small_stage_sensitivity"]
    report = {}
    scientific_names = ["oh12", "logU", "logNO", "lognH", "ebv"]
    for variant, block in frame[frame.parameter.isin(scientific_names)].groupby("variant"):
        median = float(block.absolute_median_shift_in_baseline_sigma.median())
        p90 = float(block.absolute_median_shift_in_baseline_sigma.quantile(0.90))
        ess = float(block.groupby("row_index").importance_ess.first().median())
        report[variant] = {
            "median_absolute_shift_in_baseline_sigma": median,
            "p90_absolute_shift_in_baseline_sigma": p90,
            "median_importance_ess": ess,
            "passed": bool(median <= float(settings["maximum_median_shift_in_baseline_sigma"]) and p90 <= float(settings["maximum_p90_shift_in_baseline_sigma"]) and ess >= float(settings["minimum_importance_ess"])),
        }
    passed = all(value["passed"] for value in report.values())
    summary = {"stage": stage, "small_stage_sensitivity_gate_passed": passed, "objects": len(records), "variants": report, "method": "importance reweighting of stored baseline posterior draws; failure requires a direct rerun or model revision"}
    (root / "sensitivity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit(2)
    return summary


def consolidate(config: dict) -> dict:
    stages = [str(value) for value in config["v31_validation"]["robustness"]["small_stage_sensitivity"]["stages"]]
    reports = []
    for stage in stages:
        path = Path(config["paths"]["survey_root"]) / f"stage_{stage}/sensitivity_summary.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing small-stage sensitivity report: {path}")
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    summary = {"small_stage_sensitivity_gate_passed": all(value["small_stage_sensitivity_gate_passed"] for value in reports), "stages": reports}
    Path(config["paths"]["small_stage_sensitivity_summary"]).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["small_stage_sensitivity_gate_passed"]:
        raise SystemExit(2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "consolidate"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--stage", choices=["100", "1000"])
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ok, detail = verify_manifest(Path(config["paths"]["code_manifest"]))
    if not ok:
        raise RuntimeError(f"Code-freeze gate failed: {detail}")
    if args.action == "run":
        if not args.stage:
            raise ValueError("--stage is required for action=run")
        run(config, config_path, args.stage)
    else:
        consolidate(config)


if __name__ == "__main__":
    main()
