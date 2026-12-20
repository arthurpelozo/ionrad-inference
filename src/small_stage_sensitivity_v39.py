"""Valid-record-only sensitivity analysis for v3.9 stages 100 and 1000."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
import pandas as pd

import inference_v3
from inference_v2 import TARGET_OBSERVATIONS
from production_grid_v2 import sha256_file
from runtime_v39 import activate_runtime, load_context
from small_stage_sensitivity_v31 import variant_configs, weighted_quantile
from validate_stage_v3 import atomic_json


def required_columns(targets: list[str]) -> list[str]:
    columns = {"Hb_flux", "Hb_err"}
    for target in targets:
        columns.update(TARGET_OBSERVATIONS[target][:2])
    return sorted(columns)


def load_valid_records(root: Path) -> tuple[list[dict], int]:
    records, excluded = [], 0
    for database in sorted(root.glob("shard_*.sqlite")):
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        query = (
            "SELECT row_index,status,valid,q16_json,q50_json,q84_json,"
            "posterior_dtype,posterior_shape_json,posterior_zlib FROM results"
        )
        columns = [value[0] for value in connection.execute(query).description]
        for values in connection.execute(query):
            record = dict(zip(columns, values))
            if record["status"] == "success" and int(record["valid"]) == 1:
                records.append(record)
            else:
                excluded += 1
        connection.close()
    return records, excluded


def run(config_path: Path, runtime_path: Path, stage: str) -> dict:
    config, runtime = load_context(config_path, runtime_path)
    activate_runtime()
    artifacts = inference_v3.load_artifacts(config, config_path)
    root = Path("runs/ionrad_v3_20260910/gate_f/survey_v39") / f"stage_{stage}"
    validation_path = root / "stage_validation_v39.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if validation.get("stage_gate_passed") is not True:
        raise RuntimeError(f"Baseline stage {stage} did not pass v3.9 validation.")
    records, excluded = load_valid_records(root)
    if len(records) != int(validation["counts"]["valid"]):
        raise RuntimeError("Valid-record count differs from stage validation.")
    observation_table = pd.read_csv(
        Path(config["paths"]["selected_catalog"]),
        usecols=required_columns(artifacts.targets),
    )
    names = artifacts.features + ["ebv", "log_flux_scale"]
    variants = variant_configs(config)
    outputs = []
    for record in records:
        dtype = np.dtype(record["posterior_dtype"])
        shape = tuple(json.loads(record["posterior_shape_json"]))
        samples = (
            np.frombuffer(zlib.decompress(record["posterior_zlib"]), dtype=dtype)
            .reshape(shape)
            .astype(float)
            .reshape(-1, len(names))
        )
        row = observation_table.iloc[int(record["row_index"])].copy()
        baseline_observation = inference_v3.build_flux_observation(
            row,
            artifacts.targets,
            int(config["inference"]["minimum_usable_lines"]),
            config,
        )
        baseline = inference_v3.FluxPosterior(
            baseline_observation, artifacts, config
        )
        baseline_logp = np.asarray([baseline(theta) for theta in samples])
        q16, q50, q84 = (
            np.asarray(json.loads(record[key]), dtype=float)
            for key in ("q16_json", "q50_json", "q84_json")
        )
        width = np.maximum((q84 - q16) / 2.0, 1e-6)
        for variant_name, (variant_config, omit_oi) in variants.items():
            variant_row = row.copy()
            if omit_oi:
                flux, error, _ = TARGET_OBSERVATIONS["OI6300_Hb"]
                variant_row[flux], variant_row[error] = np.nan, np.nan
            observation = inference_v3.build_flux_observation(
                variant_row,
                artifacts.targets,
                int(variant_config["inference"]["minimum_usable_lines"]),
                variant_config,
            )
            posterior = inference_v3.FluxPosterior(
                observation, artifacts, variant_config
            )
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
            alternative_median = np.asarray(
                [
                    weighted_quantile(samples[:, index], weights, 0.5)
                    for index in range(len(names))
                ]
            )
            standardized = np.abs(alternative_median - q50) / width
            for index, name in enumerate(names):
                outputs.append(
                    {
                        "stage": stage,
                        "row_index": int(record["row_index"]),
                        "variant": variant_name,
                        "parameter": name,
                        "importance_ess": ess,
                        "absolute_median_shift_in_baseline_sigma": float(
                            standardized[index]
                        ),
                    }
                )
    frame = pd.DataFrame(outputs)
    metrics_path = root / "sensitivity_importance_metrics_v39.csv.gz"
    frame.to_csv(
        metrics_path,
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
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
            "passed": bool(
                median <= float(settings["maximum_median_shift_in_baseline_sigma"])
                and p90 <= float(settings["maximum_p90_shift_in_baseline_sigma"])
                and ess >= float(settings["minimum_importance_ess"])
            ),
        }
    passed = bool(report) and all(value["passed"] for value in report.values())
    summary = {
        "schema_version": 2,
        "stage": stage,
        "small_stage_sensitivity_gate_passed": passed,
        "sampler_valid_objects_analyzed": len(records),
        "invalid_or_failed_objects_excluded": excluded,
        "variants": report,
        "method": "importance reweighting of stored valid baseline posterior draws; low ESS or threshold failure requires direct rerun or model revision",
        "stage_validation_sha256": sha256_file(validation_path),
        "metrics_sha256": sha256_file(metrics_path),
    }
    summary_path = root / "sensitivity_summary_v39.json"
    atomic_json(summary, summary_path)
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit(2)
    return summary


def consolidate(config_path: Path, runtime_path: Path) -> dict:
    load_context(config_path, runtime_path)
    survey_root = Path("runs/ionrad_v3_20260910/gate_f/survey_v39")
    reports = []
    for stage in ("100", "1000"):
        path = survey_root / f"stage_{stage}/sensitivity_summary_v39.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    summary = {
        "schema_version": 2,
        "small_stage_sensitivity_gate_passed": all(
            value["small_stage_sensitivity_gate_passed"] for value in reports
        ),
        "stages": reports,
    }
    output = survey_root / "small_stage_sensitivity_summary_v39.json"
    atomic_json(summary, output)
    print(json.dumps(summary, indent=2))
    if not summary["small_stage_sensitivity_gate_passed"]:
        raise SystemExit(2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "consolidate"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--runtime", default="config/runtime_v39.yaml")
    parser.add_argument("--stage", choices=["100", "1000"])
    args = parser.parse_args()
    if args.action == "run":
        if not args.stage:
            raise ValueError("--stage is required for action=run")
        run(Path(args.config), Path(args.runtime), args.stage)
    else:
        consolidate(Path(args.config), Path(args.runtime))


if __name__ == "__main__":
    main()
