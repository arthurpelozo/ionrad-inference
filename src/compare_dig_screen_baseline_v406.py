"""Paired v4.0.6 MAP baseline for the frozen v4.0.7 development screen."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from inference_v3 import load_artifacts, map_estimate
from inference_v406 import FluxPosteriorV406
from provenance_v3 import file_sha256
from run_sii_synthetic_pilot_v406 import build_observation
from screen_dig_fraction_v407 import load_context
from screen_observation_model_v405 import atomic_json


def stable_seed(base: int, label: str) -> int:
    return int(base) + int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "big")


def provenance(settings_path: Path, settings: dict) -> dict:
    paths = {
        "screen_settings": settings_path,
        "base_config": Path(settings["base_config"]),
        "likelihood_v405": Path(settings["likelihood_amendment_v405"]),
        "likelihood_v406": Path(settings["likelihood_amendment_v406"]),
        "expanded_summary": Path(settings["expanded_recovery_summary"]),
        "supplemental_manifest": Path(settings["supplemental_manifest"]),
        "inference_v406": Path("src/inference_v406.py"),
        "runner": Path(__file__),
    }
    return {f"{name}_sha256": file_sha256(path) for name, path in paths.items()}


def output_root(settings: dict) -> Path:
    return Path(settings["output_root"]) / "paired_baseline_v406"


def run_case(settings_path: Path, case_id: str) -> dict:
    settings, cases, base_path, _, config, amendment406, _ = load_context(settings_path)
    case = {value["case_id"]: value for value in cases}[case_id]
    root = output_root(settings)
    output = root / "cases" / f"{case_id}.json"
    record = {
        "schema_version": 1,
        "diagnostic_only": True,
        "case_id": case_id,
        "case_kind": case["case_kind"],
        "family": case["family"],
        "anchor_id": case["anchor_id"],
        "variant_id": case["variant_id"],
        "status": "failed",
        "provenance": provenance(settings_path, settings),
    }
    started = time.perf_counter()
    try:
        artifacts = load_artifacts(config, base_path)
        observation_settings = dict(settings)
        observation_settings["seed"] = int(settings["synthetic_observation_seed"])
        observation, truth, calibration_slope = build_observation(
            case, artifacts, config, observation_settings
        )
        sigma = amendment406["candidates"]["sii_amp_sigma0p25"][
            "sii_amplitude_nuisance_sigma_dex"
        ]
        posterior = FluxPosteriorV406(
            observation,
            artifacts,
            config,
            amendment406["sii_amplitude_nuisance"],
            float(sigma),
        )
        estimate, log_probability = map_estimate(
            posterior, stable_seed(int(settings["seed"]), f"v406:{case_id}")
        )
        record.update(
            status="success",
            elapsed_seconds=time.perf_counter() - started,
            parameter_names=posterior.parameter_names,
            map=estimate.tolist(),
            log_probability_at_map=float(log_probability),
            truth=truth,
            calibration_tilt_slope=calibration_slope,
        )
    except Exception as error:
        record.update(
            failure_reason=f"{type(error).__name__}: {error}",
            elapsed_seconds=time.perf_counter() - started,
        )
    atomic_json(record, output)
    return {"case_id": case_id, "status": record["status"], "elapsed_seconds": record["elapsed_seconds"]}


def collect(settings_path: Path):
    settings, cases, _, _, _, _, _ = load_context(settings_path)
    expected = provenance(settings_path, settings)
    records = []
    for case in cases:
        path = output_root(settings) / "cases" / f"{case['case_id']}.json"
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if value.get("provenance") == expected:
            records.append(value)
    return settings, cases, expected, records


def status(settings_path: Path) -> dict:
    settings, cases, _, records = collect(settings_path)
    return {
        "expected": len(cases),
        "completed": len(records),
        "successful": sum(record.get("status") == "success" for record in records),
        "remaining": len(cases) - len(records),
        "output_root": str(output_root(settings)),
    }


def run(settings_path: Path, workers: int | None) -> None:
    settings, cases, expected, records = collect(settings_path)
    done = {
        record["case_id"]
        for record in records
        if record.get("status") == "success" and record.get("provenance") == expected
    }
    pending = [case for case in cases if case["case_id"] not in done]
    previous = {
        name: os.environ.get(name)
        for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]
    }
    for name in previous:
        os.environ[name] = "1"
    try:
        with ProcessPoolExecutor(
            max_workers=int(workers or settings["workers"]), max_tasks_per_child=1
        ) as executor:
            futures = {
                executor.submit(run_case, settings_path, case["case_id"]): case
                for case in pending
            }
            for future in as_completed(futures):
                value = future.result()
                current = status(settings_path)
                print(
                    f"case={value['case_id']} status={value['status']} "
                    f"elapsed={value['elapsed_seconds']:.1f}s "
                    f"total={current['completed']}/{current['expected']}",
                    flush=True,
                )
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def summarize(settings_path: Path) -> dict:
    settings, cases, expected, records = collect(settings_path)
    if len(records) != len(cases) or any(record["status"] != "success" for record in records):
        raise RuntimeError("The paired v4.0.6 MAP baseline is incomplete.")
    candidate = pd.read_csv(
        Path(settings["output_root"]) / "dig_fraction_screen_rows_v407.csv"
    ).set_index("case_id")
    rows = []
    for record in records:
        names = record["parameter_names"]
        row = {
            "case_id": record["case_id"],
            "family": record["family"],
            "variant_id": record["variant_id"],
        }
        for name in ["oh12", "logU", "logNO", "lognH", "ebv"]:
            bias = float(record["map"][names.index(name)]) - float(record["truth"][name])
            row[f"bias_v406_{name}"] = bias
            row[f"bias_v407_{name}"] = float(candidate.loc[record["case_id"], f"bias_{name}"])
        row["map_fDIG_v407"] = float(candidate.loc[record["case_id"], "map_fDIG"])
        rows.append(row)
    frame = pd.DataFrame(rows)
    dig = frame[frame.variant_id == "DIG_f0.40"]
    same = frame[frame.family == "same_family"]
    result = {
        "schema_version": 1,
        "scientific_role": "paired MAP attribution of the apparent v4.0.7 improvement",
        "diagnostic_only": True,
        "cases": len(frame),
        "DIG_f0p40": {
            "median_logU_bias_v406_MAP": float(dig.bias_v406_logU.median()),
            "median_logU_bias_v407_MAP": float(dig.bias_v407_logU.median()),
            "absolute_bias_improvement_dex": float(
                abs(dig.bias_v406_logU.median()) - abs(dig.bias_v407_logU.median())
            ),
            "median_map_fDIG_v407": float(dig.map_fDIG_v407.median()),
        },
        "same_family": {
            name: {
                "median_absolute_bias_v406_MAP": float(same[f"bias_v406_{name}"].abs().median()),
                "median_absolute_bias_v407_MAP": float(same[f"bias_v407_{name}"].abs().median()),
            }
            for name in ["oh12", "logU", "logNO", "lognH", "ebv"]
        },
        "interpretation": "A candidate effect requires paired MAP improvement; comparison with the v4.0.6 posterior median alone is not causal attribution.",
        "production_authorized": False,
        "provenance": expected,
    }
    root = output_root(settings)
    table = root / "paired_map_rows_v406_v407.csv"
    frame.to_csv(table, index=False)
    result["rows_sha256"] = file_sha256(table)
    atomic_json(result, root / "paired_map_summary_v406_v407.json")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "status", "summarize"))
    parser.add_argument("--config", default="config/dig_fraction_screen_v407.yaml")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "run":
        run(path, args.workers)
    elif args.action == "status":
        print(json.dumps(status(path), indent=2))
    else:
        summarize(path)


if __name__ == "__main__":
    main()

