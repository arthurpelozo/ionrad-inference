"""Focused MAP ablation of the prospective v4.0.8 DIG-only likelihood."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from expanded_recovery_v406 import load_context as load_expanded_context
from inference_v3 import load_artifacts, map_estimate
from inference_v40 import load_v40_amendment
from inference_v405 import candidate_config_v405
from inference_v408 import FluxPosteriorV408, load_v408
from provenance_v3 import file_sha256
from run_sii_synthetic_pilot_v406 import build_observation
from screen_dig_fraction_v407 import atomic_json, baseline_cases, stable_seed


def load_context(settings_path: Path):
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    expanded_summary = json.loads(
        Path(settings["expanded_recovery_summary"]).read_text(encoding="utf-8")
    )
    if expanded_summary.get("expanded_recovery_primary_gate_passed") is not False:
        raise RuntimeError("v4.0.8 requires the frozen failed v4.0.6 gate.")

    expanded_path = Path(settings["expanded_recovery_config"])
    _, expanded_cases, _, _, _, _ = load_expanded_context(expanded_path)
    available = {case["case_id"]: case for case in expanded_cases}
    available.update(baseline_cases(Path(settings["supplemental_manifest"])))
    declared = [str(value) for value in settings["cases"]]
    if len(declared) != len(set(declared)):
        raise RuntimeError("The v4.0.8 screen contains duplicate cases.")
    missing = sorted(set(declared) - set(available))
    if missing:
        raise RuntimeError(f"Missing v4.0.8 cases: {missing}.")
    cases = [available[case_id] for case_id in declared]

    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    amendment405 = load_v40_amendment(Path(settings["likelihood_amendment_v405"]))
    amendment408 = load_v408(Path(settings["likelihood_amendment_v408"]))
    config = candidate_config_v405(base, amendment405, "baseline_all_fitted")
    return settings, cases, base_path, config, amendment408


def provenance(settings_path: Path, settings: dict) -> dict:
    paths = {
        "settings": settings_path,
        "base_config": Path(settings["base_config"]),
        "likelihood_v405": Path(settings["likelihood_amendment_v405"]),
        "likelihood_v408": Path(settings["likelihood_amendment_v408"]),
        "expanded_summary": Path(settings["expanded_recovery_summary"]),
        "supplemental_manifest": Path(settings["supplemental_manifest"]),
        "inference_v408": Path("src/inference_v408.py"),
        "runner": Path(__file__),
    }
    return {f"{name}_sha256": file_sha256(path) for name, path in paths.items()}


def case_path(root: Path, case_id: str) -> Path:
    return root / "cases" / f"{case_id}.json"


def make_posterior(
    case: dict,
    settings: dict,
    base_path: Path,
    config: dict,
    amendment408: dict,
):
    artifacts = load_artifacts(config, base_path)
    observation_settings = dict(settings)
    observation_settings["seed"] = int(settings["synthetic_observation_seed"])
    observation, truth, calibration_slope = build_observation(
        case, artifacts, config, observation_settings
    )
    posterior = FluxPosteriorV408(
        observation,
        artifacts,
        config,
        amendment408["dig_fraction_nuisance"],
        amendment408["dig_component_transform"],
    )
    truth["fDIG"] = (
        float(case["variant_id"].split("f")[-1])
        if case["family"] == "DIG"
        else 0.0
    )
    return posterior, truth, calibration_slope


def run_case(settings_path: Path, case_id: str) -> dict:
    settings, cases, base_path, config, amendment408 = load_context(settings_path)
    lookup = {case["case_id"]: case for case in cases}
    if case_id not in lookup:
        raise ValueError(f"Unregistered v4.0.8 screen case {case_id!r}.")
    case = lookup[case_id]
    expected = provenance(settings_path, settings)
    output = case_path(Path(settings["output_root"]), case_id)
    record = {
        "schema_version": 1,
        "diagnostic_only": True,
        "case_id": case_id,
        "case_kind": case["case_kind"],
        "family": case["family"],
        "anchor_id": case["anchor_id"],
        "variant_id": case["variant_id"],
        "status": "failed",
        "provenance": expected,
    }
    started = time.perf_counter()
    try:
        posterior, truth, calibration_slope = make_posterior(
            case, settings, base_path, config, amendment408
        )
        estimate, log_probability = map_estimate(
            posterior, stable_seed(int(settings["seed"]), case_id)
        )
        names, residuals = posterior.posterior_predictive_residuals(estimate)
        span = posterior.bounds[:, 1] - posterior.bounds[:, 0]
        near_boundary = (
            (estimate <= posterior.bounds[:, 0] + 0.01 * span)
            | (estimate >= posterior.bounds[:, 1] - 0.01 * span)
        )
        record.update(
            status="success",
            elapsed_seconds=time.perf_counter() - started,
            parameter_names=posterior.parameter_names,
            map=estimate.tolist(),
            log_probability_at_map=float(log_probability),
            truth=truth,
            calibration_tilt_slope=calibration_slope,
            near_boundary=near_boundary.tolist(),
            standardized_residual_at_map={
                name: float(value) for name, value in zip(names, residuals)
            },
            covariance_note=(
                "primary-coordinate covariance retained for MAP ablation only"
            ),
        )
    except Exception as error:
        record.update(
            failure_reason=f"{type(error).__name__}: {error}",
            elapsed_seconds=time.perf_counter() - started,
        )
    atomic_json(record, output)
    return {
        "case_id": case_id,
        "status": record["status"],
        "elapsed_seconds": record["elapsed_seconds"],
    }


def collect(settings_path: Path):
    settings, cases, _, _, _ = load_context(settings_path)
    expected = provenance(settings_path, settings)
    records = []
    for case in cases:
        path = case_path(Path(settings["output_root"]), case["case_id"])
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
        "failed": sum(record.get("status") != "success" for record in records),
        "remaining": len(cases) - len(records),
        "output_root": settings["output_root"],
    }


def run(settings_path: Path, workers: int | None) -> None:
    settings, cases, expected, records = collect(settings_path)
    done = {
        record["case_id"]
        for record in records
        if record.get("status") == "success"
        and record.get("provenance") == expected
    }
    pending = [case for case in cases if case["case_id"] not in done]
    if not pending:
        print("No pending v4.0.8 MAP-screen cases.", flush=True)
        return
    root = Path(settings["output_root"])
    progress_path = root / "progress_v408.json"
    started = time.perf_counter()
    thread_names = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]
    previous_threads = {name: os.environ.get(name) for name in thread_names}
    for name in thread_names:
        os.environ[name] = "1"
    try:
        with ProcessPoolExecutor(
            max_workers=int(workers or settings["workers"]), max_tasks_per_child=1
        ) as executor:
            futures = {
                executor.submit(run_case, settings_path, case["case_id"]): case
                for case in pending
            }
            for number, future in enumerate(as_completed(futures), start=1):
                value = future.result()
                current = status(settings_path)
                atomic_json(
                    {
                        "status": "running",
                        **current,
                        "invocation_completed": number,
                        "invocation_total": len(pending),
                        "elapsed_seconds": time.perf_counter() - started,
                        "last_case_id": value["case_id"],
                    },
                    progress_path,
                )
                print(
                    f"case={value['case_id']} status={value['status']} "
                    f"elapsed={value['elapsed_seconds']:.1f}s "
                    f"total={current['completed']}/{current['expected']}",
                    flush=True,
                )
    finally:
        for name, value in previous_threads.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    final = status(settings_path)
    atomic_json(
        {
            "status": "complete" if final["remaining"] == 0 else "partial",
            **final,
            "elapsed_seconds": time.perf_counter() - started,
        },
        progress_path,
    )


def summarize(settings_path: Path) -> dict:
    settings, cases, expected, records = collect(settings_path)
    if len(records) != len(cases):
        raise RuntimeError(f"v4.0.8 MAP screen incomplete: {len(records)}/{len(cases)}.")
    rows = []
    physical_names = ["oh12", "logU", "logNO", "lognH", "ebv"]
    for record in records:
        row = {
            key: record[key]
            for key in (
                "case_id",
                "case_kind",
                "family",
                "anchor_id",
                "variant_id",
                "status",
            )
        }
        if record["status"] == "success":
            names = record["parameter_names"]
            for name in physical_names:
                row[f"bias_{name}"] = float(record["map"][names.index(name)]) - float(
                    record["truth"][name]
                )
            row["map_fDIG"] = float(record["map"][names.index("fDIG")])
            row["truth_fDIG"] = float(record["truth"]["fDIG"])
            row["log_probability_at_map"] = float(
                record["log_probability_at_map"]
            )
        rows.append(row)
    frame = pd.DataFrame(rows)
    successful = frame[frame.status == "success"].copy()
    same = successful[successful.family == "same_family"]
    dig40 = successful[successful.variant_id == "DIG_f0.40"]
    limits = settings["diagnostic_targets"][
        "maximum_same_family_median_absolute_bias"
    ]
    same_metrics = {
        name: {
            "median_absolute_bias": float(same[f"bias_{name}"].abs().median()),
            "maximum_allowed": float(limits[name]),
            "passed": bool(
                same[f"bias_{name}"].abs().median() <= float(limits[name])
            ),
        }
        for name in physical_names
    }
    dig_logu = float(dig40.bias_logU.median())
    dig_limit = float(
        settings["diagnostic_targets"][
            "maximum_absolute_median_logU_bias_DIG_f0p40"
        ]
    )
    passed = bool(
        len(successful) == len(cases)
        and len(dig40) == 8
        and abs(dig_logu) <= dig_limit
        and all(metric["passed"] for metric in same_metrics.values())
    )
    root = Path(settings["output_root"])
    table_path = root / "dig_only_screen_rows_v408.csv"
    frame.to_csv(table_path, index=False)
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "diagnostic_only": True,
        "cases_expected": len(cases),
        "cases_successful": len(successful),
        "same_family_metrics": same_metrics,
        "DIG_f0p40": {
            "cases": len(dig40),
            "median_logU_bias": dig_logu,
            "maximum_absolute_allowed": dig_limit,
            "passed": bool(len(dig40) == 8 and abs(dig_logu) <= dig_limit),
            "median_recovered_fDIG": float(dig40.map_fDIG.median()),
            "median_absolute_fDIG_error": float(
                (dig40.map_fDIG - dig40.truth_fDIG).abs().median()
            ),
            "cases_with_map_fDIG_above_0p20": int((dig40.map_fDIG > 0.2).sum()),
            "truth_fDIG": 0.4,
        },
        "same_family_fDIG": {
            "median": float(same.map_fDIG.median()),
            "maximum": float(same.map_fDIG.max()),
        },
        "screen_passed": passed,
        "decision": (
            "eligible_for_small_exact_prospective_comparison"
            if passed
            else "reject_or_revise_v408_before_exact_sampling"
        ),
        "production_authorized": False,
        "mixture_covariance_calibration_still_required": True,
        "rows_sha256": file_sha256(table_path),
        "provenance": expected,
    }
    atomic_json(result, root / "dig_only_screen_summary_v408.json")
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("preflight", "case", "run", "status", "summarize")
    )
    parser.add_argument("--config", default="config/dig_only_screen_v408.yaml")
    parser.add_argument("--case-id")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "preflight":
        settings, cases, _, _, _ = load_context(path)
        print(
            json.dumps(
                {
                    "passed": True,
                    "cases": len(cases),
                    "output_root": settings["output_root"],
                },
                indent=2,
            )
        )
    elif args.action == "case":
        if not args.case_id:
            parser.error("--case-id is required")
        print(json.dumps(run_case(path, args.case_id), indent=2))
    elif args.action == "run":
        run(path, args.workers)
    elif args.action == "status":
        print(json.dumps(status(path), indent=2))
    else:
        summarize(path)


if __name__ == "__main__":
    main()

