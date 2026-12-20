"""Parallel, provenance-safe out-of-family recovery for IonRad v3.9."""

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

import inference_v3
from production_grid_v2 import TARGET_NUMERATORS, sha256_file
from runtime_v39 import activate_runtime, load_context, provenance
from synthetic_recovery_v3 import synthetic_row
import systematic_recovery_v3 as legacy


ADVERSARIAL_VARIANTS = {"lyman_tau_1", "tauLy1_adversarial"}


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def input_paths(config: dict) -> dict[str, Path]:
    run_root = Path(config["paths"]["run_root"])
    return {
        "pilot_manifest": run_root / "validation/cloudy_pilots/matched/manifest.csv",
        "mixture_cases": run_root / "validation/v31/supplemental_pilots/mixture_cases.csv",
        "physical_cases": run_root / "validation/v31/supplemental_pilots/physical_alternative_cases.csv",
    }


def expected_provenance(
    config: dict, config_path: Path, runtime_path: Path, runtime: dict
) -> dict:
    value = provenance(config, config_path, runtime_path, runtime)
    for name, path in input_paths(config).items():
        if not path.is_file():
            raise FileNotFoundError(path)
        value[f"{name}_sha256"] = sha256_file(path)
    return value


def build_cases(config: dict) -> list[dict]:
    paths = input_paths(config)
    manifest = pd.read_csv(paths["pilot_manifest"])
    for target, numerator in TARGET_NUMERATORS.items():
        manifest[target] = np.log10(manifest[numerator] / manifest.Hb_flux)
    anchors = list(config["out_of_family_recovery"]["reserved_anchor_ids"])
    selected = manifest[
        manifest.anchor_id.isin(anchors)
        & manifest.variant_id.isin(legacy.VARIANTS)
    ].sort_values(["variant_id", "anchor_id"])
    cases = [
        {
            "case_id": f"{row.anchor_id}_{row.variant_id}",
            "case_kind": "pilot",
            "row": row.to_dict(),
        }
        for _, row in selected.iterrows()
    ]
    mixture = pd.read_csv(paths["mixture_cases"]).sort_values("case_id")
    cases.extend(
        {"case_id": str(row.case_id), "case_kind": "mixture", "row": row.to_dict()}
        for _, row in mixture.iterrows()
    )
    physical = pd.read_csv(paths["physical_cases"]).sort_values("case_id")
    cases.extend(
        {
            "case_id": str(row.case_id),
            "case_kind": "extended_physics",
            "row": row.to_dict(),
        }
        for _, row in physical.iterrows()
    )
    expected = legacy.expected_case_count(config)
    identifiers = [case["case_id"] for case in cases]
    if len(cases) != expected or len(set(identifiers)) != expected:
        raise RuntimeError(
            f"Out-of-family case construction is not one-to-one: {len(cases)}/{expected}."
        )
    return cases


def run_case(task: dict, config_name: str, runtime_name: str) -> dict:
    config_path, runtime_path = Path(config_name), Path(runtime_name)
    config, runtime = load_context(config_path, runtime_path)
    activate_runtime()
    artifacts = inference_v3.load_artifacts(config, config_path)
    case_id, case_kind = task["case_id"], task["case_kind"]
    row = pd.Series(task["row"])
    case_seed = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:4], "big")
    rng = np.random.default_rng(int(config["recovery"]["seed"]) + case_seed)
    ebv, log_amplitude = 0.2, 2.0
    prefix = "" if case_kind == "pilot" else "truth_"
    truth = {
        "oh12": float(row[f"{prefix}oh12"]),
        "logU": float(row[f"{prefix}logU"]),
        "logNO": float(row[f"{prefix}logNO"]),
        "lognH": float(row[f"{prefix}lognH"]),
        "source_logAgeYr": float(
            row.logAgeYr if case_kind == "pilot" else row.truth_source_logAgeYr
        ),
        "stellar_logZ_absolute": float(
            row.stellar_logZ_absolute
            if case_kind == "pilot"
            else row.truth_stellar_logZ_absolute
        ),
        "ebv": ebv,
        "log_flux_scale": log_amplitude,
    }
    recovery_config = json.loads(json.dumps(config))
    recovery_config["recovery"]["missing_line_probability"] = 0.0
    observation = synthetic_row(
        row, artifacts.targets, ebv, log_amplitude, recovery_config, rng
    )
    variant = (
        str(row.variant_id)
        if case_kind in {"pilot", "extended_physics"}
        else f"{row.family}_f{float(row.secondary_hbeta_fraction):.2f}"
    )
    record = {
        "schema_version": 2,
        "case_id": case_id,
        "anchor_id": str(row.anchor_id),
        "variant_id": variant,
        "case_kind": case_kind,
        "truth": truth,
        "latent_source_coordinates_not_used_as_truth_gates": True,
        "provenance": expected_provenance(config, config_path, runtime_path, runtime),
    }
    started = time.perf_counter()
    try:
        result = inference_v3.infer_row(
            observation,
            artifacts,
            config,
            int(config["recovery"]["seed"]) + case_seed + 1,
            1,
        )
        result.pop("samples")
        record.update(status="success", valid=bool(result["valid"]), result=result)
    except Exception as error:  # a failed case remains an explicit gate failure
        record.update(
            status="failed",
            valid=False,
            failure_reason=f"{type(error).__name__}: {error}",
        )
    record["elapsed_seconds"] = time.perf_counter() - started
    root = Path(runtime["outputs"]["out_of_family_root"]) / "cases"
    atomic_json(record, root / f"{case_id}.json")
    return {
        "case_id": case_id,
        "status": record["status"],
        "valid": record["valid"],
        "elapsed_seconds": record["elapsed_seconds"],
    }


def pending_cases(
    cases: list[dict], root: Path, expected: dict, retry_invalid: bool
) -> list[dict]:
    pending = []
    for case in cases:
        path = root / "cases" / f"{case['case_id']}.json"
        reusable = False
        if path.is_file():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
                reusable = (
                    previous.get("status") == "success"
                    and previous.get("provenance") == expected
                    and (not retry_invalid or previous.get("valid") is True)
                )
            except (OSError, json.JSONDecodeError):
                reusable = False
        if not reusable:
            pending.append(case)
    return pending


def run(
    config_path: Path,
    runtime_path: Path,
    workers: int | None,
    max_cases: int | None,
    retry_invalid: bool,
) -> None:
    config, runtime = load_context(config_path, runtime_path)
    cases = build_cases(config)
    root = Path(runtime["outputs"]["out_of_family_root"])
    expected = expected_provenance(config, config_path, runtime_path, runtime)
    pending = pending_cases(cases, root, expected, retry_invalid)
    if max_cases is not None:
        pending = pending[:max_cases]
    worker_count = int(workers or runtime["sampler_override"]["workers"])
    if not pending:
        print("No pending out-of-family cases.", flush=True)
        return
    with ProcessPoolExecutor(
        max_workers=worker_count, max_tasks_per_child=1
    ) as executor:
        futures = {
            executor.submit(run_case, task, str(config_path), str(runtime_path)): task
            for task in pending
        }
        for future in as_completed(futures):
            value = future.result()
            print(
                f"out_of_family={value['case_id']} status={value['status']} "
                f"valid={value['valid']} elapsed={value['elapsed_seconds']:.1f}s",
                flush=True,
            )


def summarize(config_path: Path, runtime_path: Path) -> dict:
    config, runtime = load_context(config_path, runtime_path)
    expected_cases = build_cases(config)
    expected_ids = {case["case_id"] for case in expected_cases}
    root = Path(runtime["outputs"]["out_of_family_root"])
    paths = sorted((root / "cases").glob("*.json"))
    cases = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    actual_ids = {case.get("case_id") for case in cases}
    if actual_ids != expected_ids or len(cases) != len(expected_cases):
        raise RuntimeError(
            f"Out-of-family recovery incomplete: {len(actual_ids & expected_ids)}/"
            f"{len(expected_ids)} expected; extra={sorted(actual_ids - expected_ids)[:5]}."
        )
    expected = expected_provenance(config, config_path, runtime_path, runtime)
    stale = [case["case_id"] for case in cases if case.get("provenance") != expected]
    if stale:
        raise RuntimeError(f"Stale out-of-family records: {stale[:10]}")

    names = ["oh12", "logU", "logNO", "lognH", "ebv"]
    bias_rows = []
    for case in cases:
        row = {
            "case_id": case["case_id"],
            "variant_id": case["variant_id"],
            "anchor_id": case["anchor_id"],
            "case_kind": case["case_kind"],
            "status": case["status"],
            "valid": bool(case["valid"]),
        }
        if case["status"] == "success" and case["valid"] is True:
            order, medians = case["result"]["parameter_names"], case["result"]["q50"]
            for name in names:
                row[f"bias_{name}"] = float(
                    medians[order.index(name)] - case["truth"][name]
                )
        bias_rows.append(row)
    frame = pd.DataFrame(bias_rows)
    frame.to_csv(root / "out_of_family_biases.csv", index=False)
    valid_frame = frame[(frame.status == "success") & frame.valid].copy()
    thresholds = config["out_of_family_recovery"]["maximum_absolute_median_bias"]
    expected_variants = sorted(frame.variant_id.unique())
    parameter_gates = {}
    for name in names:
        medians = valid_frame.groupby("variant_id")[f"bias_{name}"].median()
        missing_variants = sorted(set(expected_variants) - set(medians.index))
        required = medians[~medians.index.isin(ADVERSARIAL_VARIANTS)]
        maximum = float(required.abs().max()) if len(required) and not missing_variants else None
        passed = maximum is not None and maximum <= float(thresholds[name])
        parameter_gates[name] = {
            "maximum_absolute_required_variant_median_bias": maximum,
            "maximum_allowed": float(thresholds[name]),
            "missing_valid_variants": missing_variants,
            "passed": bool(passed),
            "median_bias_by_variant": {key: float(value) for key, value in medians.items()},
            "adversarial_variants_excluded_from_nominal_gate": sorted(ADVERSARIAL_VARIANTS),
        }
    count = len(cases)
    successful = sum(case["status"] == "success" for case in cases)
    valid = sum(case["status"] == "success" and case["valid"] is True for case in cases)
    success_fraction, valid_fraction = successful / count, valid / count
    passed = (
        success_fraction >= float(config["out_of_family_recovery"]["minimum_success_fraction"])
        and valid_fraction >= float(runtime["acceptance"]["out_of_family_minimum_valid_fraction"])
        and all(value["passed"] for value in parameter_gates.values())
    )
    summary = {
        "schema_version": 2,
        "out_of_family_recovery_gate_passed": bool(passed),
        "cases_expected": count,
        "cases_successful": successful,
        "cases_sampler_valid": valid,
        "success_fraction": success_fraction,
        "sampler_valid_fraction_of_all_expected": valid_fraction,
        "bias_statistics_use_only_sampler_valid_cases": True,
        "dig_and_multi_hii_mixture_cases_included": sum(
            case["case_kind"] == "mixture" for case in cases
        ),
        "extended_physical_cases_included": sum(
            case["case_kind"] == "extended_physics" for case in cases
        ),
        "parameter_gates": parameter_gates,
        "latent_source_coordinates_and_derived_hardness_not_used_as_truth_gates": True,
        "extreme_optical_depth_is_reported_but_not_a_nominal_population_gate": True,
        "provenance": expected,
    }
    summary_path = root / "systematic_recovery_summary_v39.json"
    atomic_json(summary, summary_path)
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit(2)
    return summary


def status(config_path: Path, runtime_path: Path) -> dict:
    config, runtime = load_context(config_path, runtime_path)
    expected = len(build_cases(config))
    current_provenance = expected_provenance(
        config, config_path, runtime_path, runtime
    )
    root = Path(runtime["outputs"]["out_of_family_root"]) / "cases"
    records = []
    for path in root.glob("*.json") if root.exists() else []:
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            pass
    current = [
        row for row in records if row.get("provenance") == current_provenance
    ]
    return {
        "expected": expected,
        "completed": len(current),
        "stale_records_excluded": len(records) - len(current),
        "successful": sum(row.get("status") == "success" for row in current),
        "valid": sum(row.get("status") == "success" and row.get("valid") is True for row in current),
        "failed_or_invalid": sum(row.get("status") != "success" or row.get("valid") is not True for row in current),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "summarize", "status"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--runtime", default="config/runtime_v39.yaml")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--retry-invalid", action="store_true")
    args = parser.parse_args()
    config_path, runtime_path = Path(args.config), Path(args.runtime)
    if args.action == "run":
        run(config_path, runtime_path, args.workers, args.max_cases, args.retry_invalid)
    elif args.action == "summarize":
        summarize(config_path, runtime_path)
    else:
        print(json.dumps(status(config_path, runtime_path), indent=2))


if __name__ == "__main__":
    main()
