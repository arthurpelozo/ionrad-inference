#!/usr/bin/env python
"""Memory-bounded exact inference for the prospective v4.2.3 auroral panel.

The numerical posterior implementation is the frozen v4.0.6 model used for
the reference 1000-object stage. This driver supplies independent validation
rules for the 72-object auroral coverage design and starts every galaxy in a
fresh spawned process to release Nautilus/NumPy memory on Windows.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import pandas as pd
import yaml

from inference_v3 import load_artifacts
from inference_v40 import load_v40_amendment
from inference_v405 import candidate_config_v405
from inference_v406 import load_v406
from provenance_v3 import file_sha256
from run_reference_stage1000_v410 import (
    atomic_json,
    case_path,
    existing_valid,
    run_one,
)
from screen_observation_model_v40 import required_columns


class _SingleILoc:
    def __init__(self, expected_index: int, row: pd.Series):
        self.expected_index = int(expected_index)
        self.row = row

    def __getitem__(self, index: int) -> pd.Series:
        if int(index) != self.expected_index:
            raise IndexError(
                f"Isolated observation expected {self.expected_index}, got {index}."
            )
        return self.row


class _SingleObservationFrame:
    def __init__(self, expected_index: int, values: dict):
        self.iloc = _SingleILoc(expected_index, pd.Series(values))


def load_context(settings_path: Path):
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    base_path = Path(settings["base_config"])
    amendment405_path = Path(settings["likelihood_amendment_v405"])
    amendment406_path = Path(settings["likelihood_amendment_v406"])
    rows_path = Path(settings["stage_rows"])
    metadata_path = Path(settings["stage_metadata"])

    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    amendment405 = load_v40_amendment(amendment405_path)
    amendment406 = load_v406(amendment406_path)
    rows = pd.read_csv(rows_path).sort_values("analysis_order").reset_index(drop=True)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config = candidate_config_v405(base, amendment405, "baseline_all_fitted")

    expected = int(settings["expected_cases"])
    expected_panel = str(settings["expected_panel"])
    checks = {
        "expected_rows": len(rows) == expected,
        "expected_panel": set(rows.panel.astype(str)) == {expected_panel},
        "unique_rows": not rows.row_index.duplicated().any(),
        "unique_source_rows": not rows.source_row.duplicated().any(),
        "unique_targets": not rows.object_group_id.duplicated().any(),
        "analysis_order": rows.analysis_order.astype(int).tolist()
        == list(range(expected)),
        "zero_population_weights": bool((rows.population_weight == 0.0).all()),
        "finite_zero_inclusion_probability": bool(
            (rows.inclusion_probability == 0.0).all()
        ),
        "rows_hash": metadata.get("provenance", {}).get("selected_rows_sha256")
        == file_sha256(rows_path),
        "design_blind": metadata.get("selection_blind_to_new_ionrad_outputs") is True,
        "not_population_reporting": metadata.get("population_reporting_allowed")
        is False,
        "not_full_catalog": metadata.get("full_catalog_authorized") is False,
        "settings_not_population_reporting": settings["reporting"].get(
            "population_reporting_allowed"
        )
        is False,
        "settings_not_full_catalog": settings["reporting"].get(
            "full_catalog_authorized"
        )
        is False,
        "fresh_process_required": settings.get("fresh_process_per_case") is True,
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"v4.2.3 auroral prerequisites failed: {failed}.")

    sigma = amendment406["candidates"][settings["candidate"]][
        "sii_amplitude_nuisance_sigma_dex"
    ]
    if sigma is None:
        raise RuntimeError("The auroral validation requires the v4.0.6 SII nuisance.")

    observation_path = Path(amendment406["observation_table"]["output"])
    provenance = {
        "settings_sha256": file_sha256(settings_path),
        "base_config_sha256": file_sha256(base_path),
        "likelihood_v405_sha256": file_sha256(amendment405_path),
        "likelihood_v406_sha256": file_sha256(amendment406_path),
        "stage_rows_sha256": file_sha256(rows_path),
        "stage_metadata_sha256": file_sha256(metadata_path),
        "observation_table_sha256": file_sha256(observation_path),
        "scalar_likelihood_sha256": file_sha256(Path("src/inference_v406.py")),
        "vector_likelihood_sha256": file_sha256(
            Path("src/inference_sampler_v406.py")
        ),
        "core_runner_sha256": file_sha256(
            Path("src/run_reference_stage1000_v410.py")
        ),
        "runner_sha256": file_sha256(Path(__file__)),
        "candidate": settings["candidate"],
    }
    return (
        settings,
        base_path,
        base,
        config,
        amendment406,
        float(sigma),
        rows,
        checks,
        provenance,
    )


def quick_records(settings: dict, rows: pd.DataFrame, provenance: dict) -> list[dict]:
    root = Path(settings["output_root"])
    records = []
    for row in rows.itertuples(index=False):
        path = case_path(root, int(row.analysis_order), int(row.row_index))
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if value.get("provenance") == provenance:
            records.append(value)
    return records


def quick_status(settings: dict, rows: pd.DataFrame, provenance: dict) -> dict:
    records = quick_records(settings, rows, provenance)
    successful = [
        record
        for record in records
        if record.get("status") == "success" and record.get("valid") is True
    ]
    failures = [
        record
        for record in records
        if record.get("status") != "success" or record.get("valid") is not True
    ]
    return {
        "expected": len(rows),
        "records_present": len(records),
        "successful_valid": len(successful),
        "failed_or_invalid_pending_retry": len(failures),
        "remaining_until_complete": len(rows) - len(successful),
    }


def prepare_payloads(settings_path: Path):
    (
        settings,
        base_path,
        base,
        config,
        amendment406,
        sigma,
        rows,
        checks,
        provenance,
    ) = load_context(settings_path)
    observations = pd.read_csv(
        Path(amendment406["observation_table"]["output"]),
        usecols=required_columns(list(base["emulator"]["targets"])),
    )
    selected = observations.iloc[rows.row_index.astype(int).to_numpy()].copy()
    selected.index = rows.analysis_order.astype(int).to_numpy()
    if selected.source_row.astype(int).tolist() != rows.source_row.astype(int).tolist():
        raise RuntimeError("Selected observation/source identities do not match rows.")

    pending = []
    root = Path(settings["output_root"])
    for row in rows.itertuples(index=False):
        if existing_valid(
            case_path(root, int(row.analysis_order), int(row.row_index)), provenance
        ):
            continue
        observed = selected.loc[int(row.analysis_order)]
        pending.append((row._asdict(), observed.to_dict()))
    del observations, selected
    gc.collect()
    shared = {
        "settings": settings,
        "base_path": str(base_path),
        "config": config,
        "amendment406": amendment406,
        "sigma": float(sigma),
        "provenance": provenance,
    }
    return settings, rows, provenance, checks, shared, pending


def run_isolated(shared: dict, row_values: dict, observation_values: dict) -> dict:
    threads = str(shared["settings"]["blas_threads_per_process"])
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = threads
    row = SimpleNamespace(**row_values)
    observations = _SingleObservationFrame(int(row.row_index), observation_values)
    artifacts = load_artifacts(shared["config"], Path(shared["base_path"]))
    result = run_one(
        row,
        observations,
        artifacts,
        shared["config"],
        shared["amendment406"],
        float(shared["sigma"]),
        shared["settings"],
        shared["provenance"],
    )
    result["memory_bounded_execution"] = {"fresh_process_per_case": True}
    atomic_json(
        result,
        case_path(
            Path(shared["settings"]["output_root"]),
            int(row.analysis_order),
            int(row.row_index),
        ),
    )
    return {
        "analysis_order": int(row.analysis_order),
        "row_index": int(row.row_index),
        "status": result["status"],
        "valid": result.get("valid") is True,
        "elapsed_seconds": float(result["elapsed_seconds"]),
        "failure_reason": result.get("failure_reason"),
    }


def run(settings_path: Path, workers: int) -> None:
    settings, rows, provenance, _, shared, pending = prepare_payloads(settings_path)
    maximum_workers = int(settings["maximum_workers"])
    if workers < 1 or workers > maximum_workers:
        raise RuntimeError(
            f"workers must be between 1 and {maximum_workers}; got {workers}."
        )
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    progress = root / "auroral_exact_progress_v423.json"
    started = time.perf_counter()
    initial = quick_status(settings, rows, provenance)
    atomic_json(
        {
            "status": "running_memory_bounded",
            "workers": int(workers),
            "fresh_process_per_case": True,
            "invocation_pending": len(pending),
            **initial,
        },
        progress,
    )
    completed_this_invocation = 0
    failed_this_invocation = 0
    with ProcessPoolExecutor(
        max_workers=int(workers),
        max_tasks_per_child=1,
    ) as executor:
        futures = {
            executor.submit(run_isolated, shared, row, observed): row
            for row, observed in pending
        }
        for future in as_completed(futures):
            row = futures[future]
            completed_this_invocation += 1
            try:
                result = future.result()
                if not result["valid"]:
                    failed_this_invocation += 1
            except Exception as error:
                failed_this_invocation += 1
                result = {
                    "analysis_order": int(row["analysis_order"]),
                    "row_index": int(row["row_index"]),
                    "status": "worker_crashed",
                    "valid": False,
                    "failure_reason": f"{type(error).__name__}: {error}",
                }
            current = quick_status(settings, rows, provenance)
            atomic_json(
                {
                    "status": "running_memory_bounded",
                    "workers": int(workers),
                    "fresh_process_per_case": True,
                    "invocation_completed": completed_this_invocation,
                    "invocation_pending": len(pending),
                    "invocation_failed": failed_this_invocation,
                    "elapsed_seconds": time.perf_counter() - started,
                    "last_result": result,
                    **current,
                },
                progress,
            )
            print(
                f"order={result['analysis_order']} status={result['status']} "
                f"valid={result['valid']} invocation="
                f"{completed_this_invocation}/{len(pending)}",
                flush=True,
            )
    final = quick_status(settings, rows, provenance)
    atomic_json(
        {
            "status": "complete"
            if final["successful_valid"] == len(rows)
            else "partial",
            "workers": int(workers),
            "fresh_process_per_case": True,
            "invocation_completed": completed_this_invocation,
            "invocation_pending": len(pending),
            "invocation_failed": failed_this_invocation,
            "elapsed_seconds": time.perf_counter() - started,
            **final,
        },
        progress,
    )


def run_single(settings_path: Path, analysis_order: int) -> dict:
    _, _, _, _, shared, pending = prepare_payloads(settings_path)
    selected = [
        (row, observed)
        for row, observed in pending
        if int(row["analysis_order"]) == int(analysis_order)
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"Analysis order {analysis_order} is not present exactly once in pending cases."
        )
    row, observed = selected[0]
    with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as executor:
        result = executor.submit(run_isolated, shared, row, observed).result()
    print(json.dumps(result, indent=2))
    return result


def summarize(settings_path: Path) -> dict:
    settings, _, _, _, _, _, rows, _, provenance = load_context(settings_path)
    records = quick_records(settings, rows, provenance)
    if len(records) != len(rows):
        raise RuntimeError(f"Auroral exact stage incomplete: {len(records)}/{len(rows)}.")
    if any(record.get("status") != "success" for record in records):
        raise RuntimeError("Auroral exact stage contains failed records.")

    validation_parameters = list(settings["reporting"]["validation_parameters"])
    output_rows = []
    for record in sorted(records, key=lambda value: value["analysis_order"]):
        posterior = record["posterior"]
        names = posterior["parameter_names"]
        row = {
            "analysis_order": record["analysis_order"],
            "row_index": record["row_index"],
            "source_row": record["source_row"],
            "plate": record["plate"],
            "mjd": record["mjd"],
            "fiber": record["fiber"],
            "status": record["status"],
            "valid": record.get("valid") is True,
            "weighted_effective_sample_size": posterior[
                "weighted_effective_sample_size"
            ],
            "ppc_p_value": record["posterior_predictive"][
                "posterior_predictive_p_value"
            ],
        }
        for name in validation_parameters:
            index = names.index(name)
            for quantile in ("q025", "q16", "q50", "q84", "q975"):
                row[f"{name}_{quantile}"] = posterior[quantile][index]
            row[f"{name}_boundary_mass"] = posterior["boundary_fraction"][index]
        output_rows.append(row)

    root = Path(settings["output_root"])
    output_path = root / "auroral_exact_rows_v423.csv"
    pd.DataFrame(output_rows).to_csv(output_path, index=False)
    valid = sum(record.get("valid") is True for record in records)
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "cases": len(records),
        "successful": len(records),
        "valid": valid,
        "all_cases_valid": valid == len(records),
        "population_reporting_allowed": False,
        "full_catalog_authorized": False,
        "rows": str(output_path),
        "rows_sha256": file_sha256(output_path),
        "provenance": provenance,
    }
    atomic_json(result, root / "auroral_exact_summary_v423.json")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("preflight", "status", "case", "run", "summarize")
    )
    parser.add_argument("--config", default="config/auroral_exact_v423.yaml")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--analysis-order", type=int)
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "preflight":
        settings, rows, provenance, checks, _, pending = prepare_payloads(path)
        print(
            json.dumps(
                {
                    "passed": True,
                    "checks": checks,
                    "workers_requested": int(args.workers),
                    "maximum_workers": int(settings["maximum_workers"]),
                    "expected": len(rows),
                    "pending": len(pending),
                    "current": quick_status(settings, rows, provenance),
                    "fresh_process_per_case": True,
                    "population_reporting_allowed": False,
                    "full_catalog_authorized": False,
                },
                indent=2,
            )
        )
    elif args.action == "status":
        settings, _, _, _, _, _, rows, _, provenance = load_context(path)
        print(json.dumps(quick_status(settings, rows, provenance), indent=2))
    elif args.action == "case":
        if args.analysis_order is None:
            parser.error("case requires --analysis-order")
        run_single(path, int(args.analysis_order))
    elif args.action == "run":
        run(path, int(args.workers))
    else:
        summarize(path)


if __name__ == "__main__":
    main()
