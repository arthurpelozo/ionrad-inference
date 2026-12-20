"""Memory-bounded resume driver for the frozen v4.1.0 reference stage.

The scientific computation and record provenance remain those of
``run_reference_stage1000_v410.py``.  This driver changes only process
lifetime: every target runs in a fresh spawned process, so allocations held by
NumPy/Nautilus are returned to Windows after each target instead of
accumulating across a long-lived shard.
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
from provenance_v3 import file_sha256
from run_reference_stage1000_v410 import (
    atomic_json,
    case_path,
    existing_valid,
    load_context,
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
    failures = [record for record in records if record.get("status") != "success"]
    return {
        "expected": len(rows),
        "records_present": len(records),
        "successful_valid": len(successful),
        "failed_records_pending_retry": len(failures),
        "remaining_until_1000_valid": len(rows) - len(successful),
    }


def prepare_payloads(settings_path: Path):
    (
        settings,
        base_path,
        base,
        config,
        amendment406,
        sigma,
        _,
        rows,
        _,
        provenance,
    ) = load_context(settings_path)
    observations = pd.read_csv(
        Path(amendment406["observation_table"]["output"]),
        usecols=required_columns(list(base["emulator"]["targets"])),
    )
    selected = observations.iloc[rows.row_index.astype(int).to_numpy()].copy()
    selected.index = rows.analysis_order.astype(int).to_numpy()
    if selected.source_row.astype(int).tolist() != rows.source_row.astype(int).tolist():
        raise RuntimeError("Selected observation/source identities do not match stage rows.")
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
        "safe_runner_sha256": file_sha256(Path(__file__)),
    }
    return settings, rows, provenance, shared, pending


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
    result["memory_bounded_execution"] = {
        "fresh_process_per_case": True,
        "safe_runner_sha256": shared["safe_runner_sha256"],
    }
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
    settings, rows, provenance, shared, pending = prepare_payloads(settings_path)
    root = Path(settings["output_root"])
    progress = root / "reference_stage1000_progress_v410.json"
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
            if completed_this_invocation % 5 == 0 or not result["valid"]:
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
            "status": (
                "complete" if final["successful_valid"] == len(rows) else "partial"
            ),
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
    _, _, _, shared, pending = prepare_payloads(settings_path)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "case", "run"))
    parser.add_argument("--config", default="config/reference_stage1000_v410.yaml")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--analysis-order", type=int)
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "preflight":
        settings, rows, provenance, _, pending = prepare_payloads(path)
        print(
            json.dumps(
                {
                    "passed": True,
                    "workers_requested": int(args.workers),
                    "expected": len(rows),
                    "pending": len(pending),
                    "current": quick_status(settings, rows, provenance),
                    "fresh_process_per_case": True,
                    "scientific_provenance_unchanged": True,
                },
                indent=2,
            )
        )
    elif args.action == "case":
        if args.analysis_order is None:
            parser.error("case requires --analysis-order")
        run_single(path, int(args.analysis_order))
    else:
        run(path, int(args.workers))


if __name__ == "__main__":
    main()
