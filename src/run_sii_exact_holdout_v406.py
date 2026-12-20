"""Preflight and run the frozen independent v4.0.6 probability holdout."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import pandas as pd
import yaml

from provenance_v3 import file_sha256
from run_sii_exact_pilot_v406 import run_case
from screen_observation_model_v405 import atomic_json


def preflight(settings_path: Path) -> tuple[dict, list[tuple[str, int]], dict]:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    selection_summary_path = Path(settings["candidate_selection"])
    selection_summary = json.loads(selection_summary_path.read_text(encoding="utf-8"))
    if selection_summary.get("candidate_selection_passed") is not True:
        raise RuntimeError("The diagnostic-pilot candidate selection did not pass.")
    selected_candidate = selection_summary["candidate_selected_for_independent_holdout"]
    if settings["candidates"] != ["baseline_v405", selected_candidate]:
        raise RuntimeError("The holdout candidates differ from the frozen pilot decision.")

    source_screen_path = Path(settings["source_map_screen"])
    source_screen = json.loads(source_screen_path.read_text(encoding="utf-8"))
    used = {int(record["row_index"]) for record in source_screen["records"]}
    selection = settings["selection"]
    rows_path = Path(selection["source"])
    rows = pd.read_csv(rows_path).set_index("row_index", drop=False)
    declared = settings["cases"]
    if len(declared) != int(selection["cases"]):
        raise RuntimeError("The declared holdout size differs from the selection record.")
    row_indices = [int(item["row_index"]) for item in declared]
    if len(set(row_indices)) != len(row_indices) or set(row_indices) & used:
        raise RuntimeError("The holdout is duplicated or overlaps the design screen.")
    for item in declared:
        row_index = int(item["row_index"])
        if row_index not in rows.index:
            raise RuntimeError(f"Holdout row {row_index} is absent from the source panel.")
        source = rows.loc[row_index]
        if source["panel"] != selection["panel"]:
            raise RuntimeError(f"Holdout row {row_index} is not in the probability panel.")
        if int(source["source_row"]) != int(item["source_row"]):
            raise RuntimeError(f"Holdout row {row_index} has a source-row mismatch.")
        if int(source["analysis_order"]) != int(item["analysis_order"]):
            raise RuntimeError(f"Holdout row {row_index} has an analysis-order mismatch.")
    tasks = [
        (candidate, row_index)
        for item in declared
        for row_index in [int(item["row_index"])]
        for candidate in settings["candidates"]
    ]
    provenance = {
        "settings_sha256": file_sha256(settings_path),
        "candidate_selection_sha256": file_sha256(selection_summary_path),
        "source_map_screen_sha256": file_sha256(source_screen_path),
        "stage1000_rows_sha256": file_sha256(rows_path),
        "runner_sha256": file_sha256(Path("src/run_sii_exact_pilot_v406.py")),
        "holdout_wrapper_sha256": file_sha256(Path(__file__)),
    }
    return settings, tasks, provenance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/sii_exact_holdout_v406.yaml")
    args = parser.parse_args()
    settings_path = Path(args.config)
    settings, tasks, provenance = preflight(settings_path)
    root = Path(settings["output_root"])
    progress_path = root / "exact_holdout_progress_v406.json"
    results = []
    started = time.perf_counter()
    atomic_json(
        {"status": "running", "completed": 0, "total": len(tasks), "failed": 0},
        progress_path,
    )
    with ProcessPoolExecutor(max_workers=int(settings["maximum_parallel_jobs"])) as executor:
        futures = {
            executor.submit(run_case, settings_path, candidate, row_index): (candidate, row_index)
            for candidate, row_index in tasks
        }
        for future in as_completed(futures):
            candidate, row_index = futures[future]
            try:
                result = future.result()
                result["status"] = "success"
            except Exception as error:
                result = {
                    "candidate": candidate,
                    "row_index": row_index,
                    "status": "failed",
                    "failure_reason": f"{type(error).__name__}: {error}",
                }
            results.append(result)
            atomic_json(
                {
                    "status": "running",
                    "completed": len(results),
                    "total": len(tasks),
                    "failed": sum(record["status"] != "success" for record in results),
                    "elapsed_seconds": time.perf_counter() - started,
                    "last_candidate": candidate,
                    "last_row_index": row_index,
                },
                progress_path,
            )
            print(f"candidate={candidate} row={row_index} status={result['status']}", flush=True)
    manifest_path = root / "exact_holdout_manifest_v406.json"
    atomic_json(
        {
            "schema_version": 1,
            "scientific_role": "independent exact probability-sample confirmation",
            "results": sorted(results, key=lambda r: (r["row_index"], r["candidate"])),
            "provenance": provenance,
        },
        manifest_path,
    )
    atomic_json(
        {
            "status": "complete",
            "completed": len(results),
            "total": len(tasks),
            "failed": sum(record["status"] != "success" for record in results),
            "elapsed_seconds": time.perf_counter() - started,
            "result": str(manifest_path),
        },
        progress_path,
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
