"""Resumable exploratory MAP analysis for the frozen 1000-galaxy v4.0.6 design."""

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

from exploratory_map_v403 import (
    atomic_json,
    quality_summary,
    record_to_flat,
    stable_hash,
    weighted_quantile,
    weighted_spearman,
)
from provenance_v3 import file_sha256
from screen_observation_model_v40 import required_columns
from screen_sii_amplitude_v406 import initialize_worker, screen_case


def load_and_validate(settings_path: Path):
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    synthetic_path = Path(settings["synthetic_pilot_summary"])
    synthetic = json.loads(synthetic_path.read_text(encoding="utf-8"))
    if synthetic.get("synthetic_pilot_gate_passed") is not True:
        raise RuntimeError("The preregistered v4.0.6 synthetic pilot did not pass.")
    amendment_path = Path(settings["likelihood_amendment_v406"])
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    if settings["candidate"] not in amendment["candidates"]:
        raise RuntimeError("The requested v4.0.6 candidate is not declared.")
    if (
        amendment["candidates"][settings["candidate"]][
            "sii_amplitude_nuisance_sigma_dex"
        ]
        is None
    ):
        raise RuntimeError("The exploratory candidate has no SII discrepancy term.")
    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    base_amendment_path = Path(amendment["base_amendment"])
    base_amendment = yaml.safe_load(base_amendment_path.read_text(encoding="utf-8"))
    rows_path = Path(settings["stage_rows"])
    metadata_path = Path(settings["stage_metadata"])
    rows = pd.read_csv(rows_path).sort_values("analysis_order").reset_index(drop=True)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    design = settings["design"]
    checks = {
        "rows_hash_matches_metadata": metadata.get("rows_sha256") == file_sha256(rows_path),
        "expected_rows": len(rows) == int(design["expected_rows"]),
        "expected_stress_rows": int((rows.panel == "certainty_stress").sum())
        == int(design["expected_stress_rows"]),
        "expected_probability_rows": int((rows.panel == "probability_sample").sum())
        == int(design["expected_probability_rows"]),
        "unique_row_index": not rows.row_index.duplicated().any(),
        "unique_physical_target": not rows.object_group_id.duplicated().any(),
        "analysis_order_is_frozen_sequence": rows.analysis_order.astype(int).tolist()
        == list(range(len(rows))),
    }
    if not all(checks.values()):
        raise RuntimeError(
            f"Exploratory v4.0.6 design failed: "
            f"{[name for name, passed in checks.items() if not passed]}"
        )
    observation_path = Path(base_amendment["observation_table"]["output"])
    provenance = {
        "settings_sha256": file_sha256(settings_path),
        "base_config_sha256": file_sha256(base_path),
        "likelihood_v406_sha256": file_sha256(amendment_path),
        "base_amendment_sha256": file_sha256(base_amendment_path),
        "synthetic_pilot_summary_sha256": file_sha256(synthetic_path),
        "stage_rows_sha256": file_sha256(rows_path),
        "stage_metadata_sha256": file_sha256(metadata_path),
        "observation_table_sha256": file_sha256(observation_path),
        "runner_sha256": file_sha256(Path(__file__)),
        "candidate": settings["candidate"],
        "seed": int(settings["seed"]),
    }
    provenance["run_fingerprint"] = stable_hash(provenance)
    return settings, base, amendment, base_amendment, rows, provenance


def case_path(root: Path, analysis_order: int, row_index: int) -> Path:
    return root / "cases" / f"case_{analysis_order:04d}_row_{row_index}.json"


def load_current_records(root: Path, rows: pd.DataFrame, fingerprint: str) -> list[dict]:
    records = []
    for item in rows.to_dict(orient="records"):
        path = case_path(root, int(item["analysis_order"]), int(item["row_index"]))
        if not path.exists():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if record.get("run_fingerprint") == fingerprint:
            records.append(record)
    return records


def worker_case(task: dict) -> dict:
    result = screen_case(task)
    names = result["parameter_names"]
    distances = result["fractional_distance_to_parameter_boundary"]
    result["fractional_boundary_distance_by_parameter"] = dict(zip(names, distances))
    result["design"] = task["design"]
    result["run_fingerprint"] = task["run_fingerprint"]
    return result


def residual_summary(records: list[dict]) -> dict:
    values: dict[str, list[float]] = {}
    for record in records:
        for name, value in zip(record["residual_names"], record["standardized_residuals_at_map"]):
            values.setdefault(name, []).append(float(value))
    return {
        name: {
            "median": float(np.median(current)),
            "q16": float(np.quantile(current, 0.16)),
            "q84": float(np.quantile(current, 0.84)),
        }
        for name, current in values.items()
    }


def summarize(settings_path: Path, require_complete: bool = False) -> dict:
    settings, _, _, _, rows, provenance = load_and_validate(settings_path)
    root = Path(settings["output_root"])
    records = load_current_records(root, rows, provenance["run_fingerprint"])
    if require_complete and len(records) != len(rows):
        raise RuntimeError(f"Only {len(records)}/{len(rows)} current cases are complete.")
    reporting = settings["reporting"]
    threshold = float(reporting["boundary_fraction_threshold"])
    flat = pd.DataFrame([record_to_flat(record, threshold) for record in records])
    if not flat.empty:
        flat.sort_values("analysis_order").to_csv(
            root / "exploratory_map_v406.csv.gz", index=False, compression="gzip"
        )
    success = [record for record in records if record.get("status") == "success"]
    population = [record for record in success if record["design"]["population_weight"] > 0]
    weights = np.asarray(
        [record["design"]["population_weight"] for record in population], dtype=float
    )
    primary = reporting["primary_MAP_parameters"]
    maps = {
        name: np.asarray(
            [record["map"][record["parameter_names"].index(name)] for record in population]
        )
        for name in primary
    }
    distributions = {}
    for name in primary:
        q16, q50, q84 = weighted_quantile(maps[name], weights)
        distributions[name] = {
            "design_weighted_mean": float(np.average(maps[name], weights=weights)),
            "design_weighted_q16": q16,
            "design_weighted_median": q50,
            "design_weighted_q84": q84,
        }
    nuisance = np.asarray(
        [
            record["map"][record["parameter_names"].index("delta_logSII")]
            for record in population
        ],
        dtype=float,
    )
    result = {
        "schema_version": 1,
        "status": "complete" if len(records) == len(rows) else "partial",
        "completed": len(records),
        "expected": len(rows),
        "exploratory_MAP_only": True,
        "publication_catalog_authorized": False,
        "parameter_uncertainties_reported": False,
        "selection_forward_corrected": False,
        "quality": quality_summary(success, reporting),
        "quality_by_panel": {
            panel: quality_summary(
                [r for r in success if r["design"]["panel"] == panel], reporting
            )
            for panel in ("certainty_stress", "probability_sample")
        },
        "selected_population_design_weighted_MAP_distributions": distributions,
        "selected_population_design_weighted_MAP_associations": {
            "oh12_logU_weighted_spearman": weighted_spearman(
                maps["oh12"], maps["logU"], weights
            ),
            "warning": (
                "Descriptive association among MAP points; not selection-forward "
                "corrected and not a posterior population estimate."
            ),
        },
        "aggregate_discrepancy_diagnostic": {
            "name": "delta_logSII",
            "not_a_physical_measurement": True,
            "design_weighted_q16_q50_q84": weighted_quantile(nuisance, weights),
        },
        "probability_panel_standardized_residuals_at_map": residual_summary(
            [r for r in population if r["design"]["panel"] == "probability_sample"]
        ),
        "provenance": provenance,
    }
    atomic_json(result, root / "exploratory_map_summary_v406.json")
    return result


def status_from_loaded(settings: dict, rows: pd.DataFrame, provenance: dict, records=None):
    if records is None:
        records = load_current_records(
            Path(settings["output_root"]), rows, provenance["run_fingerprint"]
        )
    elapsed = [float(record.get("elapsed_seconds", 0)) for record in records]
    successful = sum(record.get("status") == "success" for record in records)
    remaining = len(rows) - len(records)
    median = float(np.median(elapsed)) if elapsed else None
    workers = int(settings["workers"])
    return {
        "expected": len(rows),
        "completed": len(records),
        "successful": successful,
        "failed": len(records) - successful,
        "remaining": remaining,
        "median_case_seconds": median,
        "idealized_remaining_hours_at_configured_workers": (
            remaining * median / workers / 3600 if median is not None else None
        ),
        "run_fingerprint": provenance["run_fingerprint"],
        "output_root": settings["output_root"],
    }


def status(settings_path: Path) -> dict:
    settings, _, _, _, rows, provenance = load_and_validate(settings_path)
    return status_from_loaded(settings, rows, provenance)


def run(
    settings_path: Path, workers: int, retry_failed: bool, max_cases: int | None
) -> None:
    settings, base, _, base_amendment, rows, provenance = load_and_validate(settings_path)
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(
        {"schema_version": 1, "scientific_role": settings["scientific_role"], "provenance": provenance},
        root / "run_manifest_v406.json",
    )
    current_records = load_current_records(root, rows, provenance["run_fingerprint"])
    current = {int(record["design"]["analysis_order"]): record for record in current_records}
    selected_rows = rows.head(min(max_cases, len(rows))) if max_cases else rows
    pending = []
    for item in selected_rows.to_dict(orient="records"):
        existing = current.get(int(item["analysis_order"]))
        if existing is None or (retry_failed and existing.get("status") != "success"):
            pending.append(item)
    if not pending:
        print(json.dumps(status(settings_path), indent=2))
        return
    observation_path = Path(base_amendment["observation_table"]["output"])
    frame = pd.read_csv(
        observation_path, usecols=required_columns(list(base["emulator"]["targets"]))
    )
    tasks = []
    for item in pending:
        row_index = int(item["row_index"])
        payload = frame.iloc[row_index].to_dict()
        if int(payload["source_row"]) != int(item["source_row"]):
            raise RuntimeError(f"Frozen/source observation mismatch at row {row_index}.")
        stress_reason = item.get("stress_reason")
        if pd.isna(stress_reason):
            stress_reason = "probability_sample"
        design = {
            key: item[key]
            for key in [
                "analysis_order", "row_index", "source_row", "plate", "mjd", "fiber",
                "object_group_id", "repeat_count", "panel", "inclusion_probability",
                "population_weight",
            ]
        }
        for key in ["analysis_order", "row_index", "source_row", "plate", "mjd", "fiber", "object_group_id", "repeat_count"]:
            design[key] = int(design[key])
        for key in ["inclusion_probability", "population_weight"]:
            design[key] = float(design[key])
        design["stress_reason"] = str(stress_reason)
        tasks.append(
            {
                "candidate": settings["candidate"],
                "panel": design["panel"],
                "stress_reason": design["stress_reason"],
                "row_index": row_index,
                "row": payload,
                "design": design,
                "run_fingerprint": provenance["run_fingerprint"],
            }
        )
    threads = str(settings["blas_threads_per_process"])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = threads
    started = time.perf_counter()
    atomic_json(
        {**status_from_loaded(settings, rows, provenance, list(current.values())), "runner_status": "running", "workers": workers},
        root / "progress_v406.json",
    )
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize_worker,
        initargs=(str(settings_path.parent / Path(settings["likelihood_amendment_v406"]).name),),
    ) as executor:
        futures = {executor.submit(worker_case, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                record = future.result()
            except Exception as error:
                record = {
                    "candidate": task["candidate"],
                    "panel": task["panel"],
                    "stress_reason": task["stress_reason"],
                    "row_index": task["row_index"],
                    "source_row": task["design"]["source_row"],
                    "status": "failed",
                    "failure_reason": f"{type(error).__name__}: {error}",
                    "design": task["design"],
                    "run_fingerprint": provenance["run_fingerprint"],
                    "elapsed_seconds": 0.0,
                }
            atomic_json(
                record,
                case_path(root, int(task["design"]["analysis_order"]), int(task["row_index"])),
            )
            current[int(task["design"]["analysis_order"])] = record
            atomic_json(
                {
                    **status_from_loaded(settings, rows, provenance, list(current.values())),
                    "runner_status": "running",
                    "workers": workers,
                    "runner_elapsed_seconds": time.perf_counter() - started,
                    "last_analysis_order": task["design"]["analysis_order"],
                },
                root / "progress_v406.json",
            )
            print(
                f"order={task['design']['analysis_order']} row={task['row_index']} status={record['status']}",
                flush=True,
            )
    final = status_from_loaded(settings, rows, provenance, list(current.values()))
    final.update(runner_status="idle", workers=workers, runner_elapsed_seconds=time.perf_counter() - started)
    atomic_json(final, root / "progress_v406.json")
    if final["remaining"] == 0:
        summarize(settings_path, require_complete=True)
    print(json.dumps(final, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "status", "summarize"))
    parser.add_argument("--config", default="config/exploratory_map_v406.yaml")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    path = Path(args.config)
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if args.action == "run":
        run(
            path,
            args.workers or int(settings["workers"]),
            args.retry_failed,
            args.max_cases,
        )
    elif args.action == "status":
        print(json.dumps(status(path), indent=2))
    else:
        print(json.dumps(summarize(path), indent=2))


if __name__ == "__main__":
    main()
