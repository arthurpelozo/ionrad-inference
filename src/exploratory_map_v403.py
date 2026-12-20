"""Resumable v4.0.3 exploratory MAP analysis for the frozen 1000-galaxy design.

This intentionally does not produce posterior intervals or publishable catalog
inference.  It is a rapid, provenance-locked look at the selected population
while exact-posterior validation remains pending.
"""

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
from scipy.stats import rankdata
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from provenance_v3 import atomic_replace, file_sha256
from screen_observation_model_v40 import (
    initialize_worker,
    required_columns,
    screen_case,
    validate_preregistered_values,
)


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def stable_hash(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest().upper()


def weighted_quantile(values, weights, probabilities=(0.16, 0.5, 0.84)) -> list[float]:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    keep = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(keep):
        return [float("nan")] * len(probabilities)
    order = np.argsort(values[keep])
    chosen = values[keep][order]
    chosen_weights = weights[keep][order]
    cumulative = (np.cumsum(chosen_weights) - 0.5 * chosen_weights) / np.sum(
        chosen_weights
    )
    return np.interp(probabilities, cumulative, chosen).astype(float).tolist()


def weighted_correlation(x, y, weights) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    if np.sum(keep) < 3:
        return float("nan")
    x, y, weights = x[keep], y[keep], weights[keep]
    weights = weights / weights.sum()
    dx = x - np.sum(weights * x)
    dy = y - np.sum(weights * y)
    denominator = np.sqrt(np.sum(weights * dx**2) * np.sum(weights * dy**2))
    return float(np.sum(weights * dx * dy) / denominator) if denominator > 0 else float("nan")


def weighted_spearman(x, y, weights) -> float:
    return weighted_correlation(rankdata(x), rankdata(y), weights)


def load_and_validate(settings_path: Path) -> tuple[dict, dict, pd.DataFrame, dict]:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    base_path = Path(settings["base_config"])
    amendment_path = Path(settings["likelihood_amendment"])
    scope_path = Path(settings["scientific_scope"])
    rows_path = Path(settings["stage_rows"])
    metadata_path = Path(settings["stage_metadata"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    rows = pd.read_csv(rows_path).sort_values("analysis_order").reset_index(drop=True)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    design = settings["design"]

    checks = {
        "scope_frozen": scope.get("scientific_scope_frozen") is True,
        "scope_authorizes_exploratory_MAP": scope.get("authorization", {}).get(
            "exploratory_MAP_1000"
        )
        is True,
        "rows_hash_matches_metadata": metadata.get("rows_sha256")
        == file_sha256(rows_path),
        "expected_rows": len(rows) == int(design["expected_rows"]),
        "expected_stress_rows": int((rows.panel == "certainty_stress").sum())
        == int(design["expected_stress_rows"]),
        "expected_probability_rows": int((rows.panel == "probability_sample").sum())
        == int(design["expected_probability_rows"]),
        "unique_row_index": not rows.row_index.duplicated().any(),
        "unique_physical_target": not rows.object_group_id.duplicated().any(),
        "analysis_order_is_frozen_sequence": rows.analysis_order.astype(int).tolist()
        == list(range(len(rows))),
        "candidate_is_preregistered": settings["candidate"] in amendment["candidates"],
        "primary_MAP_scope_matches_freeze": settings["reporting"][
            "primary_MAP_parameters"
        ]
        == scope["reporting_scope"]["exploratory_MAP_outputs"],
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"Exploratory MAP design validation failed: {failed}")

    observation_path = Path(amendment["observation_table"]["output"])
    observation_metadata_path = Path(amendment["observation_table"]["metadata"])
    observation_metadata = json.loads(
        observation_metadata_path.read_text(encoding="utf-8")
    )
    if observation_metadata.get("output_sha256") != file_sha256(observation_path):
        raise RuntimeError("The v4 observation table differs from its metadata.")
    audit_path = Path(amendment["observation_audit"])
    if observation_metadata.get("observation_audit_sha256") != file_sha256(audit_path):
        raise RuntimeError("The v4 observation metadata references a stale audit.")
    validate_preregistered_values(
        amendment, json.loads(audit_path.read_text(encoding="utf-8"))
    )

    provenance = {
        "settings_sha256": file_sha256(settings_path),
        "base_config_sha256": file_sha256(base_path),
        "likelihood_amendment_sha256": file_sha256(amendment_path),
        "scientific_scope_sha256": file_sha256(scope_path),
        "stage_rows_sha256": file_sha256(rows_path),
        "stage_metadata_sha256": file_sha256(metadata_path),
        "observation_table_sha256": file_sha256(observation_path),
        "observation_metadata_sha256": file_sha256(observation_metadata_path),
        "screen_implementation_sha256": file_sha256(
            Path(__file__).with_name("screen_observation_model_v40.py")
        ),
        "runner_sha256": file_sha256(Path(__file__)),
        "candidate": settings["candidate"],
        "seed": int(settings["seed"]),
    }
    provenance["run_fingerprint"] = stable_hash(provenance)
    return settings, base, rows, provenance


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


def record_to_flat(record: dict, threshold: float) -> dict:
    design = record["design"]
    flat = {
        **design,
        "status": record["status"],
        "elapsed_seconds": record.get("elapsed_seconds"),
        "map_log_probability": record.get("map_log_probability"),
        "nominal_reduced_quadratic_at_map": record.get(
            "nominal_reduced_quadratic_at_map"
        ),
        "reference_tail_probability_at_map": record.get(
            "reference_tail_probability_at_map_not_a_posterior_pvalue"
        ),
        "any_parameter_near_boundary": None,
        "any_primary_parameter_near_boundary": None,
        "failure_reason": record.get("failure_reason"),
    }
    if record.get("status") == "success":
        maps = dict(zip(record["parameter_names"], record["map"]))
        for name, value in maps.items():
            flat[f"map_{name}"] = value
        distances = record["fractional_boundary_distance_by_parameter"]
        for name, value in distances.items():
            flat[f"boundary_distance_{name}"] = value
        flat["any_parameter_near_boundary"] = any(
            value < threshold for value in distances.values()
        )
        flat["any_primary_parameter_near_boundary"] = any(
            distances[name] < threshold for name in ("oh12", "logU", "logNO", "ebv")
        )
    return flat


def quality_summary(records: list[dict], reporting: dict) -> dict:
    success = [record for record in records if record.get("status") == "success"]
    threshold = float(reporting["boundary_fraction_threshold"])
    tail_threshold = float(reporting["poor_fit_reference_tail_threshold"])
    if not success:
        return {"successful": 0}
    names = success[0]["parameter_names"]
    return {
        "successful": len(success),
        "failed": len(records) - len(success),
        "median_elapsed_seconds": float(
            np.median([record["elapsed_seconds"] for record in success])
        ),
        "median_nominal_reduced_quadratic_at_map": float(
            np.median(
                [record["nominal_reduced_quadratic_at_map"] for record in success]
            )
        ),
        "fraction_reference_tail_below_threshold_at_map": float(
            np.mean(
                [
                    record[
                        "reference_tail_probability_at_map_not_a_posterior_pvalue"
                    ]
                    < tail_threshold
                    for record in success
                ]
            )
        ),
        "boundary_fraction_threshold": threshold,
        "fraction_near_boundary_by_parameter": {
            name: float(
                np.mean(
                    [
                        record["fractional_boundary_distance_by_parameter"][name]
                        < threshold
                        for record in success
                    ]
                )
            )
            for name in names
        },
    }


def summarize(settings_path: Path, require_complete: bool = False) -> dict:
    settings, _, rows, provenance = load_and_validate(settings_path)
    root = Path(settings["output_root"])
    records = load_current_records(root, rows, provenance["run_fingerprint"])
    if require_complete and len(records) != len(rows):
        raise RuntimeError(f"Only {len(records)}/{len(rows)} current cases are complete.")
    reporting = settings["reporting"]
    threshold = float(reporting["boundary_fraction_threshold"])
    flat = pd.DataFrame([record_to_flat(record, threshold) for record in records])
    if not flat.empty:
        flat = flat.sort_values("analysis_order")
        flat.to_csv(root / "exploratory_map_v403.csv.gz", index=False, compression="gzip")

    success = [record for record in records if record.get("status") == "success"]
    population = [record for record in success if record["design"]["population_weight"] > 0]
    weights = np.asarray(
        [record["design"]["population_weight"] for record in population], dtype=float
    )
    primary = reporting["primary_MAP_parameters"]
    parameter_maps = {
        name: np.asarray(
            [
                record["map"][record["parameter_names"].index(name)]
                for record in population
            ],
            dtype=float,
        )
        for name in primary
    }
    distributions = {}
    if population:
        for name in primary:
            q16, q50, q84 = weighted_quantile(parameter_maps[name], weights)
            distributions[name] = {
                "design_weighted_mean": float(np.average(parameter_maps[name], weights=weights)),
                "design_weighted_q16": q16,
                "design_weighted_median": q50,
                "design_weighted_q84": q84,
            }
    result = {
        "schema_version": 1,
        "status": "complete" if len(records) == len(rows) else "partial",
        "completed": len(records),
        "expected": len(rows),
        "exploratory_MAP_only": True,
        "publication_catalog_authorized": False,
        "parameter_uncertainties_reported": False,
        "selection_forward_corrected": False,
        "scientific_scope": {
            "primary": primary,
            "model_dependent_diagnostic": reporting[
                "model_dependent_diagnostic_parameters"
            ],
            "never_report_from_MAP": reporting["never_report_from_MAP"],
        },
        "quality": quality_summary(records, reporting),
        "quality_by_panel": {
            panel: quality_summary(
                [record for record in records if record["design"]["panel"] == panel],
                reporting,
            )
            for panel in ("certainty_stress", "probability_sample")
        },
        "selected_population_design_weighted_MAP_distributions": distributions,
        "selected_population_design_weighted_MAP_associations": (
            {
                "oh12_logU_weighted_spearman": weighted_spearman(
                    parameter_maps["oh12"], parameter_maps["logU"], weights
                ),
                "warning": "Descriptive association among MAP points in the selected sample; not selection-forward corrected and not a posterior population estimate.",
            }
            if population
            else {}
        ),
        "provenance": provenance,
    }
    atomic_json(result, root / "exploratory_map_summary_v403.json")
    return result


def status_from_loaded(
    settings: dict, rows: pd.DataFrame, provenance: dict, records: list[dict] | None = None
) -> dict:
    if records is None:
        records = load_current_records(
            Path(settings["output_root"]), rows, provenance["run_fingerprint"]
        )
    elapsed = [float(record.get("elapsed_seconds", 0)) for record in records]
    successful = sum(record.get("status") == "success" for record in records)
    remaining = len(rows) - len(records)
    median = float(np.median(elapsed)) if elapsed else None
    workers = int(settings["workers"])
    estimated_remaining_hours = (
        remaining * median / max(workers, 1) / 3600 if median is not None else None
    )
    return {
        "expected": len(rows),
        "completed": len(records),
        "successful": successful,
        "failed": len(records) - successful,
        "remaining": remaining,
        "median_case_seconds": median,
        "idealized_remaining_hours_at_configured_workers": estimated_remaining_hours,
        "run_fingerprint": provenance["run_fingerprint"],
        "output_root": settings["output_root"],
    }


def status(settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    root = Path(settings["output_root"])
    manifest_path = root / "run_manifest_v403.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("provenance", {}).get("settings_sha256") != file_sha256(
            settings_path
        ):
            raise RuntimeError("Run manifest belongs to a different settings file.")
        rows = pd.read_csv(Path(settings["stage_rows"])).sort_values("analysis_order")
        if manifest["provenance"].get("stage_rows_sha256") != file_sha256(
            Path(settings["stage_rows"])
        ):
            raise RuntimeError("Frozen stage rows changed after the run manifest.")
        provenance = manifest["provenance"]
    else:
        settings, _, rows, provenance = load_and_validate(settings_path)
    return status_from_loaded(settings, rows, provenance)


def run(settings_path: Path, workers: int, max_cases: int, retry_failed: bool) -> None:
    settings, base, rows, provenance = load_and_validate(settings_path)
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(
        {
            "schema_version": 1,
            "scientific_role": settings["scientific_role"],
            "provenance": provenance,
        },
        root / "run_manifest_v403.json",
    )
    current_records = load_current_records(root, rows, provenance["run_fingerprint"])
    current = {
        int(record["design"]["analysis_order"]): record
        for record in current_records
    }
    selected = rows.head(min(max_cases, len(rows)))
    pending_rows = []
    for item in selected.to_dict(orient="records"):
        existing = current.get(int(item["analysis_order"]))
        if existing is None or (retry_failed and existing.get("status") != "success"):
            pending_rows.append(item)
    if not pending_rows:
        print(json.dumps(status(settings_path), indent=2))
        return

    amendment_path = Path(settings["likelihood_amendment"])
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    observation_path = Path(amendment["observation_table"]["output"])
    frame = pd.read_csv(
        observation_path,
        usecols=required_columns(list(base["emulator"]["targets"])),
    )
    tasks = []
    for item in pending_rows:
        row_index = int(item["row_index"])
        payload = frame.iloc[row_index].to_dict()
        if int(payload["source_row"]) != int(item["source_row"]):
            raise RuntimeError(f"Frozen/source observation mismatch at row {row_index}.")
        stress_reason = item.get("stress_reason")
        if pd.isna(stress_reason):
            stress_reason = "probability_sample"
        design = {
            "analysis_order": int(item["analysis_order"]),
            "row_index": row_index,
            "source_row": int(item["source_row"]),
            "plate": int(item["plate"]),
            "mjd": int(item["mjd"]),
            "fiber": int(item["fiber"]),
            "object_group_id": int(item["object_group_id"]),
            "repeat_count": int(item["repeat_count"]),
            "panel": item["panel"],
            "stress_reason": str(stress_reason),
            "inclusion_probability": float(item["inclusion_probability"]),
            "population_weight": float(item["population_weight"]),
        }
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
        {
            **status_from_loaded(settings, rows, provenance, list(current.values())),
            "runner_status": "running",
            "workers": workers,
        },
        root / "progress_v403.json",
    )
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize_worker,
        initargs=(settings["base_config"], settings["likelihood_amendment"]),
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
                case_path(
                    root,
                    int(task["design"]["analysis_order"]),
                    int(task["row_index"]),
                ),
            )
            current[int(task["design"]["analysis_order"])] = record
            current_status = status_from_loaded(
                settings, rows, provenance, list(current.values())
            )
            atomic_json(
                {
                    **current_status,
                    "runner_status": "running",
                    "workers": workers,
                    "runner_elapsed_seconds": time.perf_counter() - started,
                    "last_analysis_order": task["design"]["analysis_order"],
                },
                root / "progress_v403.json",
            )
            print(
                f"order={task['design']['analysis_order']} row={task['row_index']} "
                f"status={record['status']}",
                flush=True,
            )
    final_status = status_from_loaded(settings, rows, provenance, list(current.values()))
    final_status.update(
        runner_status="idle",
        workers=workers,
        runner_elapsed_seconds=time.perf_counter() - started,
    )
    atomic_json(final_status, root / "progress_v403.json")
    if final_status["remaining"] == 0:
        summarize(settings_path, require_complete=True)
    print(json.dumps(final_status, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "status", "summarize"))
    parser.add_argument("--config", default="config/exploratory_map_v403.yaml")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    path = Path(args.config)
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if args.action == "run":
        run(
            path,
            args.workers or int(settings["workers"]),
            args.max_cases or int(settings["execution"]["full_cases"]),
            args.retry_failed,
        )
    elif args.action == "status":
        while True:
            value = status(path)
            print(json.dumps(value, indent=2), flush=True)
            if not args.watch or value["remaining"] == 0:
                break
            time.sleep(max(args.interval, 5))
    else:
        print(json.dumps(summarize(path), indent=2))


if __name__ == "__main__":
    main()
