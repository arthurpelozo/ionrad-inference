"""Prospective MAP screen for v4.0.5 line-ablation candidates.

This is a ranking screen, not a validation gate.  Lines omitted from the
likelihood remain posterior-predictive diagnostics, and acceptance cannot be
based on the fitted quadratic alone.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import chi2
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import load_artifacts, map_estimate
from inference_v40 import (
    FluxPosteriorV40,
    build_flux_observation_v40,
    load_v40_amendment,
)
from inference_v405 import candidate_config_v405
from production_grid_v2 import sha256_file
from provenance_v3 import atomic_replace, file_sha256
from screen_observation_model_v40 import (
    required_columns,
    select_probability_cases,
    validate_preregistered_values,
)


_CONTEXT = None


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def initialize_worker(base_config: str, amendment_path: str) -> None:
    global _CONTEXT
    base_path = Path(base_config)
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    amendment = load_v40_amendment(Path(amendment_path))
    artifacts = load_artifacts(base, base_path)
    _CONTEXT = (base, amendment, artifacts)


def screen_case(task: dict) -> dict:
    if _CONTEXT is None:
        raise RuntimeError("Worker context was not initialized.")
    base, amendment, artifacts = _CONTEXT
    candidate = task["candidate"]
    config = candidate_config_v405(base, amendment, candidate)
    row = pd.Series(task["row"])
    started = time.perf_counter()
    observation = build_flux_observation_v40(
        row,
        artifacts,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    posterior = FluxPosteriorV40(observation, artifacts, config)
    theta, log_probability = map_estimate(
        posterior,
        int(base["emulator"]["seed"]) + int(task["row_index"]),
    )
    model = posterior.model_fluxes(theta)
    covariance = posterior._nominal_covariance(theta, model)
    residual = observation.fluxes - model
    quadratic = float(residual @ np.linalg.solve(covariance, residual))
    _, _, dof = posterior.likelihood_terms(theta)
    names, standardized = posterior.posterior_predictive_residuals(theta)
    spans = posterior.bounds[:, 1] - posterior.bounds[:, 0]
    boundary_distance = np.minimum(
        (theta - posterior.bounds[:, 0]) / spans,
        (posterior.bounds[:, 1] - theta) / spans,
    )
    return {
        "candidate": candidate,
        "panel": task["panel"],
        "stress_reason": task["stress_reason"],
        "row_index": int(task["row_index"]),
        "source_row": int(task["row"]["source_row"]),
        "status": "success",
        "parameter_names": artifacts.features + ["ebv", "log_flux_scale"],
        "map": theta.tolist(),
        "map_log_probability": float(log_probability),
        "likelihood_fluxes": ["Hb", *observation.targets],
        "diagnostic_only_fluxes": observation.diagnostic_targets,
        "likelihood_flux_count": int(dof),
        "nominal_reduced_quadratic_at_map": quadratic / dof,
        "reference_tail_probability_at_map_not_a_posterior_pvalue": float(
            chi2.sf(quadratic, dof)
        ),
        "residual_names": names,
        "standardized_residuals_at_map": standardized.tolist(),
        "fractional_distance_to_parameter_boundary": boundary_distance.tolist(),
        "minimum_fractional_distance_to_parameter_boundary": float(
            np.min(boundary_distance)
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }


def percentile(values: list[float], level: float) -> float | None:
    return float(np.percentile(values, level)) if values else None


def residual_summary(records: list[dict]) -> dict:
    names = sorted({name for record in records for name in record["residual_names"]})
    output = {}
    for name in names:
        values = []
        for record in records:
            if name in record["residual_names"]:
                index = record["residual_names"].index(name)
                value = float(record["standardized_residuals_at_map"][index])
                if np.isfinite(value):
                    values.append(value)
        if values:
            output[name] = {
                "n": len(values),
                "median": float(np.median(values)),
                "median_absolute": float(np.median(np.abs(values))),
                "fraction_absolute_above_3": float(np.mean(np.abs(values) > 3.0)),
            }
    return output


def paired_shifts(
    successful: list[dict], baseline_candidate: str, primary_parameters: list[str]
) -> dict:
    baseline = {
        (record["panel"], record["row_index"]): record
        for record in successful
        if record["candidate"] == baseline_candidate
    }
    output = {}
    for candidate in sorted({record["candidate"] for record in successful}):
        if candidate == baseline_candidate:
            continue
        rows = []
        for record in successful:
            if record["candidate"] != candidate:
                continue
            reference = baseline.get((record["panel"], record["row_index"]))
            if reference is None:
                continue
            current_map = dict(zip(record["parameter_names"], record["map"]))
            baseline_map = dict(zip(reference["parameter_names"], reference["map"]))
            rows.append(
                {
                    name: float(current_map[name] - baseline_map[name])
                    for name in primary_parameters
                }
            )
        output[candidate] = {
            "paired_cases": len(rows),
            "parameters": {
                name: {
                    "median_signed_shift": percentile(
                        [row[name] for row in rows], 50
                    ),
                    "median_absolute_shift": percentile(
                        [abs(row[name]) for row in rows], 50
                    ),
                    "p90_absolute_shift": percentile(
                        [abs(row[name]) for row in rows], 90
                    ),
                    "maximum_absolute_shift": (
                        max(abs(row[name]) for row in rows) if rows else None
                    ),
                }
                for name in primary_parameters
            },
        }
    return output


def summarize(records: list[dict], amendment: dict) -> dict:
    successful = [record for record in records if record.get("status") == "success"]
    by_candidate = {}
    for candidate in amendment["candidates"]:
        chosen = [record for record in successful if record["candidate"] == candidate]
        panels = {}
        for panel in ("stress", "probability", "all"):
            subset = chosen if panel == "all" else [r for r in chosen if r["panel"] == panel]
            if not subset:
                continue
            tails = np.asarray(
                [
                    r["reference_tail_probability_at_map_not_a_posterior_pvalue"]
                    for r in subset
                ],
                dtype=float,
            )
            panels[panel] = {
                "cases": len(subset),
                "median_likelihood_flux_count": float(
                    np.median([r["likelihood_flux_count"] for r in subset])
                ),
                "median_nominal_reduced_quadratic_at_map": float(
                    np.median([r["nominal_reduced_quadratic_at_map"] for r in subset])
                ),
                "fraction_reference_tail_below_0p01_at_map": float(
                    np.mean(tails < 0.01)
                ),
                "fraction_within_1pct_of_any_parameter_boundary": float(
                    np.mean(
                        [
                            r["minimum_fractional_distance_to_parameter_boundary"]
                            < 0.01
                            for r in subset
                        ]
                    )
                ),
                "standardized_residuals_at_map": residual_summary(subset),
            }
        by_candidate[candidate] = {
            "successful": len(chosen),
            "failed": sum(
                r["candidate"] == candidate and r.get("status") != "success"
                for r in records
            ),
            "panels": panels,
        }
    design = amendment["screen_design"]
    return {
        "by_candidate": by_candidate,
        "paired_map_shifts_from_baseline": paired_shifts(
            successful,
            design["baseline_candidate"],
            list(design["primary_parameters"]),
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amendment", default="config/likelihood_v405.yaml")
    parser.add_argument("--stress-per-category", type=int)
    parser.add_argument("--probability-cases", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--candidates", nargs="+")
    parser.add_argument(
        "--output-root",
        default="runs/ionrad_v3_20260910/observation_model_v405/map_screen",
    )
    args = parser.parse_args()

    amendment_path = Path(args.amendment)
    amendment = load_v40_amendment(amendment_path)
    design = amendment["screen_design"]
    stress_per_category = (
        int(args.stress_per_category)
        if args.stress_per_category is not None
        else int(design["stage100_stress_cases_per_category"])
    )
    probability_cases = (
        int(args.probability_cases)
        if args.probability_cases is not None
        else int(design["stage1000_probability_cases"])
    )
    workers = int(args.workers) if args.workers is not None else int(design["workers"])
    seed = int(args.seed) if args.seed is not None else int(design["seed"])
    candidates = args.candidates or list(amendment["candidates"])
    unknown = sorted(set(candidates) - set(amendment["candidates"]))
    if unknown:
        raise ValueError(f"Unknown candidates: {unknown}")

    base_path = Path(amendment["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    observation_path = Path(amendment["observation_table"]["output"])
    metadata_path = Path(amendment["observation_table"]["metadata"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("output_sha256") != file_sha256(observation_path):
        raise RuntimeError("The v4 observation table differs from its metadata.")
    audit_path = Path(amendment["observation_audit"])
    if metadata.get("observation_audit_sha256") != file_sha256(audit_path):
        raise RuntimeError("The observation table metadata references a stale audit.")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    validate_preregistered_values(amendment, audit)

    survey_root = Path("runs/ionrad_v3_20260910/gate_f/survey_v39")
    stage100_path = survey_root / "stage_100/rows.csv"
    stage1000_path = survey_root / "stage_1000/rows.csv"
    stress_rows = pd.read_csv(stage100_path)
    stress = (
        stress_rows.sort_values("analysis_order")
        .groupby("stress_reason", sort=True, as_index=False)
        .head(stress_per_category)
    )
    stage1000 = pd.read_csv(stage1000_path)
    probability = select_probability_cases(stage1000, probability_cases, seed)
    selected = pd.concat((stress, probability), ignore_index=True)
    selected["screen_panel"] = np.where(
        selected.panel == "certainty_stress", "stress", "probability"
    )
    if selected.row_index.duplicated().any():
        raise RuntimeError("The MAP screen contains duplicate row indices across panels.")

    frame = pd.read_csv(
        observation_path,
        usecols=required_columns(list(base["emulator"]["targets"])),
    )
    tasks = []
    for item in selected.to_dict(orient="records"):
        row_index = int(item["row_index"])
        payload = frame.iloc[row_index].to_dict()
        stress_reason = item.get("stress_reason")
        if pd.isna(stress_reason):
            stress_reason = "probability_sample"
        for candidate in candidates:
            tasks.append(
                {
                    "candidate": candidate,
                    "panel": item["screen_panel"],
                    "stress_reason": stress_reason,
                    "row_index": row_index,
                    "row": payload,
                }
            )

    output_root = Path(args.output_root)
    progress_path = output_root / "map_screen_progress_v405.json"
    partial_path = output_root / "map_screen_partial_v405.json"
    records = []
    started = time.perf_counter()
    atomic_json(
        {
            "status": "running",
            "completed": 0,
            "total": len(tasks),
            "failed": 0,
            "elapsed_seconds": 0.0,
        },
        progress_path,
    )
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize_worker,
        initargs=(str(base_path), str(amendment_path)),
    ) as executor:
        futures = {executor.submit(screen_case, task): task for task in tasks}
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
                    "status": "failed",
                    "failure_reason": f"{type(error).__name__}: {error}",
                }
            records.append(record)
            ordered = sorted(records, key=lambda r: (r["candidate"], r["row_index"]))
            atomic_json(
                {
                    "status": "running",
                    "completed": len(records),
                    "total": len(tasks),
                    "summary": summarize(records, amendment),
                    "records": ordered,
                },
                partial_path,
            )
            atomic_json(
                {
                    "status": "running",
                    "completed": len(records),
                    "total": len(tasks),
                    "failed": sum(r.get("status") != "success" for r in records),
                    "elapsed_seconds": time.perf_counter() - started,
                    "last_candidate": record["candidate"],
                    "last_row_index": record["row_index"],
                },
                progress_path,
            )
            print(
                f"candidate={record['candidate']} row={record['row_index']} "
                f"status={record['status']}",
                flush=True,
            )

    output = {
        "schema_version": 1,
        "scientific_role": "prospective ranking screen, not a validation gate",
        "stress_cases": len(stress),
        "probability_cases": len(probability),
        "candidates": candidates,
        "candidate_case_records": len(records),
        "summary": summarize(records, amendment),
        "records": sorted(records, key=lambda r: (r["candidate"], r["row_index"])),
        "provenance": {
            "amendment_sha256": file_sha256(amendment_path),
            "base_config_sha256": file_sha256(base_path),
            "observation_table_sha256": file_sha256(observation_path),
            "observation_metadata_sha256": file_sha256(metadata_path),
            "stage_100_rows_sha256": sha256_file(stage100_path),
            "stage_1000_rows_sha256": sha256_file(stage1000_path),
            "inference_v405_sha256": file_sha256(Path("src/inference_v405.py")),
            "screen_v405_sha256": file_sha256(Path(__file__)),
            "seed": seed,
        },
    }
    output_path = output_root / "map_screen_v405.json"
    atomic_json(output, output_path)
    atomic_json(
        {
            "status": "complete",
            "completed": len(records),
            "total": len(tasks),
            "failed": sum(r.get("status") != "success" for r in records),
            "elapsed_seconds": time.perf_counter() - started,
            "result": str(output_path),
        },
        progress_path,
    )
    print(output_path)


if __name__ == "__main__":
    # Windows multiprocessing requires the guarded entry point.
    main()
