"""Fast MAP screen for preregistered v4 observation-model candidates.

This is a rejection screen, not a validation gate and not a replacement for
posterior sampling.  A candidate that looks better here still has to pass SBC,
Cloudy recovery, out-of-family recovery, and exact-MCMC stage gates.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import chi2, f
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import load_artifacts, map_estimate
from inference_v40 import (
    FluxPosteriorV40,
    build_flux_observation_v40,
    candidate_config,
    load_v40_amendment,
)
from production_grid_v2 import sha256_file
from provenance_v3 import atomic_replace, file_sha256


_CONTEXT = None


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def validate_preregistered_values(amendment: dict, audit: dict) -> None:
    """Fail closed if an adopted empirical value is outside its audit CI."""
    common = amendment["common_amendments"]
    checks = {
        "OII summed-flux scale": (
            float(
                common["combined_likelihood_lines"]["OII3727sum_Hb"][
                    "formal_error_scale"
                ]
            ),
            audit["doublets"]["OII"][
                "summed_flux_effective_scale_cluster_bootstrap_95pct_interval"
            ],
        ),
        "ArIII scale": (
            float(common["formal_error_scale_overrides"]["ArIII7135_Hb"]),
            audit["line_over_Hbeta_repeat_diagnostics"]["ArIII7135_Hb"][
                "fitted_scale_cluster_bootstrap_95pct_interval"
            ],
        ),
        "wavelength tilt": (
            float(common["calibration_log_wavelength_tilt_sigma"]),
            audit["wavelength_correlated_calibration_tilt"][
                "cluster_bootstrap_95pct_interval"
            ],
        ),
    }
    for name, (value, interval) in checks.items():
        if interval is None or not float(interval[0]) <= value <= float(interval[1]):
            raise RuntimeError(
                f"Preregistered {name}={value} is outside audit interval {interval}."
            )
    audit_hbeta = float(
        audit["published_Hbeta_correction_on_repeat_pairs"][
            "coefficient_angstrom"
        ]
    )
    configured_hbeta = float(
        common["hbeta_equivalent_width_correction_angstrom"]
    )
    if configured_hbeta != audit_hbeta:
        raise RuntimeError("The Hbeta correction differs between audit and likelihood.")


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
    config = candidate_config(base, amendment, candidate)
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
        posterior, int(base["emulator"]["seed"]) + int(task["row_index"])
    )
    model = posterior.model_fluxes(theta)
    nominal_covariance = posterior._nominal_covariance(theta, model)
    residual = observation.fluxes - model
    nominal_quadratic = float(
        residual @ np.linalg.solve(nominal_covariance, residual)
    )
    scale_quadratic, _, dof = posterior.likelihood_terms(theta)
    if config["inference"]["likelihood_family"] == "gaussian":
        reference_tail_probability = float(chi2.sf(scale_quadratic, dof))
    else:
        nu = float(config["inference"]["student_t_degrees_of_freedom"])
        reference_tail_probability = float(f.sf(scale_quadratic / dof, dof, nu))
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
        "nominal_reduced_quadratic_at_map": nominal_quadratic / dof,
        "likelihood_scale_reduced_quadratic_at_map": scale_quadratic / dof,
        "reference_tail_probability_at_map_not_a_posterior_pvalue": reference_tail_probability,
        "residual_names": names,
        "standardized_residuals_at_map": standardized.tolist(),
        "fractional_distance_to_parameter_boundary": boundary_distance.tolist(),
        "minimum_fractional_distance_to_parameter_boundary": float(
            np.min(boundary_distance)
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }


def summarize(records: list[dict]) -> dict:
    successful = [record for record in records if record.get("status") == "success"]
    by_candidate = {}
    for candidate in sorted({record["candidate"] for record in records}):
        chosen = [record for record in successful if record["candidate"] == candidate]
        panels = {}
        for panel in sorted({record["panel"] for record in chosen}):
            subset = [record for record in chosen if record["panel"] == panel]
            tails = np.asarray(
                [
                    record["reference_tail_probability_at_map_not_a_posterior_pvalue"]
                    for record in subset
                ]
            )
            names = sorted(
                set.intersection(
                    *(set(record["residual_names"]) for record in subset)
                )
            ) if subset else []
            line_medians = {}
            for name in names:
                values = []
                for record in subset:
                    index = record["residual_names"].index(name)
                    values.append(record["standardized_residuals_at_map"][index])
                line_medians[name] = float(np.median(values))
            panels[panel] = {
                "cases": len(subset),
                "median_nominal_reduced_quadratic_at_map": float(
                    np.median(
                        [record["nominal_reduced_quadratic_at_map"] for record in subset]
                    )
                ),
                "fraction_reference_tail_below_0p01_at_map": float(
                    np.mean(tails < 0.01)
                ),
                "median_standardized_residual_by_line_at_map": line_medians,
            }
        by_candidate[candidate] = {
            "successful": len(chosen),
            "failed": sum(
                record["candidate"] == candidate and record.get("status") != "success"
                for record in records
            ),
            "panels": panels,
        }
    return by_candidate


def required_columns(targets: list[str]) -> list[str]:
    names = {"source_row", "Hb_flux", "Hb_err"}
    for target in targets:
        flux, error, _ = TARGET_OBSERVATIONS[target]
        names.update((flux, error))
    return sorted(names)


def select_probability_cases(
    stage_rows: pd.DataFrame, requested: int, seed: int
) -> pd.DataFrame:
    if requested < 0:
        raise ValueError("The requested probability-panel size cannot be negative.")
    probability = stage_rows[stage_rows.panel == "probability_sample"].copy()
    if requested and len(probability) < requested:
        raise RuntimeError(
            f"Requested {requested} probability cases but found {len(probability)}."
        )
    if not requested:
        return probability.iloc[:0].copy()
    return probability.sample(n=requested, random_state=seed, replace=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amendment", default="config/likelihood_v40.yaml")
    parser.add_argument("--stress-per-category", type=int, default=1)
    parser.add_argument("--probability-cases", type=int, default=12)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260929)
    args = parser.parse_args()
    amendment_path = Path(args.amendment)
    amendment = load_v40_amendment(amendment_path)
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

    root = Path("runs/ionrad_v3_20260910/gate_f/survey_v39")
    stress_rows = pd.read_csv(root / "stage_100/rows.csv")
    stress = (
        stress_rows.sort_values("analysis_order")
        .groupby("stress_reason", sort=True, as_index=False)
        .head(args.stress_per_category)
    )
    stage_1000 = pd.read_csv(root / "stage_1000/rows.csv")
    probability = select_probability_cases(
        stage_1000, args.probability_cases, args.seed
    )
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
        for candidate in amendment["candidates"]:
            stress_reason = item.get("stress_reason")
            if pd.isna(stress_reason):
                stress_reason = "probability_sample"
            tasks.append(
                {
                    "candidate": candidate,
                    "panel": item["screen_panel"],
                    "stress_reason": stress_reason,
                    "row_index": row_index,
                    "row": payload,
                }
            )

    output_root = Path("runs/ionrad_v3_20260910/observation_model_v40/map_screen")
    progress_path = output_root / "map_screen_progress_v40.json"
    partial_path = output_root / "map_screen_partial_v40.json"
    records = []
    screen_started = time.perf_counter()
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
        max_workers=args.workers,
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
            atomic_json(
                {
                    "status": "running",
                    "completed": len(records),
                    "total": len(tasks),
                    "summary": summarize(records),
                    "records": sorted(
                        records,
                        key=lambda row: (row["candidate"], row["row_index"]),
                    ),
                },
                partial_path,
            )
            atomic_json(
                {
                    "status": "running",
                    "completed": len(records),
                    "total": len(tasks),
                    "failed": sum(
                        item.get("status") != "success" for item in records
                    ),
                    "elapsed_seconds": time.perf_counter() - screen_started,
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
        "screen_only_not_a_validation_gate": True,
        "stress_cases": len(stress),
        "probability_cases": len(probability),
        "candidate_case_records": len(records),
        "summary": summarize(records),
        "records": sorted(records, key=lambda row: (row["candidate"], row["row_index"])),
        "provenance": {
            "amendment_sha256": file_sha256(amendment_path),
            "base_config_sha256": file_sha256(base_path),
            "observation_table_sha256": file_sha256(observation_path),
            "observation_metadata_sha256": file_sha256(metadata_path),
            "stage_100_rows_sha256": sha256_file(root / "stage_100/rows.csv"),
            "stage_1000_rows_sha256": sha256_file(root / "stage_1000/rows.csv"),
            "seed": args.seed,
        },
    }
    output_path = output_root / "map_screen_v40.json"
    atomic_json(output, output_path)
    atomic_json(
        {
            "status": "complete",
            "completed": len(records),
            "total": len(tasks),
            "failed": sum(item.get("status") != "success" for item in records),
            "elapsed_seconds": time.perf_counter() - screen_started,
            "result": str(output_path),
        },
        progress_path,
    )
    print(output_path)
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    # Windows multiprocessing requires the guarded entry point.
    main()
