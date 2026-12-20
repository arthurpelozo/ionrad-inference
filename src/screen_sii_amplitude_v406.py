"""MAP ranking screen for the v4.0.6 common-[S II]-amplitude nuisance."""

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

from inference_v3 import load_artifacts, map_estimate
from inference_v40 import build_flux_observation_v40, load_v40_amendment
from inference_v405 import candidate_config_v405
from inference_v406 import load_v406, make_posterior_v406, posterior_parameter_names
from provenance_v3 import file_sha256
from screen_observation_model_v40 import required_columns
from screen_observation_model_v405 import atomic_json, paired_shifts, residual_summary


_CONTEXT = None


def initialize_worker(v406_path: str) -> None:
    global _CONTEXT
    amendment = load_v406(Path(v406_path))
    base_path = Path(amendment["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    base_amendment = load_v40_amendment(Path(amendment["base_amendment"]))
    artifacts = load_artifacts(base, base_path)
    _CONTEXT = (base, base_amendment, amendment, artifacts)


def screen_case(task: dict) -> dict:
    if _CONTEXT is None:
        raise RuntimeError("Worker context was not initialized.")
    base, base_amendment, amendment, artifacts = _CONTEXT
    config = candidate_config_v405(base, base_amendment, "baseline_all_fitted")
    source = pd.Series(task["row"])
    observation = build_flux_observation_v40(
        source,
        artifacts,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    posterior = make_posterior_v406(
        observation, artifacts, config, amendment, task["candidate"]
    )
    started = time.perf_counter()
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
    boundary = np.minimum(
        (theta - posterior.bounds[:, 0]) / spans,
        (posterior.bounds[:, 1] - theta) / spans,
    )
    return {
        "candidate": task["candidate"],
        "panel": task["panel"],
        "stress_reason": task["stress_reason"],
        "row_index": int(task["row_index"]),
        "source_row": int(task["row"]["source_row"]),
        "status": "success",
        "parameter_names": posterior_parameter_names(posterior),
        "map": theta.tolist(),
        "map_log_probability": float(log_probability),
        "likelihood_flux_count": int(dof),
        "nominal_reduced_quadratic_at_map": quadratic / dof,
        "reference_tail_probability_at_map_not_a_posterior_pvalue": float(
            chi2.sf(quadratic, dof)
        ),
        "residual_names": names,
        "standardized_residuals_at_map": standardized.tolist(),
        "fractional_distance_to_parameter_boundary": boundary.tolist(),
        "minimum_fractional_distance_to_parameter_boundary": float(np.min(boundary)),
        "elapsed_seconds": time.perf_counter() - started,
    }


def summarize(records: list[dict], amendment: dict) -> dict:
    successful = [record for record in records if record.get("status") == "success"]
    by_candidate = {}
    nuisance_name = amendment["sii_amplitude_nuisance"]["parameter_name"]
    for candidate in amendment["candidates"]:
        chosen = [record for record in successful if record["candidate"] == candidate]
        panels = {}
        for panel in ("probability", "stress", "all"):
            subset = chosen if panel == "all" else [r for r in chosen if r["panel"] == panel]
            if not subset:
                continue
            tails = np.asarray(
                [r["reference_tail_probability_at_map_not_a_posterior_pvalue"] for r in subset]
            )
            nuisance = []
            for record in subset:
                if nuisance_name in record["parameter_names"]:
                    nuisance.append(
                        float(record["map"][record["parameter_names"].index(nuisance_name)])
                    )
            panels[panel] = {
                "cases": len(subset),
                "median_nominal_reduced_quadratic_at_map": float(
                    np.median([r["nominal_reduced_quadratic_at_map"] for r in subset])
                ),
                "fraction_reference_tail_below_0p01_at_map": float(np.mean(tails < 0.01)),
                "fraction_within_1pct_of_any_parameter_boundary": float(
                    np.mean(
                        [r["minimum_fractional_distance_to_parameter_boundary"] < 0.01 for r in subset]
                    )
                ),
                "delta_logSII_map": (
                    {
                        "q10": float(np.quantile(nuisance, 0.1)),
                        "q50": float(np.quantile(nuisance, 0.5)),
                        "q90": float(np.quantile(nuisance, 0.9)),
                        "maximum_absolute": float(np.max(np.abs(nuisance))),
                    }
                    if nuisance
                    else None
                ),
                "standardized_residuals_at_map": residual_summary(subset),
            }
        by_candidate[candidate] = {
            "successful": len(chosen),
            "failed": sum(
                record["candidate"] == candidate and record.get("status") != "success"
                for record in records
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
    parser.add_argument("--config", default="config/likelihood_v406.yaml")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--limit-cases", type=int)
    parser.add_argument("--candidates", nargs="+")
    parser.add_argument(
        "--output-root",
        default="runs/ionrad_v3_20260910/observation_model_v406/map_screen",
    )
    args = parser.parse_args()
    config_path = Path(args.config)
    amendment = load_v406(config_path)
    workers = args.workers or int(amendment["screen_design"]["workers"])
    candidates = args.candidates or list(amendment["candidates"])
    unknown = sorted(set(candidates) - set(amendment["candidates"]))
    if unknown:
        raise ValueError(f"Unknown candidates: {unknown}")
    base_path = Path(amendment["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    source_screen_path = Path(amendment["source_screen"])
    source_screen = json.loads(source_screen_path.read_text(encoding="utf-8"))
    selected = {}
    for record in source_screen["records"]:
        if record.get("status") != "success" or record["candidate"] != "baseline_all_fitted":
            continue
        selected[int(record["row_index"])] = {
            "panel": record["panel"],
            "stress_reason": record["stress_reason"],
        }
    if len(selected) != 37:
        raise RuntimeError(f"Expected the frozen 37-case v4.0.5 set, found {len(selected)}.")
    if args.limit_cases is not None:
        selected = dict(list(sorted(selected.items()))[: int(args.limit_cases)])
    observation_path = Path(amendment["observation_table"]["output"])
    frame = pd.read_csv(
        observation_path,
        usecols=required_columns(list(base["emulator"]["targets"])),
    )
    tasks = []
    for row_index, metadata in sorted(selected.items()):
        payload = frame.iloc[row_index].to_dict()
        for candidate in candidates:
            tasks.append(
                {
                    "candidate": candidate,
                    "panel": metadata["panel"],
                    "stress_reason": metadata["stress_reason"],
                    "row_index": row_index,
                    "row": payload,
                }
            )

    output_root = Path(args.output_root)
    progress_path = output_root / "sii_amplitude_progress_v406.json"
    partial_path = output_root / "sii_amplitude_partial_v406.json"
    records = []
    started = time.perf_counter()
    atomic_json(
        {"status": "running", "completed": 0, "total": len(tasks), "failed": 0},
        progress_path,
    )
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize_worker,
        initargs=(str(config_path),),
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
                f"candidate={record['candidate']} row={record['row_index']} status={record['status']}",
                flush=True,
            )

    output = {
        "schema_version": 1,
        "scientific_role": "prospective MAP ranking screen, not a validation gate",
        "cases": len(selected),
        "candidates": candidates,
        "records": sorted(records, key=lambda r: (r["candidate"], r["row_index"])),
        "summary": summarize(records, amendment),
        "provenance": {
            "config_sha256": file_sha256(config_path),
            "source_screen_sha256": file_sha256(source_screen_path),
            "physical_diagnosis_sha256": file_sha256(Path(amendment["physical_diagnosis"])),
            "observation_table_sha256": file_sha256(observation_path),
            "inference_v406_sha256": file_sha256(Path("src/inference_v406.py")),
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    output_path = output_root / "sii_amplitude_screen_v406.json"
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
    main()
