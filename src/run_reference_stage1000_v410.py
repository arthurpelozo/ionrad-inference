"""Resumable high-fidelity v4.0.6 posterior stage on the frozen 1000 panel."""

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
import yaml

from benchmark_samplers_v404 import (
    run_nautilus,
    save_equal_samples,
    summarize_samples,
    weighted_quantile,
)
from inference_sampler_v406 import VectorizedFluxPosteriorV406
from inference_v3 import load_artifacts
from inference_v40 import build_flux_observation_v40, load_v40_amendment
from inference_v405 import candidate_config_v405
from inference_v406 import load_v406
from provenance_v3 import file_sha256
from run_sii_exact_pilot_v406 import NestedTargetV406, posterior_predictive_summary
from screen_observation_model_v40 import required_columns
from screen_observation_model_v405 import atomic_json


def stable_seed(base: int, label: str) -> int:
    return int(base) + int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "big")


def case_path(root: Path, order: int, row_index: int) -> Path:
    return root / "cases" / f"case_{order:04d}_row_{row_index}.json"


def sample_path(root: Path, order: int, row_index: int) -> Path:
    return root / "samples" / f"case_{order:04d}_row_{row_index}.npz"


def load_context(settings_path: Path):
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    base_path = Path(settings["base_config"])
    amendment405_path = Path(settings["likelihood_amendment_v405"])
    amendment406_path = Path(settings["likelihood_amendment_v406"])
    scope_path = Path(settings["scientific_scope"])
    rows_path = Path(settings["stage_rows"])
    metadata_path = Path(settings["stage_metadata"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    amendment405 = load_v40_amendment(amendment405_path)
    amendment406 = load_v406(amendment406_path)
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    rows = pd.read_csv(rows_path).sort_values("analysis_order").reset_index(drop=True)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config = candidate_config_v405(base, amendment405, "baseline_all_fitted")
    checks = {
        "scope_frozen": scope.get("scientific_scope_frozen") is True,
        "stage_authorized": scope["authorization"].get(
            "representative_1000_reference_posterior_stage"
        )
        is True,
        "full_catalog_not_authorized": scope["authorization"].get(
            "full_168211_catalog"
        )
        is False,
        "candidate_matches_scope": scope["model_decision"].get(
            "production_candidate"
        )
        == "sii_amp_sigma0p25_v406",
        "expected_rows": len(rows) == int(settings["expected_cases"]),
        "stress_rows": int((rows.panel == "certainty_stress").sum())
        == int(settings["expected_stress_cases"]),
        "probability_rows": int((rows.panel == "probability_sample").sum())
        == int(settings["expected_probability_cases"]),
        "unique_rows": not rows.row_index.duplicated().any(),
        "unique_targets": not rows.object_group_id.duplicated().any(),
        "analysis_order": rows.analysis_order.astype(int).tolist()
        == list(range(len(rows))),
        "rows_hash": metadata.get("rows_sha256") == file_sha256(rows_path),
        "scope_matches_reporting": list(
            scope["reporting_scope"]["robust_primary_parameters"]
        )
        == list(settings["reporting"]["robust_primary_parameters"]),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"v4.1.0 reference-stage prerequisites failed: {failed}.")
    sigma = amendment406["candidates"][settings["candidate"]][
        "sii_amplitude_nuisance_sigma_dex"
    ]
    if sigma is None:
        raise RuntimeError("The v4.1.0 reference stage requires the SII nuisance.")
    provenance = {
        "settings_sha256": file_sha256(settings_path),
        "base_config_sha256": file_sha256(base_path),
        "likelihood_v405_sha256": file_sha256(amendment405_path),
        "likelihood_v406_sha256": file_sha256(amendment406_path),
        "scientific_scope_sha256": file_sha256(scope_path),
        "stage_rows_sha256": file_sha256(rows_path),
        "stage_metadata_sha256": file_sha256(metadata_path),
        "observation_table_sha256": file_sha256(
            Path(amendment406["observation_table"]["output"])
        ),
        "scalar_likelihood_sha256": file_sha256(Path("src/inference_v406.py")),
        "vector_likelihood_sha256": file_sha256(
            Path("src/inference_sampler_v406.py")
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
        scope,
        rows,
        checks,
        provenance,
    )


def vectorization_check(target, seed: int, absolute: float, relative: float) -> dict:
    rng = np.random.default_rng(seed)
    unit = rng.uniform(1e-4, 1.0 - 1e-4, size=(8, target.ndim))
    points = target.prior_transform(unit)
    batch = np.asarray(target.posterior(points), dtype=float)
    scalar = np.asarray([target.posterior(point) for point in points], dtype=float)
    difference = np.abs(batch - scalar)
    maximum = float(np.max(difference))
    maximum_relative = float(
        np.max(difference / np.maximum(1.0, np.maximum(np.abs(batch), np.abs(scalar))))
    )
    passed = bool(maximum <= absolute or maximum_relative <= relative)
    if not passed:
        raise RuntimeError(
            f"Scalar/vector mismatch absolute={maximum}, relative={maximum_relative}."
        )
    return {
        "points": len(points),
        "maximum_absolute_difference": maximum,
        "maximum_relative_difference": maximum_relative,
        "passed": passed,
    }


def existing_valid(path: Path, provenance: dict) -> bool:
    if not path.is_file():
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return value.get("provenance") == provenance and value.get("status") == "success"


def run_one(
    row,
    observations: pd.DataFrame,
    artifacts,
    config: dict,
    amendment406: dict,
    sigma: float,
    settings: dict,
    provenance: dict,
) -> dict:
    order = int(row.analysis_order)
    row_index = int(row.row_index)
    root = Path(settings["output_root"])
    output = case_path(root, order, row_index)
    record = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "analysis_order": order,
        "row_index": row_index,
        "source_row": int(row.source_row),
        "plate": int(row.plate),
        "mjd": int(row.mjd),
        "fiber": int(row.fiber),
        "object_group_id": int(row.object_group_id),
        "panel": str(row.panel),
        "stress_reason": str(row.stress_reason),
        "inclusion_probability": float(row.inclusion_probability),
        "population_weight": float(row.population_weight),
        "status": "failed",
        "provenance": provenance,
    }
    started = time.perf_counter()
    try:
        observed = observations.iloc[row_index]
        if int(observed.source_row) != int(row.source_row):
            raise RuntimeError("Observation/source-row identity mismatch.")
        observation = build_flux_observation_v40(
            observed,
            artifacts,
            int(config["inference"]["minimum_usable_lines"]),
            config,
        )
        posterior = VectorizedFluxPosteriorV406(
            observation,
            artifacts,
            config,
            amendment406["sii_amplitude_nuisance"],
            sigma,
        )
        target = NestedTargetV406(
            posterior, amendment406["sii_amplitude_nuisance"]
        )
        seed = stable_seed(int(settings["seed"]), f"{order}:{row_index}")
        check = vectorization_check(
            target,
            seed,
            float(settings["maximum_batch_scalar_log_probability_difference"]),
            float(
                settings[
                    "maximum_batch_scalar_log_probability_relative_difference"
                ]
            ),
        )
        points, weights, diagnostics = run_nautilus(
            target, settings, seed, False, "selected_validation"
        )
        names = posterior.parameter_names
        summary = summarize_samples(points, weights, names, target)
        normalized = np.asarray(weights, dtype=float) / np.sum(weights)
        outer = np.column_stack(
            [
                weighted_quantile(points[:, index], normalized, [0.025, 0.975])
                for index in range(points.shape[1])
            ]
        )
        summary["q025"] = outer[0].tolist()
        summary["q975"] = outer[1].tolist()
        predictive = posterior_predictive_summary(
            target,
            points,
            weights,
            int(settings["posterior_predictive_draws"]),
            seed + 700001,
        )
        samples = sample_path(root, order, row_index)
        samples.parent.mkdir(parents=True, exist_ok=True)
        save_equal_samples(
            points,
            weights,
            int(settings["saved_equal_weight_samples"]),
            seed + 900001,
            samples,
        )
        valid = bool(
            diagnostics["completed_declared_stopping_rule"]
            and summary["weighted_effective_sample_size"]
            >= float(settings["minimum_weighted_ess"])
            and check["passed"]
        )
        record.update(
            status="success",
            valid=valid,
            elapsed_seconds=time.perf_counter() - started,
            vectorization_check=check,
            posterior=summary,
            posterior_predictive=predictive,
            diagnostics=diagnostics,
            sample_file=str(samples),
            sample_file_sha256=file_sha256(samples),
        )
    except Exception as error:
        record.update(
            elapsed_seconds=time.perf_counter() - started,
            failure_reason=f"{type(error).__name__}: {error}",
            valid=False,
        )
    atomic_json(record, output)
    return record


def run_shard(settings_path: Path, shard: int, shards: int) -> dict:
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
    threads = str(settings["blas_threads_per_process"])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = threads
    artifacts = load_artifacts(config, base_path)
    observations = pd.read_csv(
        Path(amendment406["observation_table"]["output"]),
        usecols=required_columns(list(base["emulator"]["targets"])),
    )
    selected = rows.iloc[shard::shards]
    pending = [
        row
        for row in selected.itertuples(index=False)
        if not existing_valid(
            case_path(
                Path(settings["output_root"]),
                int(row.analysis_order),
                int(row.row_index),
            ),
            provenance,
        )
    ]
    heartbeat = Path(settings["output_root"]) / f"heartbeat_{shard:02d}.json"
    started = time.perf_counter()
    completed, failed = 0, 0
    for row in pending:
        result = run_one(
            row,
            observations,
            artifacts,
            config,
            amendment406,
            sigma,
            settings,
            provenance,
        )
        completed += 1
        failed += result["status"] != "success"
        atomic_json(
            {
                "status": "running",
                "shard": shard,
                "shards": shards,
                "invocation_completed": completed,
                "invocation_total": len(pending),
                "failed": failed,
                "elapsed_seconds": time.perf_counter() - started,
                "last_analysis_order": int(row.analysis_order),
                "last_row_index": int(row.row_index),
            },
            heartbeat,
        )
    result = {
        "status": "complete",
        "shard": shard,
        "shards": shards,
        "invocation_completed": completed,
        "invocation_total": len(pending),
        "failed": failed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json(result, heartbeat)
    return result


def collect(settings_path: Path):
    settings, _, _, _, _, _, _, rows, _, provenance = load_context(settings_path)
    records = []
    root = Path(settings["output_root"])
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
    return settings, rows, provenance, records


def status(settings_path: Path) -> dict:
    settings, rows, _, records = collect(settings_path)
    successful = [record for record in records if record.get("status") == "success"]
    elapsed = [float(record["elapsed_seconds"]) for record in successful]
    remaining = len(rows) - len(records)
    median = float(np.median(elapsed)) if elapsed else None
    return {
        "expected": len(rows),
        "completed": len(records),
        "successful": len(successful),
        "valid": sum(record.get("valid") is True for record in successful),
        "failed": len(records) - len(successful),
        "remaining": remaining,
        "median_case_seconds": median,
        "idealized_remaining_hours_at_configured_workers": (
            remaining * median / int(settings["workers"]) / 3600
            if median is not None
            else None
        ),
        "output_root": settings["output_root"],
    }


def prepare(settings_path: Path) -> dict:
    settings, _, _, _, _, _, scope, rows, checks, provenance = load_context(
        settings_path
    )
    manifest = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "expected_cases": len(rows),
        "reporting_scope": scope["reporting_scope"],
        "prerequisite_checks": checks,
        "provenance": provenance,
    }
    path = Path(settings["output_root"]) / "run_manifest_v410.json"
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("provenance") != provenance:
            raise RuntimeError("Existing v4.1.0 manifest has different provenance.")
    atomic_json(manifest, path)
    print(json.dumps(manifest, indent=2))
    return manifest


def run(settings_path: Path, workers: int | None) -> None:
    prepare(settings_path)
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    count = int(workers or settings["workers"])
    root = Path(settings["output_root"])
    progress = root / "reference_stage1000_progress_v410.json"
    started = time.perf_counter()
    atomic_json({"status": "running", **status(settings_path)}, progress)
    with ProcessPoolExecutor(max_workers=count, max_tasks_per_child=1) as executor:
        futures = {
            executor.submit(run_shard, settings_path, shard, count): shard
            for shard in range(count)
        }
        for future in as_completed(futures):
            shard = futures[future]
            result = future.result()
            current = status(settings_path)
            atomic_json(
                {
                    "status": "running",
                    **current,
                    "elapsed_seconds": time.perf_counter() - started,
                    "last_completed_shard": shard,
                    "last_shard_result": result,
                },
                progress,
            )
            print(
                f"shard={shard} status={result['status']} "
                f"completed={current['completed']}/{current['expected']}",
                flush=True,
            )
    final = status(settings_path)
    atomic_json(
        {
            "status": "complete" if final["remaining"] == 0 else "partial",
            **final,
            "elapsed_seconds": time.perf_counter() - started,
        },
        progress,
    )


def summarize(settings_path: Path) -> dict:
    settings, rows, provenance, records = collect(settings_path)
    if len(records) != len(rows):
        raise RuntimeError(f"Reference stage incomplete: {len(records)}/{len(rows)}.")
    frame = pd.DataFrame(records)
    success = frame[frame.status == "success"]
    probability = success[success.panel == "probability_sample"]
    rules = settings["validity"]
    primary = settings["reporting"]["robust_primary_parameters"]
    boundary_failures = {name: 0 for name in primary}
    rows_out = []
    for record in records:
        row = {
            "analysis_order": record["analysis_order"],
            "row_index": record["row_index"],
            "panel": record["panel"],
            "status": record["status"],
            "valid": record.get("valid", False),
            "population_weight": record["population_weight"],
        }
        if record["status"] == "success":
            posterior = record["posterior"]
            names = posterior["parameter_names"]
            for name in primary:
                index = names.index(name)
                row[f"{name}_q16"] = posterior["q16"][index]
                row[f"{name}_q50"] = posterior["q50"][index]
                row[f"{name}_q84"] = posterior["q84"][index]
                row[f"{name}_boundary_mass"] = posterior["boundary_fraction"][index]
                if (
                    record["panel"] == "probability_sample"
                    and posterior["boundary_fraction"][index]
                    > float(rules["maximum_primary_boundary_mass"])
                ):
                    boundary_failures[name] += 1
            row["ppc_p_value"] = record["posterior_predictive"][
                "posterior_predictive_p_value"
            ]
        rows_out.append(row)
    output_rows = Path(settings["output_root"]) / "reference_stage1000_rows_v410.csv"
    pd.DataFrame(rows_out).to_csv(output_rows, index=False)
    probability_expected = int(settings["expected_probability_cases"])
    probability_success_fraction = len(probability) / probability_expected
    ppc_low, ppc_high = map(
        float, rules["posterior_predictive_reference_interval"]
    )
    ppc_inside = float(
        np.mean(
            [
                ppc_low
                <= record["posterior_predictive"]["posterior_predictive_p_value"]
                <= ppc_high
                for record in records
                if record.get("status") == "success"
                and record["panel"] == "probability_sample"
            ]
        )
    )
    boundary_fractions = {
        name: boundary_failures[name] / probability_expected for name in primary
    }
    gates = {
        "probability_success_fraction": bool(
            probability_success_fraction
            >= float(rules["minimum_probability_panel_success_fraction"])
        ),
        "all_successful_cases_valid": bool(
            all(record.get("valid") is True for record in records if record["status"] == "success")
        ),
        "primary_boundary_fraction": bool(
            all(
                fraction
                <= float(
                    rules[
                        "maximum_probability_fraction_exceeding_primary_boundary_mass"
                    ]
                )
                for fraction in boundary_fractions.values()
            )
        ),
        "posterior_predictive_fraction": bool(
            ppc_inside
            >= float(rules["minimum_probability_fraction_inside_PPC_interval"])
        ),
    }
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "cases": len(records),
        "successful": len(success),
        "valid": int(success.valid.sum()),
        "probability_success_fraction": probability_success_fraction,
        "probability_PPC_inside_reference_fraction": ppc_inside,
        "probability_primary_boundary_exceedance_fraction": boundary_fractions,
        "gates": gates,
        "reference_stage_passed": bool(all(gates.values())),
        "full_catalog_authorized": False,
        "accelerated_method_validation_next": bool(all(gates.values())),
        "rows_sha256": file_sha256(output_rows),
        "provenance": provenance,
    }
    atomic_json(
        result,
        Path(settings["output_root"]) / "reference_stage1000_summary_v410.json",
    )
    print(json.dumps(result, indent=2))
    if not result["reference_stage_passed"]:
        raise SystemExit(2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("prepare", "run", "status", "summarize")
    )
    parser.add_argument("--config", default="config/reference_stage1000_v410.yaml")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "prepare":
        prepare(path)
    elif args.action == "run":
        run(path, args.workers)
    elif args.action == "status":
        print(json.dumps(status(path), indent=2))
    else:
        summarize(path)


if __name__ == "__main__":
    main()

