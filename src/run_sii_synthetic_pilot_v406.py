"""Run the preregistered focused exact synthetic validation for v4.0.6."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from benchmark_samplers_v404 import run_nautilus, save_equal_samples, summarize_samples
from inference_sampler_v40 import VectorizedFluxPosteriorV40
from inference_sampler_v406 import VectorizedFluxPosteriorV406
from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import HB_WAVELENGTH, extinction_k, load_artifacts
from inference_v40 import build_flux_observation_v40, load_v40_amendment
from inference_v405 import candidate_config_v405
from inference_v406 import load_v406, posterior_parameter_names
from production_grid_v2 import TARGET_NUMERATORS
from provenance_v3 import file_sha256
from recovery_v40 import base_synthetic_row
from run_sii_exact_pilot_v406 import (
    NestedTargetV406,
    posterior_predictive_summary,
    vectorization_check,
)
from screen_observation_model_v405 import atomic_json


def case_seed(base_seed: int, case_id: str) -> int:
    offset = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:4], "big")
    return int(base_seed) + offset


def load_source_rows(settings: dict) -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_csv(path)
        for name, path in settings["sources"].items()
    }


def resolve_case(specification: dict, sources: dict[str, pd.DataFrame]) -> dict:
    source_name = specification["source"]
    frame = sources[source_name]
    if "source_case_id" in specification:
        selected = frame[frame.case_id.astype(str) == str(specification["source_case_id"])]
    else:
        selected = frame[
            (frame.anchor_id.astype(str) == str(specification["anchor_id"]))
            & (frame.variant_id.astype(str) == str(specification["variant_id"]))
        ]
    if len(selected) != 1:
        raise RuntimeError(
            f"Case {specification['case_id']} resolves to {len(selected)} rows."
        )
    row = selected.iloc[0].copy()
    if source_name == "mixture_cases":
        log_ratios = {
            target: float(row[target]) for target in TARGET_NUMERATORS
        }
        truth = {
            "oh12": float(row.truth_oh12),
            "logU": float(row.truth_logU),
            "logNO": float(row.truth_logNO),
            "lognH": float(row.truth_lognH),
            "source_logAgeYr": float(row.truth_source_logAgeYr),
            "stellar_logZ_absolute": float(row.truth_stellar_logZ_absolute),
        }
        anchor_id = str(row.anchor_id)
        variant_id = f"{row.family}_f{float(row.secondary_hbeta_fraction):.2f}"
    else:
        log_ratios = {
            target: float(np.log10(float(row[numerator]) / float(row.Hb_flux)))
            for target, numerator in TARGET_NUMERATORS.items()
        }
        truth = {
            "oh12": float(row.oh12),
            "logU": float(row.logU),
            "logNO": float(row.logNO),
            "lognH": float(row.lognH),
            "source_logAgeYr": float(row.logAgeYr),
            "stellar_logZ_absolute": float(row.stellar_logZ_absolute),
        }
        anchor_id = str(row.anchor_id)
        variant_id = str(row.variant_id)
    return {
        "case_id": str(specification["case_id"]),
        "family": str(specification["family"]),
        "source": source_name,
        "anchor_id": anchor_id,
        "variant_id": variant_id,
        "truth": truth,
        "log_ratios": log_ratios,
    }


def load_context(settings_path: Path):
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    holdout = json.loads(Path(settings["exact_holdout_summary"]).read_text(encoding="utf-8"))
    if holdout["decision"]["advance_to_synthetic_validation"] is not True:
        raise RuntimeError("The exact holdout did not authorize synthetic validation.")
    if settings["candidates"] != ["baseline_v405", "sii_amp_sigma0p25"]:
        raise RuntimeError("The synthetic candidates differ from the frozen holdout decision.")
    sources = load_source_rows(settings)
    resolved = [resolve_case(specification, sources) for specification in settings["cases"]]
    identifiers = [case["case_id"] for case in resolved]
    if len(resolved) != 14 or len(set(identifiers)) != len(identifiers):
        raise RuntimeError("The preregistered 14-case synthetic design is not one-to-one.")
    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    amendment405 = load_v40_amendment(Path(settings["likelihood_amendment_v405"]))
    amendment406 = load_v406(Path(settings["likelihood_amendment_v406"]))
    config = candidate_config_v405(base, amendment405, "baseline_all_fitted")
    return settings, resolved, base_path, base, config, amendment406


def build_observation(case: dict, artifacts, config: dict, settings: dict):
    synthetic = settings["synthetic_observation"]
    rng = np.random.default_rng(case_seed(settings["seed"], case["case_id"]))
    ebv = float(synthetic["ebv"])
    log_amplitude = float(synthetic["log_flux_scale"])
    amplitude = 10.0**log_amplitude
    wavelengths = np.asarray(
        [HB_WAVELENGTH]
        + [TARGET_OBSERVATIONS[target][2] for target in artifacts.targets],
        dtype=float,
    )
    log_ratios = np.asarray(
        [case["log_ratios"][target] for target in artifacts.targets], dtype=float
    )
    intrinsic = np.asarray([1.0, *(10.0**log_ratios)], dtype=float)
    true_fluxes = amplitude * intrinsic * 10.0 ** (
        -0.4 * ebv * extinction_k(wavelengths, config)
    )
    calibration_slope = 0.0
    if bool(synthetic["draw_wavelength_correlated_calibration_tilt"]):
        sigma = float(
            config["inference"].get("calibration_log_wavelength_tilt_sigma", 0.0)
        )
        calibration_slope = float(rng.normal(0.0, sigma))
        x = np.log(wavelengths / HB_WAVELENGTH)
        true_fluxes *= np.exp(calibration_slope * x - 0.5 * sigma**2 * x**2)
    template = base_synthetic_row(true_fluxes, artifacts.targets, config, settings)
    observation = build_flux_observation_v40(
        template,
        artifacts,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    observed = rng.multivariate_normal(observation.fluxes, observation.covariance)
    for _ in range(100):
        if observed[0] > 0:
            break
        observed = rng.multivariate_normal(observation.fluxes, observation.covariance)
    if observed[0] <= 0:
        raise RuntimeError("Could not generate positive observed Hbeta.")
    diagnostic = observation.diagnostic_fluxes.copy()
    if len(diagnostic):
        diagnostic += rng.normal(0.0, np.sqrt(observation.diagnostic_variances))
    generated = replace(
        observation,
        fluxes=np.asarray(observed, dtype=float),
        diagnostic_fluxes=np.asarray(diagnostic, dtype=float),
    )
    truth = dict(case["truth"])
    truth.update(ebv=ebv, log_flux_scale=log_amplitude)
    return generated, truth, calibration_slope


def make_target(candidate: str, observation, artifacts, config: dict, amendment406: dict):
    sigma = amendment406["candidates"][candidate]["sii_amplitude_nuisance_sigma_dex"]
    if sigma is None:
        posterior = VectorizedFluxPosteriorV40(observation, artifacts, config)
        nuisance = None
    else:
        posterior = VectorizedFluxPosteriorV406(
            observation,
            artifacts,
            config,
            amendment406["sii_amplitude_nuisance"],
            float(sigma),
        )
        nuisance = amendment406["sii_amplitude_nuisance"]
    return NestedTargetV406(posterior, nuisance)


def run_case(settings_path: Path, case_id: str, candidate: str) -> dict:
    settings, cases, base_path, _, config, amendment406 = load_context(settings_path)
    case_lookup = {case["case_id"]: case for case in cases}
    if case_id not in case_lookup or candidate not in settings["candidates"]:
        raise ValueError(f"Unregistered synthetic task {case_id}/{candidate}.")
    case = case_lookup[case_id]
    artifacts = load_artifacts(config, base_path)
    observation, truth, calibration_slope = build_observation(
        case, artifacts, config, settings
    )
    target = make_target(candidate, observation, artifacts, config, amendment406)
    seed = (
        case_seed(settings["seed"] + 1_000_000, case_id)
        + settings["candidates"].index(candidate) * 100_003
    )
    check = vectorization_check(
        target,
        seed,
        float(settings["maximum_batch_scalar_log_probability_difference"]),
    )
    started = time.perf_counter()
    points, weights, diagnostics = run_nautilus(
        target, settings, seed, False, "selected_validation"
    )
    names = posterior_parameter_names(target.posterior)
    posterior = summarize_samples(points, weights, names, target)
    predictive = posterior_predictive_summary(
        target,
        points,
        weights,
        int(settings["posterior_predictive_draws"]),
        seed + 700_001,
    )
    root = Path(settings["output_root"])
    stem = f"{case_id}_{candidate}"
    sample_path = root / "samples" / f"{stem}.npz"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    save_equal_samples(
        points,
        weights,
        int(settings["saved_equal_weight_samples"]),
        seed + 900_001,
        sample_path,
    )
    result = {
        "schema_version": 1,
        "diagnostic_only": True,
        "case_id": case_id,
        "family": case["family"],
        "source": case["source"],
        "anchor_id": case["anchor_id"],
        "variant_id": case["variant_id"],
        "candidate": candidate,
        "truth": truth,
        "observation_realization": {
            "seed": case_seed(settings["seed"], case_id),
            "calibration_tilt_slope": calibration_slope,
            "likelihood_fluxes_including_Hbeta": len(observation.fluxes),
            "diagnostic_lines": list(observation.diagnostic_targets),
            "additional_nominal_structural_discrepancy_drawn": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "vectorization_check": check,
        "posterior": posterior,
        "posterior_predictive": predictive,
        "diagnostics": diagnostics,
        "sample_file": str(sample_path),
        "sample_file_sha256": file_sha256(sample_path),
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "base_config_sha256": file_sha256(base_path),
            "likelihood_v405_sha256": file_sha256(
                Path(settings["likelihood_amendment_v405"])
            ),
            "likelihood_v406_sha256": file_sha256(
                Path(settings["likelihood_amendment_v406"])
            ),
            "runner_sha256": file_sha256(Path(__file__)),
        },
    }
    output_path = root / "cases" / f"{stem}.json"
    atomic_json(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/sii_synthetic_pilot_v406.yaml")
    parser.add_argument("--case-id")
    parser.add_argument("--candidate")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    settings_path = Path(args.config)
    settings, cases, _, _, _, _ = load_context(settings_path)
    if not args.all:
        if args.case_id is None or args.candidate is None:
            raise ValueError("Provide --all or both --case-id and --candidate.")
        print(json.dumps(run_case(settings_path, args.case_id, args.candidate), indent=2))
        return
    tasks = [
        (case["case_id"], candidate)
        for case in cases
        for candidate in settings["candidates"]
    ]
    root = Path(settings["output_root"])
    progress_path = root / "synthetic_pilot_progress_v406.json"
    results = []
    started = time.perf_counter()
    atomic_json(
        {"status": "running", "completed": 0, "total": len(tasks), "failed": 0},
        progress_path,
    )
    previous_threads = {
        name: os.environ.get(name)
        for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]
    }
    for name in previous_threads:
        os.environ[name] = "1"
    try:
        with ProcessPoolExecutor(
            max_workers=int(settings["maximum_parallel_jobs"]),
            max_tasks_per_child=1,
        ) as executor:
            futures = {
                executor.submit(run_case, settings_path, case_id, candidate): (
                    case_id,
                    candidate,
                )
                for case_id, candidate in tasks
            }
            for future in as_completed(futures):
                case_id, candidate = futures[future]
                try:
                    result = future.result()
                    result["status"] = "success"
                except Exception as error:
                    result = {
                        "case_id": case_id,
                        "candidate": candidate,
                        "status": "failed",
                        "failure_reason": f"{type(error).__name__}: {error}",
                    }
                results.append(result)
                atomic_json(
                    {
                        "status": "running",
                        "completed": len(results),
                        "total": len(tasks),
                        "failed": sum(r["status"] != "success" for r in results),
                        "elapsed_seconds": time.perf_counter() - started,
                        "last_case_id": case_id,
                        "last_candidate": candidate,
                    },
                    progress_path,
                )
                print(f"case={case_id} candidate={candidate} status={result['status']}", flush=True)
    finally:
        for name, value in previous_threads.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    manifest_path = root / "synthetic_pilot_manifest_v406.json"
    atomic_json(
        {
            "schema_version": 1,
            "scientific_role": settings["scientific_role"],
            "diagnostic_only": True,
            "results": sorted(results, key=lambda r: (r["case_id"], r["candidate"])),
            "provenance": {"settings_sha256": file_sha256(settings_path)},
        },
        manifest_path,
    )
    atomic_json(
        {
            "status": "complete",
            "completed": len(results),
            "total": len(tasks),
            "failed": sum(r["status"] != "success" for r in results),
            "elapsed_seconds": time.perf_counter() - started,
            "result": str(manifest_path),
        },
        progress_path,
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
