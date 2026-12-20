"""Run a small exact Nautilus pilot for the prospective v4.0.6 model."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import erf, erfinv
import yaml

from benchmark_samplers_v404 import (
    run_nautilus,
    save_equal_samples,
    summarize_samples,
)
from inference_sampler_v40 import VectorizedFluxPosteriorV40
from inference_sampler_v406 import VectorizedFluxPosteriorV406
from inference_v3 import load_artifacts
from inference_v40 import build_flux_observation_v40, load_v40_amendment
from inference_v405 import candidate_config_v405
from inference_v406 import load_v406, posterior_parameter_names
from provenance_v3 import file_sha256
from screen_observation_model_v40 import required_columns
from screen_observation_model_v405 import atomic_json


class NestedTargetV406:
    """Normalized prior transform plus pure likelihood for Nautilus."""

    def __init__(self, posterior, nuisance_settings: dict | None = None):
        self.posterior = posterior
        self.bounds = np.asarray(posterior.bounds, dtype=float)
        self.ndim = len(self.bounds)
        self.ebv_index = self.ndim - 2
        self.ebv_sigma = float(posterior.config["inference"]["ebv_halfnormal_sigma"])
        low, high = self.bounds[self.ebv_index]
        scale = self.ebv_sigma * np.sqrt(2.0)
        self.ebv_cdf_low = float(erf(low / scale))
        self.ebv_cdf_high = float(erf(high / scale))
        self.nuisance_settings = nuisance_settings
        self.nuisance_index = None
        if nuisance_settings is not None:
            self.nuisance_index = int(posterior.sii_parameter_index)
            self.nuisance_mean = float(nuisance_settings.get("prior_mean_dex", 0.0))
            self.nuisance_sigma = float(posterior.sii_sigma_dex)
            nlow, nhigh = self.bounds[self.nuisance_index]
            normal_scale = self.nuisance_sigma * np.sqrt(2.0)
            self.nuisance_cdf_low = float(
                0.5 * (1.0 + erf((nlow - self.nuisance_mean) / normal_scale))
            )
            self.nuisance_cdf_high = float(
                0.5 * (1.0 + erf((nhigh - self.nuisance_mean) / normal_scale))
            )
        sensitivity = posterior.config["inference"].get("prior_sensitivity_normal")
        if sensitivity:
            raise RuntimeError("The exact pilot does not support sensitivity priors.")

    def prior_transform(self, unit: np.ndarray) -> np.ndarray:
        unit = np.asarray(unit, dtype=float)
        transformed = self.bounds[:, 0] + unit * (self.bounds[:, 1] - self.bounds[:, 0])
        ebv_probability = self.ebv_cdf_low + unit[..., self.ebv_index] * (
            self.ebv_cdf_high - self.ebv_cdf_low
        )
        transformed[..., self.ebv_index] = (
            self.ebv_sigma * np.sqrt(2.0) * erfinv(ebv_probability)
        )
        if self.nuisance_index is not None:
            probability = self.nuisance_cdf_low + unit[..., self.nuisance_index] * (
                self.nuisance_cdf_high - self.nuisance_cdf_low
            )
            transformed[..., self.nuisance_index] = self.nuisance_mean + (
                self.nuisance_sigma
                * np.sqrt(2.0)
                * erfinv(2.0 * probability - 1.0)
            )
        return transformed

    def log_prior_kernel(self, theta: np.ndarray):
        theta = np.asarray(theta, dtype=float)
        value = -0.5 * (theta[..., self.ebv_index] / self.ebv_sigma) ** 2
        if self.nuisance_index is not None:
            value -= 0.5 * (
                (theta[..., self.nuisance_index] - self.nuisance_mean)
                / self.nuisance_sigma
            ) ** 2
        return value

    def log_likelihood(self, theta: np.ndarray):
        theta = np.asarray(theta, dtype=float)
        result = self.posterior(theta) - self.log_prior_kernel(theta)
        return float(result) if theta.ndim == 1 else result


def build_case(settings_path: Path, candidate: str, row_index: int):
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    if candidate not in settings["candidates"]:
        raise ValueError(f"Candidate {candidate!r} is not preregistered.")
    case_lookup = {int(item["row_index"]): item["label"] for item in settings["cases"]}
    if int(row_index) not in case_lookup:
        raise ValueError(f"Row {row_index} is not preregistered.")
    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    amendment405 = load_v40_amendment(Path(settings["likelihood_amendment_v405"]))
    amendment406 = load_v406(Path(settings["likelihood_amendment_v406"]))
    config = candidate_config_v405(base, amendment405, "baseline_all_fitted")
    artifacts = load_artifacts(base, base_path)
    observations = pd.read_csv(
        Path(amendment406["observation_table"]["output"]),
        usecols=required_columns(list(base["emulator"]["targets"])),
    )
    observation = build_flux_observation_v40(
        observations.iloc[int(row_index)],
        artifacts,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    sigma = amendment406["candidates"][candidate]["sii_amplitude_nuisance_sigma_dex"]
    if sigma is None:
        posterior = VectorizedFluxPosteriorV40(observation, artifacts, config)
        nuisance_settings = None
    else:
        posterior = VectorizedFluxPosteriorV406(
            observation,
            artifacts,
            config,
            amendment406["sii_amplitude_nuisance"],
            float(sigma),
        )
        nuisance_settings = amendment406["sii_amplitude_nuisance"]
    return settings, amendment406, case_lookup[int(row_index)], NestedTargetV406(
        posterior, nuisance_settings
    )


def vectorization_check(target: NestedTargetV406, seed: int, tolerance: float) -> dict:
    rng = np.random.default_rng(seed)
    unit = rng.uniform(1e-4, 1.0 - 1e-4, size=(16, target.ndim))
    points = target.prior_transform(unit)
    batch = np.asarray(target.posterior(points), dtype=float)
    scalar = np.asarray([target.posterior(point) for point in points], dtype=float)
    difference = np.abs(batch - scalar)
    maximum = float(np.max(difference))
    if not np.isfinite(maximum) or maximum > tolerance:
        raise RuntimeError(
            f"Scalar/vector log-probability mismatch {maximum} exceeds {tolerance}."
        )
    return {"points": len(points), "maximum_absolute_difference": maximum, "passed": True}


def posterior_predictive_summary(
    target: NestedTargetV406,
    points: np.ndarray,
    weights: np.ndarray,
    draws: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    normalized = np.asarray(weights, dtype=float) / np.sum(weights)
    chosen = rng.choice(len(points), size=draws, replace=True, p=normalized)
    observed_quadratics, replicated_quadratics = [], []
    residual_rows = []
    names = None
    for index in chosen:
        theta = np.asarray(points[index], dtype=float)
        posterior = target.posterior
        model = posterior.model_fluxes(theta)
        covariance = posterior._nominal_covariance(theta, model)
        residual = posterior.observation.fluxes - model
        quadratic = float(residual @ np.linalg.solve(covariance, residual))
        replicate = rng.multivariate_normal(model, covariance)
        replicate_residual = replicate - model
        replicated = float(
            replicate_residual @ np.linalg.solve(covariance, replicate_residual)
        )
        observed_quadratics.append(quadratic)
        replicated_quadratics.append(replicated)
        current_names, standardized = posterior.posterior_predictive_residuals(theta)
        names = current_names
        residual_rows.append(standardized)
    residual_array = np.asarray(residual_rows, dtype=float)
    return {
        "draws": draws,
        "posterior_predictive_p_value": float(
            (1 + np.sum(np.asarray(replicated_quadratics) >= observed_quadratics))
            / (draws + 1)
        ),
        "median_reduced_observed_quadratic": float(
            np.median(observed_quadratics) / len(target.posterior.observation.fluxes)
        ),
        "median_standardized_residual_by_line": {
            name: float(np.median(residual_array[:, index]))
            for index, name in enumerate(names)
        },
    }


def run_case(settings_path: Path, candidate: str, row_index: int) -> dict:
    settings, _, label, target = build_case(settings_path, candidate, row_index)
    seed = int(settings["seed"]) + int(row_index) * 17 + settings["candidates"].index(candidate) * 100003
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
    posterior_summary = summarize_samples(points, weights, names, target)
    posterior_predictive = posterior_predictive_summary(
        target,
        points,
        weights,
        int(settings["posterior_predictive_draws"]),
        seed + 700001,
    )
    root = Path(settings["output_root"])
    stem = f"{label}_row_{row_index}_{candidate}"
    sample_path = root / "samples" / f"{stem}.npz"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    save_equal_samples(
        points,
        weights,
        int(settings["saved_equal_weight_samples"]),
        seed + 900001,
        sample_path,
    )
    result = {
        "schema_version": 1,
        "diagnostic_only": True,
        "candidate": candidate,
        "case_label": label,
        "row_index": int(row_index),
        "elapsed_seconds": time.perf_counter() - started,
        "vectorization_check": check,
        "posterior": posterior_summary,
        "posterior_predictive": posterior_predictive,
        "diagnostics": diagnostics,
        "sample_file": str(sample_path),
        "sample_file_sha256": file_sha256(sample_path),
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "inference_sampler_v406_sha256": file_sha256(
                Path("src/inference_sampler_v406.py")
            ),
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    output_path = root / "cases" / f"{stem}.json"
    atomic_json(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/sii_exact_pilot_v406.yaml")
    parser.add_argument("--candidate")
    parser.add_argument("--row-index", type=int)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    settings_path = Path(args.config)
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    if not args.all:
        if args.candidate is None or args.row_index is None:
            raise ValueError("Provide --all or both --candidate and --row-index.")
        result = run_case(settings_path, args.candidate, args.row_index)
        print(json.dumps(result, indent=2))
        return

    tasks = [
        (candidate, int(case["row_index"]))
        for case in settings["cases"]
        for candidate in settings["candidates"]
    ]
    root = Path(settings["output_root"])
    progress_path = root / "exact_pilot_progress_v406.json"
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
                    "failed": sum(r["status"] != "success" for r in results),
                    "elapsed_seconds": time.perf_counter() - started,
                    "last_candidate": candidate,
                    "last_row_index": row_index,
                },
                progress_path,
            )
            print(f"candidate={candidate} row={row_index} status={result['status']}", flush=True)
    manifest_path = root / "exact_pilot_manifest_v406.json"
    atomic_json(
        {
            "schema_version": 1,
            "diagnostic_only": True,
            "results": sorted(results, key=lambda r: (r["row_index"], r["candidate"])),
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
