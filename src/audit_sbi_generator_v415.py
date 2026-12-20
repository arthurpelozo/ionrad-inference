"""Audit exact equivalence of a prospective v4.1.5 prior-predictive generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from accelerated_posterior_v411 import (
    load_settings as load_accelerated_settings,
    split_path,
    validate_frozen_split,
)
from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import HB_WAVELENGTH, extinction_k, load_artifacts
from inference_v40 import build_flux_observation_v40
from inference_sampler_v406 import VectorizedFluxPosteriorV406
from provenance_v3 import file_sha256
from run_reference_stage1000_v410 import load_context
from run_sii_exact_pilot_v406 import NestedTargetV406
from screen_observation_model_v40 import required_columns
from screen_observation_model_v405 import atomic_json


def batch_model_and_covariance(posterior, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the exact mean and Gaussian covariance used by v4.1.0."""

    theta = np.asarray(theta, dtype=float)
    feature_count = len(posterior.artifacts.features)
    physical = theta[:, :feature_count]
    predicted_log = posterior._predict_log_ratios_batch(physical)
    indices = posterior.observation.member_indices
    selected_log = predicted_log[:, indices].copy()
    sii_positions = np.asarray(
        [int(index) in posterior.sii_target_indices for index in indices], dtype=bool
    )
    selected_log[:, sii_positions] += theta[:, posterior.sii_parameter_index, None]
    member_wavelengths = np.asarray(
        [TARGET_OBSERVATIONS[posterior.artifacts.targets[index]][2] for index in indices],
        dtype=float,
    )
    individual = (
        10.0 ** theta[:, -1, None]
        * 10.0 ** selected_log
        * 10.0
        ** (
            -0.4
            * theta[:, -2, None]
            * extinction_k(member_wavelengths, posterior.config)[None, :]
        )
    )
    grouped = individual @ posterior.observation.projection.T
    hb = 10.0 ** theta[:, -1] * 10.0 ** (
        -0.4 * theta[:, -2] * posterior.observation.k_lambda[0]
    )
    model = np.column_stack((hb, grouped))

    covariance_dex = posterior._individual_covariance_dex_batch(physical)
    individual_covariance = (
        individual[:, :, None]
        * individual[:, None, :]
        * np.expm1(np.log(10.0) ** 2 * covariance_dex)
    )
    projection = posterior.observation.projection
    grouped_covariance = np.einsum(
        "gm,bmn,hn->bgh",
        projection,
        individual_covariance,
        projection,
        optimize=True,
    )
    covariance = np.broadcast_to(
        posterior.observation.covariance,
        (len(theta), *posterior.observation.covariance.shape),
    ).copy()
    covariance[:, 1:, 1:] += grouped_covariance
    tilt_sigma = float(
        posterior.config["inference"].get("calibration_log_wavelength_tilt_sigma", 0.0)
    )
    if tilt_sigma > 0:
        x = np.log(posterior.observation.wavelengths / HB_WAVELENGTH)
        covariance += (
            model[:, :, None]
            * model[:, None, :]
            * np.expm1(tilt_sigma**2 * np.outer(x, x))[None, :, :]
        )
    diagonal = np.diagonal(covariance, axis1=1, axis2=2)
    ridge_scale = np.maximum(np.median(diagonal, axis=1), np.finfo(float).tiny)
    covariance += (
        np.eye(covariance.shape[1])[None, :, :]
        * ridge_scale[:, None, None]
        * 1e-12
    )
    if posterior.config["inference"].get("likelihood_family") != "gaussian":
        raise RuntimeError("The v4.1.5 audit is frozen to the selected Gaussian v4.1.0 model.")
    return model, covariance


def scaled_difference(batch: np.ndarray, scalar: np.ndarray) -> tuple[float, float]:
    absolute = float(np.max(np.abs(batch - scalar)))
    scale = np.maximum(1.0, np.maximum(np.abs(batch), np.abs(scalar)))
    relative = float(np.max(np.abs(batch - scalar) / scale))
    return absolute, relative


def audit(config_path: Path) -> dict:
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    reference_path = Path(settings["reference_settings"])
    (
        reference,
        base_path,
        base,
        config,
        amendment406,
        sigma,
        _,
        reference_rows,
        _,
        _,
    ) = load_context(reference_path)
    accelerated_path = Path(settings["accelerated_settings"])
    accelerated = load_accelerated_settings(accelerated_path)
    split = validate_frozen_split(accelerated_path, accelerated)
    development = split[split.split == "development"].sort_values("analysis_order")
    count = int(settings["development_contexts"])
    positions = np.linspace(0, len(development) - 1, count, dtype=int)
    contexts = development.iloc[positions].reset_index(drop=True)
    if (contexts.split != "development").any():
        raise RuntimeError("A non-development context entered the generator audit.")

    artifacts = load_artifacts(config, base_path)
    observations = pd.read_csv(
        Path(amendment406["observation_table"]["output"]),
        usecols=required_columns(list(base["emulator"]["targets"])),
    )
    rng = np.random.default_rng(int(settings["seed"]))
    comparisons = []
    retained = None
    for context in contexts.itertuples(index=False):
        observed = observations.iloc[int(context.row_index)]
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
        unit = rng.uniform(
            1e-5,
            1.0 - 1e-5,
            size=(int(settings["prior_draws_per_context"]), target.ndim),
        )
        theta = target.prior_transform(unit)
        model_batch, covariance_batch = batch_model_and_covariance(posterior, theta)
        model_scalar = np.asarray([posterior.model_fluxes(value) for value in theta])
        covariance_scalar = np.asarray(
            [
                posterior._nominal_covariance(value, model)
                for value, model in zip(theta, model_scalar)
            ]
        )
        model_absolute, model_relative = scaled_difference(model_batch, model_scalar)
        covariance_absolute, covariance_relative = scaled_difference(
            covariance_batch, covariance_scalar
        )
        comparisons.append(
            {
                "analysis_order": int(context.analysis_order),
                "row_index": int(context.row_index),
                "likelihood_dimensions": int(model_batch.shape[1]),
                "prior_draws": len(theta),
                "model_maximum_absolute_difference": model_absolute,
                "model_maximum_relative_difference": model_relative,
                "covariance_maximum_absolute_difference": covariance_absolute,
                "covariance_maximum_relative_difference": covariance_relative,
            }
        )
        if retained is None:
            retained = (model_batch[0], covariance_batch[0])

    mean, covariance = retained
    draws = rng.multivariate_normal(
        mean, covariance, size=int(settings["moment_audit_draws"])
    )
    lower = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(lower, (draws - mean).T).T
    whitened_mean_norm = float(np.linalg.norm(np.mean(whitened, axis=0)))
    empirical_covariance = np.cov(draws, rowvar=False, ddof=1)
    relative_frobenius = float(
        np.linalg.norm(empirical_covariance - covariance, ord="fro")
        / np.linalg.norm(covariance, ord="fro")
    )
    maxima = {
        key: max(item[key] for item in comparisons)
        for key in (
            "model_maximum_absolute_difference",
            "model_maximum_relative_difference",
            "covariance_maximum_absolute_difference",
            "covariance_maximum_relative_difference",
        )
    }
    tolerance = settings["tolerances"]
    diagnostics = {
        "model_absolute": maxima["model_maximum_absolute_difference"]
        <= float(tolerance["maximum_model_absolute_difference"]),
        "model_relative": maxima["model_maximum_relative_difference"]
        <= float(tolerance["maximum_model_relative_difference"]),
        "covariance_absolute": maxima["covariance_maximum_absolute_difference"]
        <= float(tolerance["maximum_covariance_absolute_difference"]),
        "covariance_relative": maxima["covariance_maximum_relative_difference"]
        <= float(tolerance["maximum_covariance_relative_difference"]),
    }
    comparison_rule = str(settings.get("comparison_rule", "absolute_and_relative"))
    if comparison_rule == "absolute_or_relative":
        model_equivalence = diagnostics["model_absolute"] or diagnostics["model_relative"]
        covariance_equivalence = (
            diagnostics["covariance_absolute"] or diagnostics["covariance_relative"]
        )
    elif comparison_rule == "absolute_and_relative":
        model_equivalence = diagnostics["model_absolute"] and diagnostics["model_relative"]
        covariance_equivalence = (
            diagnostics["covariance_absolute"] and diagnostics["covariance_relative"]
        )
    else:
        raise ValueError(f"Unknown numerical comparison rule {comparison_rule!r}.")
    gates = {
        "model_numerical_equivalence": model_equivalence,
        "covariance_numerical_equivalence": covariance_equivalence,
        "sample_mean": whitened_mean_norm
        <= float(tolerance["maximum_whitened_sample_mean_norm"]),
        "sample_covariance": relative_frobenius
        <= float(tolerance["maximum_relative_covariance_frobenius_error"]),
    }
    passed = bool(all(gates.values()))
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "generator_equivalence_audit_complete",
        "development_contexts": len(comparisons),
        "comparisons": comparisons,
        "maxima": maxima,
        "moment_audit": {
            "draws": len(draws),
            "whitened_sample_mean_norm": whitened_mean_norm,
            "relative_covariance_frobenius_error": relative_frobenius,
        },
        "comparison_rule": comparison_rule,
        "absolute_and_relative_diagnostics": diagnostics,
        "gates": gates,
        "generator_audit_passed": passed,
        "final_holdout_targets_read": False,
        "large_training_bank_authorized": passed,
        "full_catalog_authorized": False,
        "provenance": {
            "settings_sha256": file_sha256(config_path),
            "reference_settings_sha256": file_sha256(reference_path),
            "accelerated_settings_sha256": file_sha256(accelerated_path),
            "split_sha256": file_sha256(split_path(accelerated)),
            "runner_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(
        result,
        root / str(settings.get("output_filename", "generator_equivalence_audit_v415.json")),
    )
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/sbi_generator_audit_v415.yaml")
    args = parser.parse_args()
    audit(Path(args.config))


if __name__ == "__main__":
    main()
