"""Candidate v4 observation model built on the frozen v3 emulator.

Nothing in this module authorizes scientific use.  It exists so the
preregistered Gaussian and variance-matched Student-t candidates can be
screened and then subjected to the full synthetic validation stack.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import (
    Artifacts,
    FluxArtifacts,
    FluxPosterior,
    HB_WAVELENGTH,
    extinction_k,
    lognormal_flux_covariance,
    parameter_bounds,
)


@dataclass
class FluxObservationV40:
    targets: list[str]
    groups: list[list[int]]
    member_indices: np.ndarray
    projection: np.ndarray
    fluxes: np.ndarray
    covariance: np.ndarray
    wavelengths: np.ndarray
    k_lambda: np.ndarray
    log_amplitude_bounds: tuple[float, float]
    error_scales: np.ndarray
    diagnostic_targets: list[str]
    diagnostic_indices: np.ndarray
    diagnostic_fluxes: np.ndarray
    diagnostic_variances: np.ndarray
    diagnostic_wavelengths: np.ndarray
    diagnostic_k_lambda: np.ndarray


def candidate_config(base: dict, amendment: dict, candidate: str) -> dict:
    if candidate not in amendment["candidates"]:
        raise KeyError(candidate)
    config = deepcopy(base)
    common = amendment["common_amendments"]
    scales = config["inference"]["formal_error_scale_by_line"]
    scales.update(
        {key: float(value) for key, value in common["formal_error_scale_overrides"].items()}
    )
    config["inference"]["calibration_log_wavelength_tilt_sigma"] = float(
        common["calibration_log_wavelength_tilt_sigma"]
    )
    selected = amendment["candidates"][candidate]
    config["inference"]["likelihood_family"] = selected["likelihood_family"]
    if selected["likelihood_family"] == "student_t":
        config["inference"]["student_t_degrees_of_freedom"] = float(
            selected["degrees_of_freedom"]
        )
        config["inference"]["student_t_covariance_parameterization"] = selected[
            "covariance_parameterization"
        ]
    config["inference"]["diagnostic_only_lines"] = list(
        common["diagnostic_only_lines"]
    )
    config["inference"]["combined_likelihood_lines"] = deepcopy(
        common["combined_likelihood_lines"]
    )
    return config


def projection_matrix(groups: list[list[int]], members: list[int]) -> np.ndarray:
    position = {value: index for index, value in enumerate(members)}
    matrix = np.zeros((len(groups), len(members)), dtype=float)
    for row, group in enumerate(groups):
        for member in group:
            matrix[row, position[member]] += 1.0
    return matrix


def build_flux_observation_v40(
    row,
    artifacts: Artifacts,
    minimum_lines: int,
    config: dict,
) -> FluxObservationV40:
    scales = config["inference"]["formal_error_scale_by_line"]
    diagnostics = set(config["inference"].get("diagnostic_only_lines", []))
    combined = config["inference"].get("combined_likelihood_lines", {})
    consumed: set[str] = set()
    targets: list[str] = []
    groups: list[list[int]] = []
    fluxes: list[float] = []
    variances: list[float] = []
    wavelengths: list[float] = []
    error_scales: list[float] = []
    floor = float(config["inference"].get("calibration_fractional_floor", 0.0))

    hb = float(row["Hb_flux"])
    hb_error = float(row["Hb_err"])
    hb_scale = float(scales["Hb"])
    if not np.isfinite(hb) or not np.isfinite(hb_error) or hb_error <= 0 or hb <= 0:
        raise ValueError("Hbeta must be finite and positive after the v4 correction.")
    hb_scaled_error = hb_scale * hb_error
    hb_variance = hb_scaled_error**2 + (
        floor * max(abs(hb), hb_scaled_error)
    ) ** 2

    for output_name, settings in combined.items():
        member_names = list(settings["members"])
        if any(name in diagnostics for name in member_names):
            raise ValueError("A diagnostic-only line cannot enter a combined constraint.")
        values, raw_errors, indices = [], [], []
        usable = True
        for name in member_names:
            flux_column, error_column, _ = TARGET_OBSERVATIONS[name]
            value, error = float(row[flux_column]), float(row[error_column])
            usable &= np.isfinite(value) and np.isfinite(error) and error > 0
            values.append(value)
            raw_errors.append(error)
            indices.append(artifacts.targets.index(name))
        if usable:
            value = float(np.sum(values))
            raw_error = float(np.hypot.reduce(raw_errors))
            scale = float(settings["formal_error_scale"])
            scaled_error = scale * raw_error
            targets.append(output_name)
            groups.append(indices)
            fluxes.append(value)
            variances.append(
                scaled_error**2 + (floor * max(abs(value), scaled_error)) ** 2
            )
            wavelengths.append(float(settings["wavelength_angstrom"]))
            error_scales.append(scale)
        elif bool(settings.get("require_all_members", True)):
            pass
        consumed.update(member_names)

    diagnostic_targets, diagnostic_indices = [], []
    diagnostic_fluxes, diagnostic_variances, diagnostic_wavelengths = [], [], []
    for index, name in enumerate(artifacts.targets):
        flux_column, error_column, wavelength = TARGET_OBSERVATIONS[name]
        value, raw_error = float(row[flux_column]), float(row[error_column])
        if not np.isfinite(value) or not np.isfinite(raw_error) or raw_error <= 0:
            continue
        scale = float(scales[name])
        scaled_error = scale * raw_error
        variance = scaled_error**2 + (floor * max(abs(value), scaled_error)) ** 2
        if name in diagnostics:
            diagnostic_targets.append(name)
            diagnostic_indices.append(index)
            diagnostic_fluxes.append(value)
            diagnostic_variances.append(variance)
            diagnostic_wavelengths.append(wavelength)
        elif name not in consumed:
            targets.append(name)
            groups.append([index])
            fluxes.append(value)
            variances.append(variance)
            wavelengths.append(wavelength)
            error_scales.append(scale)

    if 1 + len(targets) < minimum_lines:
        raise ValueError(
            f"Only {1 + len(targets)} v4 likelihood fluxes; minimum is {minimum_lines}."
        )
    members = sorted({member for group in groups for member in group})
    projection = projection_matrix(groups, members)
    flux_array = np.asarray([hb, *fluxes], dtype=float)
    covariance = np.diag(np.asarray([hb_variance, *variances], dtype=float))
    wavelength_array = np.asarray([HB_WAVELENGTH, *wavelengths], dtype=float)
    relative = config["inference"].get("log_amplitude_relative_bounds", [-2.0, 4.0])
    center = np.log10(hb)
    diagnostic_wavelength_array = np.asarray(diagnostic_wavelengths, dtype=float)
    return FluxObservationV40(
        targets=targets,
        groups=groups,
        member_indices=np.asarray(members, dtype=int),
        projection=projection,
        fluxes=flux_array,
        covariance=covariance,
        wavelengths=wavelength_array,
        k_lambda=extinction_k(wavelength_array, config),
        log_amplitude_bounds=(center + float(relative[0]), center + float(relative[1])),
        error_scales=np.asarray([hb_scale, *error_scales], dtype=float),
        diagnostic_targets=diagnostic_targets,
        diagnostic_indices=np.asarray(diagnostic_indices, dtype=int),
        diagnostic_fluxes=np.asarray(diagnostic_fluxes, dtype=float),
        diagnostic_variances=np.asarray(diagnostic_variances, dtype=float),
        diagnostic_wavelengths=diagnostic_wavelength_array,
        diagnostic_k_lambda=(
            extinction_k(diagnostic_wavelength_array, config)
            if len(diagnostic_wavelength_array)
            else np.empty(0, dtype=float)
        ),
    )


class FluxPosteriorV40(FluxPosterior):
    def __init__(
        self,
        observation: FluxObservationV40,
        artifacts: FluxArtifacts | Artifacts,
        config: dict,
    ):
        self.observation = observation
        self.artifacts = artifacts
        self.config = config
        self.bounds = parameter_bounds(config, artifacts.features, observation)

    def _individual_covariance_dex(self, physical: np.ndarray, indices: np.ndarray) -> np.ndarray:
        global_covariance = self.artifacts.residual_covariance[np.ix_(indices, indices)]
        structural = getattr(self.artifacts, "structural_covariance", None)
        structural_covariance = (
            structural[np.ix_(indices, indices)]
            if structural is not None
            else np.zeros_like(global_covariance)
        )
        tree = getattr(self.artifacts, "local_feature_tree", None)
        covariances = getattr(self.artifacts, "local_covariances", None)
        if tree is None or covariances is None:
            return global_covariance + structural_covariance
        scaler = self.artifacts.x_scaler
        scaled = (
            (physical - scaler.mean_) / scaler.scale_
            if hasattr(scaler, "mean_")
            else scaler.transform(physical.reshape(1, -1))[0]
        )
        nearest = int(tree.query(scaled, k=1)[1])
        local = covariances[nearest][np.ix_(indices, indices)]
        shrinkage = float(self.artifacts.local_covariance_global_shrinkage)
        covariance = (
            (1.0 - shrinkage) * local
            + shrinkage * global_covariance
            + structural_covariance
        )
        covariance = (covariance + covariance.T) / 2.0
        scale = max(float(np.trace(covariance) / len(covariance)), 1e-10)
        return covariance + np.eye(len(covariance)) * scale * 1e-6

    def _individual_model_fluxes(
        self, theta: np.ndarray, indices: np.ndarray
    ) -> np.ndarray:
        physical_count = len(self.artifacts.features)
        predicted_log = self.predict_log_ratios(theta[:physical_count])
        ratios = 10.0 ** predicted_log[indices]
        wavelengths = np.asarray(
            [TARGET_OBSERVATIONS[self.artifacts.targets[index]][2] for index in indices],
            dtype=float,
        )
        attenuation = 10.0 ** (
            -0.4 * float(theta[-2]) * extinction_k(wavelengths, self.config)
        )
        return 10.0 ** float(theta[-1]) * ratios * attenuation

    def model_fluxes(self, theta: np.ndarray) -> np.ndarray:
        individual = self._individual_model_fluxes(
            theta, self.observation.member_indices
        )
        grouped = self.observation.projection @ individual
        hb = 10.0 ** float(theta[-1]) * 10.0 ** (
            -0.4 * float(theta[-2]) * self.observation.k_lambda[0]
        )
        return np.concatenate(([hb], grouped))

    def model_covariance(self, model: np.ndarray, physical: np.ndarray) -> np.ndarray:
        indices = self.observation.member_indices
        individual_fluxes = self._individual_model_fluxes(
            np.concatenate((physical, [0.0, 0.0])), indices
        )
        # Replace the placeholder attenuation/amplitude values above with the
        # individual fluxes implied by the already computed grouped model.  The
        # exact values are reconstructed by evaluating the current theta in
        # ``_nominal_covariance``; this method is retained only for API safety.
        raise RuntimeError("Use _nominal_covariance(theta) for v4 likelihood evaluation.")

    def _nominal_covariance(self, theta: np.ndarray, model: np.ndarray) -> np.ndarray:
        physical = np.asarray(theta[: len(self.artifacts.features)], dtype=float)
        individual = self._individual_model_fluxes(theta, self.observation.member_indices)
        covariance_dex = self._individual_covariance_dex(
            physical, self.observation.member_indices
        )
        individual_flux_covariance = lognormal_flux_covariance(
            individual, covariance_dex
        )
        grouped_covariance = (
            self.observation.projection
            @ individual_flux_covariance
            @ self.observation.projection.T
        )
        covariance = self.observation.covariance.copy()
        covariance[1:, 1:] += grouped_covariance
        tilt_sigma = float(
            self.config["inference"].get(
                "calibration_log_wavelength_tilt_sigma", 0.0
            )
        )
        if tilt_sigma > 0:
            x = np.log(self.observation.wavelengths / HB_WAVELENGTH)
            covariance += np.outer(model, model) * np.expm1(
                tilt_sigma**2 * np.outer(x, x)
            )
        scale = max(float(np.median(np.diag(covariance))), np.finfo(float).tiny)
        return covariance + np.eye(len(covariance)) * scale * 1e-12

    def likelihood_terms(self, theta: np.ndarray) -> tuple[float, float, int]:
        model = self.model_fluxes(theta)
        covariance = self._nominal_covariance(theta, model)
        if self.config["inference"].get("likelihood_family") == "student_t":
            parameterization = self.config["inference"].get(
                "student_t_covariance_parameterization"
            )
            if parameterization != "preserve_configured_variance":
                raise ValueError("The v4 Student-t covariance convention is not declared.")
            nu = float(self.config["inference"]["student_t_degrees_of_freedom"])
            covariance = covariance * ((nu - 2.0) / nu)
        residual = self.observation.fluxes - model
        factor, lower = cho_factor(covariance, lower=True, check_finite=False)
        quadratic = float(
            residual @ cho_solve((factor, lower), residual, check_finite=False)
        )
        logdet = 2.0 * float(np.log(np.diag(factor)).sum())
        return quadratic, logdet, len(residual)

    def posterior_predictive_residuals(
        self, theta: np.ndarray
    ) -> tuple[list[str], np.ndarray]:
        model = self.model_fluxes(theta)
        nominal = self._nominal_covariance(theta, model)
        residuals = (self.observation.fluxes - model) / np.sqrt(np.diag(nominal))
        names = ["Hb", *self.observation.targets]
        if not len(self.observation.diagnostic_indices):
            return names, residuals
        diagnostic_model = self._individual_model_fluxes(
            theta, self.observation.diagnostic_indices
        )
        physical = np.asarray(theta[: len(self.artifacts.features)], dtype=float)
        diagnostic_dex = self._individual_covariance_dex(
            physical, self.observation.diagnostic_indices
        )
        diagnostic_model_covariance = lognormal_flux_covariance(
            diagnostic_model, diagnostic_dex
        )
        diagnostic_variance = (
            self.observation.diagnostic_variances
            + np.diag(diagnostic_model_covariance)
        )
        tilt_sigma = float(
            self.config["inference"].get(
                "calibration_log_wavelength_tilt_sigma", 0.0
            )
        )
        if tilt_sigma > 0:
            x = np.log(self.observation.diagnostic_wavelengths / HB_WAVELENGTH)
            diagnostic_variance += diagnostic_model**2 * np.expm1(
                tilt_sigma**2 * x**2
            )
        diagnostic_residuals = (
            self.observation.diagnostic_fluxes - diagnostic_model
        ) / np.sqrt(diagnostic_variance)
        return (
            names + self.observation.diagnostic_targets,
            np.concatenate((residuals, diagnostic_residuals)),
        )


def load_v40_amendment(
    path: Path = Path("config/likelihood_v40.yaml"),
) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


__all__ = [
    "FluxObservationV40",
    "FluxPosteriorV40",
    "build_flux_observation_v40",
    "candidate_config",
    "load_v40_amendment",
    "projection_matrix",
]
