"""Vectorized v4.0.7/v4.0.8 DIG-mixture posteriors for exact pilots."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import HB_WAVELENGTH, extinction_k
from inference_sampler_v40 import VectorizedFluxPosteriorV40
from inference_v407 import FluxPosteriorV407
from inference_v408 import FluxPosteriorV408


class _VectorizedDIGMixin:
    _predict_log_ratios_batch = VectorizedFluxPosteriorV40._predict_log_ratios_batch
    _individual_covariance_dex_batch = (
        VectorizedFluxPosteriorV40._individual_covariance_dex_batch
    )

    def _dig_physical_batch(self, physical: np.ndarray) -> np.ndarray:
        value = np.asarray(physical, dtype=float).copy()
        names = self.artifacts.features
        logu = names.index("logU")
        density = names.index("lognH")
        age = names.index("source_logAgeYr")
        bounds = self.bounds[: len(names)]
        value[:, logu] = np.clip(
            value[:, logu] + float(self.dig_transform["logU_offset_dex"]),
            bounds[logu, 0],
            bounds[logu, 1],
        )
        value[:, density] = float(self.dig_transform["lognH"])
        value[:, age] = np.clip(
            value[:, age]
            + float(self.dig_transform["source_logAgeYr_offset_dex"]),
            bounds[age, 0],
            bounds[age, 1],
        )
        return value

    def _evaluate_batch(self, theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        values = np.full(len(theta), -np.inf, dtype=float)
        finite = np.isfinite(theta).all(axis=1)
        inside = np.all(theta >= self.bounds[:, 0], axis=1) & np.all(
            theta <= self.bounds[:, 1], axis=1
        )
        valid = finite & inside
        if not np.any(valid):
            return values

        selected = theta[valid]
        feature_count = len(self.artifacts.features)
        physical = selected[:, :feature_count]
        hii_log = self._predict_log_ratios_batch(physical)
        dig_log = self._predict_log_ratios_batch(
            self._dig_physical_batch(physical)
        )
        indices = self.observation.member_indices
        fraction = selected[:, self.fdig_index, None]
        ratios = (
            (1.0 - fraction) * 10.0 ** hii_log[:, indices]
            + fraction * 10.0 ** dig_log[:, indices]
        )
        if hasattr(self, "sii_parameter_index"):
            sii_positions = np.asarray(
                [int(index) in self.sii_target_indices for index in indices],
                dtype=bool,
            )
            ratios[:, sii_positions] *= 10.0 ** selected[
                :, self.sii_parameter_index, None
            ]

        wavelengths = np.asarray(
            [
                TARGET_OBSERVATIONS[self.artifacts.targets[index]][2]
                for index in indices
            ],
            dtype=float,
        )
        member_k = extinction_k(wavelengths, self.config)
        individual = (
            10.0 ** selected[:, -1, None]
            * ratios
            * 10.0 ** (-0.4 * selected[:, -2, None] * member_k[None, :])
        )
        grouped = individual @ self.observation.projection.T
        hb = 10.0 ** selected[:, -1] * 10.0 ** (
            -0.4 * selected[:, -2] * self.observation.k_lambda[0]
        )
        model = np.column_stack((hb, grouped))

        # This deliberately reproduces the MAP-screen approximation: mixture
        # uncertainty uses the covariance at the primary HII coordinate.
        covariance_dex = self._individual_covariance_dex_batch(physical)
        individual_covariance = (
            individual[:, :, None]
            * individual[:, None, :]
            * np.expm1(np.log(10.0) ** 2 * covariance_dex)
        )
        projection = self.observation.projection
        grouped_covariance = np.einsum(
            "gm,bmn,hn->bgh",
            projection,
            individual_covariance,
            projection,
            optimize=True,
        )
        covariance = np.broadcast_to(
            self.observation.covariance,
            (len(selected), *self.observation.covariance.shape),
        ).copy()
        covariance[:, 1:, 1:] += grouped_covariance
        tilt_sigma = float(
            self.config["inference"].get(
                "calibration_log_wavelength_tilt_sigma", 0.0
            )
        )
        if tilt_sigma > 0:
            x = np.log(self.observation.wavelengths / HB_WAVELENGTH)
            covariance += (
                model[:, :, None]
                * model[:, None, :]
                * np.expm1(tilt_sigma**2 * np.outer(x, x))[None, :, :]
            )
        diagonal = np.diagonal(covariance, axis1=1, axis2=2)
        ridge_scale = np.maximum(
            np.median(diagonal, axis=1), np.finfo(float).tiny
        )
        covariance += (
            np.eye(covariance.shape[1])[None, :, :]
            * ridge_scale[:, None, None]
            * 1e-12
        )

        family = self.config["inference"].get("likelihood_family", "gaussian")
        if family == "student_t":
            parameterization = self.config["inference"].get(
                "student_t_covariance_parameterization"
            )
            if parameterization != "preserve_configured_variance":
                raise ValueError(
                    "The v4 Student-t covariance convention is not declared."
                )
            nu = float(self.config["inference"]["student_t_degrees_of_freedom"])
            covariance *= (nu - 2.0) / nu

        residual = self.observation.fluxes[None, :] - model
        try:
            lower = np.linalg.cholesky(covariance)
            whitened = np.linalg.solve(lower, residual[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            valid_indices = np.flatnonzero(valid)
            for output_index, proposal in zip(valid_indices, selected):
                values[output_index] = super().__call__(proposal)
            return values
        quadratic = np.sum(whitened**2, axis=1)
        logdet = 2.0 * np.log(
            np.diagonal(lower, axis1=1, axis2=2)
        ).sum(axis=1)

        ebv_sigma = float(self.config["inference"]["ebv_halfnormal_sigma"])
        prior = -0.5 * (selected[:, -2] / ebv_sigma) ** 2
        prior -= 0.5 * (
            selected[:, self.fdig_index] / self.fdig_sigma
        ) ** 2
        if hasattr(self, "sii_parameter_index"):
            sii_mean = float(self.sii_settings.get("prior_mean_dex", 0.0))
            prior -= 0.5 * (
                (selected[:, self.sii_parameter_index] - sii_mean)
                / self.sii_sigma_dex
            ) ** 2
        sensitivity = self.config["inference"].get(
            "prior_sensitivity_normal", {}
        )
        for name, settings in sensitivity.items():
            index = self.parameter_names.index(name)
            prior -= 0.5 * (
                (selected[:, index] - float(settings["mean"]))
                / float(settings["sigma"])
            ) ** 2

        count = model.shape[1]
        if family == "gaussian":
            loglike = -0.5 * (
                quadratic + logdet + count * np.log(2.0 * np.pi)
            )
        elif family == "student_t":
            if nu <= 2:
                raise ValueError("Student-t degrees of freedom must exceed two.")
            loglike = (
                gammaln(0.5 * (nu + count))
                - gammaln(0.5 * nu)
                - 0.5 * (logdet + count * np.log(nu * np.pi))
                - 0.5 * (nu + count) * np.log1p(quadratic / nu)
            )
        else:
            raise ValueError(f"Unsupported likelihood family {family!r}.")
        values[valid] = prior + loglike
        return values

    def __call__(self, theta: np.ndarray):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return super().__call__(theta)
        if theta.ndim != 2 or theta.shape[1] != len(self.bounds):
            raise ValueError("Posterior batch has an invalid shape.")
        return self._evaluate_batch(theta)


class VectorizedFluxPosteriorV407(_VectorizedDIGMixin, FluxPosteriorV407):
    pass


class VectorizedFluxPosteriorV408(_VectorizedDIGMixin, FluxPosteriorV408):
    pass


__all__ = ["VectorizedFluxPosteriorV407", "VectorizedFluxPosteriorV408"]

