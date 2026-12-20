"""Vectorized likelihood and audited ensemble kernels for IonRad v4 candidates.

The scalar :class:`inference_v40.FluxPosteriorV40` remains authoritative.  This
module changes only how a batch of walker positions is evaluated; projection
of the [O II] doublet, model covariance, wavelength tilt, priors, and the
variance-matched Student-t convention are kept algebraically identical.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import HB_WAVELENGTH, extinction_k
from inference_v40 import FluxPosteriorV40


class VectorizedFluxPosteriorV40(FluxPosteriorV40):
    def _predict_log_ratios_batch(self, physical: np.ndarray) -> np.ndarray:
        models = (
            self.artifacts.model
            if isinstance(self.artifacts.model, (list, tuple))
            else [self.artifacts.model]
        )
        scaler = self.artifacts.x_scaler
        if (
            hasattr(scaler, "mean_")
            and hasattr(scaler, "scale_")
            and all(hasattr(model, "coefs_") for model in models)
        ):
            scaled = (physical - scaler.mean_) / scaler.scale_
            predictions = []
            for model in models:
                activation = scaled
                for weights, intercept in zip(
                    model.coefs_[:-1], model.intercepts_[:-1]
                ):
                    activation = np.maximum(
                        activation @ weights + intercept, 0.0
                    )
                predictions.append(
                    activation @ model.coefs_[-1] + model.intercepts_[-1]
                )
            predicted_scaled = np.mean(predictions, axis=0)
            return (
                predicted_scaled * self.artifacts.y_scaler.scale_
                + self.artifacts.y_scaler.mean_
            )
        scaled = scaler.transform(physical)
        predicted_scaled = np.mean(
            [model.predict(scaled) for model in models], axis=0
        )
        return self.artifacts.y_scaler.inverse_transform(predicted_scaled)

    def _individual_covariance_dex_batch(
        self, physical: np.ndarray
    ) -> np.ndarray:
        indices = self.observation.member_indices
        global_covariance = self.artifacts.residual_covariance[
            np.ix_(indices, indices)
        ]
        structural = getattr(self.artifacts, "structural_covariance", None)
        structural_covariance = (
            structural[np.ix_(indices, indices)]
            if structural is not None
            else np.zeros_like(global_covariance)
        )
        tree = getattr(self.artifacts, "local_feature_tree", None)
        covariances = getattr(self.artifacts, "local_covariances", None)
        if tree is None or covariances is None:
            value = global_covariance + structural_covariance
            return np.broadcast_to(
                value, (len(physical), *value.shape)
            ).copy()
        scaler = self.artifacts.x_scaler
        scaled = (
            (physical - scaler.mean_) / scaler.scale_
            if hasattr(scaler, "mean_")
            else scaler.transform(physical)
        )
        nearest = np.asarray(tree.query(scaled, k=1)[1], dtype=int)
        local_full = np.asarray(covariances[nearest], dtype=float)
        local = local_full[:, indices][:, :, indices]
        shrinkage = float(self.artifacts.local_covariance_global_shrinkage)
        covariance = (
            (1.0 - shrinkage) * local
            + shrinkage * global_covariance[None, :, :]
            + structural_covariance[None, :, :]
        )
        covariance = (covariance + np.swapaxes(covariance, 1, 2)) / 2.0
        scale = np.maximum(
            np.trace(covariance, axis1=1, axis2=2) / covariance.shape[1],
            1e-10,
        )
        covariance += (
            np.eye(covariance.shape[1])[None, :, :]
            * scale[:, None, None]
            * 1e-6
        )
        return covariance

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
        predicted_log = self._predict_log_ratios_batch(physical)
        indices = self.observation.member_indices
        ratios = 10.0 ** predicted_log[:, indices]
        member_wavelengths = np.asarray(
            [
                TARGET_OBSERVATIONS[self.artifacts.targets[index]][2]
                for index in indices
            ],
            dtype=float,
        )
        # Use the same configured extinction curve as the scalar posterior.
        member_k = extinction_k(member_wavelengths, self.config)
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

        covariance_dex = self._individual_covariance_dex_batch(physical)
        natural_log_covariance = np.log(10.0) ** 2 * covariance_dex
        individual_covariance = (
            individual[:, :, None]
            * individual[:, None, :]
            * np.expm1(natural_log_covariance)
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
                raise ValueError("The v4 Student-t covariance convention is not declared.")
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
        sensitivity = self.config["inference"].get(
            "prior_sensitivity_normal", {}
        )
        parameter_names = self.artifacts.features + ["ebv", "log_flux_scale"]
        for name, settings in sensitivity.items():
            index = parameter_names.index(name)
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


__all__ = ["VectorizedFluxPosteriorV40"]
