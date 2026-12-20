"""Vectorized, memory-stable sampler for post-SBC validation and survey gates.

The scalar posterior remains authoritative for MAP optimization and posterior
predictive calculations.  During ``emcee`` sampling only, this module evaluates
all walkers in one numerically equivalent NumPy batch.  This removes Python
call overhead without changing the statistical model, random seeds, proposal
kernel, stopping rule, or saved posterior construction.
"""

from __future__ import annotations

import emcee
import numpy as np
from scipy.special import gammaln

import inference_v3
from inference_sampler_v33 import PreallocatedBackend


class VectorizedFluxPosterior(inference_v3.FluxPosterior):
    """The frozen flux posterior with a batched ``__call__`` implementation."""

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
            y_scaler = self.artifacts.y_scaler
            return predicted_scaled * y_scaler.scale_ + y_scaler.mean_

        scaled = scaler.transform(physical)
        predicted_scaled = np.mean(
            [model.predict(scaled) for model in models], axis=0
        )
        return self.artifacts.y_scaler.inverse_transform(predicted_scaled)

    def _residual_covariance_batch(self, physical: np.ndarray) -> np.ndarray:
        count = len(physical)
        tree = getattr(self.artifacts, "local_feature_tree", None)
        covariances = getattr(self.artifacts, "local_covariances", None)
        if tree is None or covariances is None:
            value = self.emulator_covariance + self.structural_covariance
            return np.broadcast_to(value, (count, *value.shape)).copy()

        scaler = self.artifacts.x_scaler
        scaled = (
            (physical - scaler.mean_) / scaler.scale_
            if hasattr(scaler, "mean_")
            else scaler.transform(physical)
        )
        nearest = np.asarray(tree.query(scaled, k=1)[1], dtype=int)
        local_full = np.asarray(covariances[nearest], dtype=float)
        chosen = local_full[:, self.observation.target_indices]
        chosen = chosen[:, :, self.observation.target_indices]
        shrinkage = float(self.artifacts.local_covariance_global_shrinkage)
        covariance = (
            (1.0 - shrinkage) * chosen
            + shrinkage * self.emulator_covariance[None, :, :]
            + self.structural_covariance[None, :, :]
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
        ratios = 10.0 ** predicted_log[:, self.observation.target_indices]
        intrinsic = np.concatenate(
            (np.ones((len(selected), 1), dtype=float), ratios), axis=1
        )
        attenuation = 10.0 ** (
            -0.4
            * selected[:, -2, None]
            * self.observation.k_lambda[None, :]
        )
        model = (
            10.0 ** selected[:, -1, None]
        ) * intrinsic * attenuation

        covariance_dex = self._residual_covariance_batch(physical)
        natural_log_covariance = np.log(10.0) ** 2 * covariance_dex
        line_fluxes = model[:, 1:]
        line_covariance = (
            line_fluxes[:, :, None]
            * line_fluxes[:, None, :]
            * np.expm1(natural_log_covariance)
        )
        covariance = np.broadcast_to(
            self.observation.covariance,
            (len(selected), *self.observation.covariance.shape),
        ).copy()
        covariance[:, 1:, 1:] += line_covariance

        tilt_sigma = float(
            self.config["inference"].get(
                "calibration_log_wavelength_tilt_sigma", 0.0
            )
        )
        if tilt_sigma > 0:
            x = np.log(
                self.observation.wavelengths / inference_v3.HB_WAVELENGTH
            )
            covariance += (
                model[:, :, None]
                * model[:, None, :]
                * np.expm1(tilt_sigma**2 * np.outer(x, x))[None, :, :]
            )
        diagonal = np.diagonal(covariance, axis1=1, axis2=2)
        scale = np.maximum(
            np.median(diagonal, axis=1), np.finfo(float).tiny
        )
        covariance += (
            np.eye(covariance.shape[1])[None, :, :]
            * scale[:, None, None]
            * 1e-12
        )

        residual = self.observation.fluxes[None, :] - model
        try:
            lower = np.linalg.cholesky(covariance)
            whitened = np.linalg.solve(lower, residual[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            # Preserve the scalar implementation's fail-closed behavior on an
            # isolated non-positive-definite proposal without rejecting the
            # other walkers in the batch.
            indices = np.flatnonzero(valid)
            for output_index, proposal in zip(indices, selected):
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
        parameter_names = self.artifacts.features + [
            "ebv",
            "log_flux_scale",
        ]
        for name, settings in sensitivity.items():
            index = parameter_names.index(name)
            prior -= 0.5 * (
                (selected[:, index] - float(settings["mean"]))
                / float(settings["sigma"])
            ) ** 2

        likelihood = self.config["inference"].get(
            "likelihood_family", "gaussian"
        )
        line_count = model.shape[1]
        if likelihood == "gaussian":
            loglike = -0.5 * (
                quadratic + logdet + line_count * np.log(2.0 * np.pi)
            )
        elif likelihood == "student_t":
            nu = float(
                self.config["inference"].get(
                    "student_t_degrees_of_freedom", 5.0
                )
            )
            if nu <= 2:
                raise ValueError("Student-t degrees of freedom must exceed two.")
            loglike = (
                gammaln(0.5 * (nu + line_count))
                - gammaln(0.5 * nu)
                - 0.5 * (logdet + line_count * np.log(nu * np.pi))
                - 0.5
                * (nu + line_count)
                * np.log1p(quadratic / nu)
            )
        else:
            raise ValueError(f"Unsupported likelihood family {likelihood!r}.")
        values[valid] = prior + loglike
        return values

    def __call__(self, theta: np.ndarray):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return super().__call__(theta)
        if theta.ndim != 2 or theta.shape[1] != len(self.bounds):
            raise ValueError("Posterior batch has an invalid shape.")
        return self._evaluate_batch(theta)


def one_ensemble_vectorized(posterior, start, config, seed):
    """v3.3 sampler with vectorized walker likelihood evaluation."""

    settings = config["inference"]["sampler"]
    walkers = int(settings["walkers"])
    ndim = len(start)
    if walkers < 2 * ndim:
        raise ValueError("emcee needs at least twice as many walkers as dimensions.")
    rng = np.random.default_rng(seed)
    span = posterior.bounds[:, 1] - posterior.bounds[:, 0]
    initial = []
    attempts = 0
    while len(initial) < walkers and attempts < walkers * 1000:
        proposal = np.clip(
            start + rng.normal(0, 0.015 * span),
            posterior.bounds[:, 0] + 1e-8 * span,
            posterior.bounds[:, 1] - 1e-8 * span,
        )
        if np.isfinite(posterior.log_prior(proposal)):
            initial.append(proposal)
        attempts += 1
    if len(initial) != walkers:
        raise RuntimeError(
            "Could not initialize all walkers inside physical BPASS support."
        )

    interval = int(settings["check_interval_steps"])
    minimum_steps = int(settings["minimum_steps"])
    maximum_steps = int(settings["maximum_steps"])
    backend = PreallocatedBackend(maximum_steps)
    sampler = emcee.EnsembleSampler(
        walkers,
        ndim,
        posterior,
        backend=backend,
        vectorize=True,
    )
    sampler.random_state = np.random.RandomState(seed).get_state()
    state, total, converged = np.asarray(initial), 0, False
    tau = np.full(ndim, np.nan)
    while total < maximum_steps:
        count = min(interval, maximum_steps - total)
        state = sampler.run_mcmc(state, count, progress=False)
        total += count
        if total < minimum_steps:
            continue
        try:
            tau = sampler.get_autocorr_time(tol=0)
        except emcee.autocorr.AutocorrError:
            continue
        burn = int(
            np.ceil(float(settings["burn_in_tau_multiplier"]) * np.max(tau))
        )
        postburn = total - burn
        multiples_ok = np.all(
            postburn
            >= float(settings["minimum_postburn_tau_multiples"]) * tau
        )
        ess = walkers * postburn / tau
        if multiples_ok and np.all(
            ess >= float(settings["minimum_ess_per_parameter"])
        ):
            converged = True
            break

    acceptance = float(np.mean(sampler.acceptance_fraction))
    if np.isfinite(tau).all():
        burn = min(
            int(
                np.ceil(
                    float(settings["burn_in_tau_multiplier"])
                    * np.max(tau)
                )
            ),
            max(total - 1, 0),
        )
        ess = walkers * max(total - burn, 0) / tau
    else:
        burn, ess = max(total // 2, 0), np.full(ndim, np.nan)
    flat = sampler.get_chain(discard=burn, flat=True)
    postburn_chain = sampler.get_chain(discard=burn, flat=False)
    acceptance_ok = (
        float(settings["minimum_acceptance_fraction"])
        <= acceptance
        <= float(settings["maximum_acceptance_fraction"])
    )
    diagnostics = {
        "steps": total,
        "burn_in": burn,
        "tau": tau.tolist(),
        "ess": ess.tolist(),
        "acceptance_fraction": acceptance,
        "iat_ess_converged": converged,
        "acceptance_passed": acceptance_ok,
        "ensemble_passed": bool(converged and acceptance_ok and len(flat) > 0),
        "backend": "preallocated_vectorized_v34",
        "backend_capacity_steps": maximum_steps,
        "walker_evaluation": "single_numpy_batch",
    }
    return flat, postburn_chain, diagnostics


__all__ = ["VectorizedFluxPosterior", "one_ensemble_vectorized"]
