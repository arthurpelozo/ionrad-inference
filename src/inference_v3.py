"""Flux-space, publication-gated likelihood for the IonRad scientific rerun.

The Cloudy emulator predicts intrinsic line/Hbeta ratios.  The statistical
model compares those predictions to the measured line *fluxes*, including
negative weak-line measurements, through a positive nuisance normalization.
This avoids treating ratios with a noisy random denominator as Gaussian data.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import joblib
import emcee
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import erf, gammaln
from scipy.spatial import cKDTree

from inference_v2 import (
    TARGET_OBSERVATIONS,
    ccm89_k,
)
from provenance_v3 import file_sha256, verify_manifest
from production_grid_v2 import sha256_file
from source_hardness_v3 import HardnessInterpolator


HB_WAVELENGTH = 4861.32


def lognormal_flux_covariance(model_line_fluxes: np.ndarray, covariance_dex2: np.ndarray) -> np.ndarray:
    """Exact covariance of mean-one correlated lognormal line multipliers.

    Model discrepancy is calibrated in dex of line/Hbeta.  This mapping keeps
    the nominal Cloudy flux as the mean and converts its covariance into the
    same linear-flux units as the observational covariance without a
    first-order Jacobian approximation.
    """

    fluxes = np.asarray(model_line_fluxes, dtype=float)
    covariance = np.asarray(covariance_dex2, dtype=float)
    if covariance.shape != (len(fluxes), len(fluxes)):
        raise ValueError("Dex covariance and model-line vector have inconsistent shapes.")
    natural_log_covariance = np.log(10.0) ** 2 * covariance
    return np.outer(fluxes, fluxes) * np.expm1(natural_log_covariance)


@dataclass
class Artifacts:
    model: object
    x_scaler: object
    y_scaler: object
    metrics: dict
    features: list[str]
    targets: list[str]
    residual_covariance: np.ndarray


@dataclass
class FluxArtifacts(Artifacts):
    source_interpolator: HardnessInterpolator | None = None
    local_feature_tree: cKDTree | None = None
    local_residuals: np.ndarray | None = None
    local_covariances: np.ndarray | None = None
    local_covariance_neighbors: int = 0
    local_covariance_global_shrinkage: float = 1.0
    structural_covariance: np.ndarray | None = None


def load_artifacts(config: dict, config_path: Path = Path("config/galaxy_v3.yaml")) -> FluxArtifacts:
    root = Path(config["paths"]["emulator_root"])
    metadata_path = root / "emulator_metrics.json"
    if not metadata_path.exists():
        raise FileNotFoundError("Emulator metadata is absent; Gate C has not run.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("artifact_schema_version") != 4 or metadata.get("scientific_use_allowed") is not True:
        raise RuntimeError("The v3 emulator is incompatible or failed validation.")
    code_path = Path(config["paths"]["code_manifest"])
    code_ok, detail = verify_manifest(code_path)
    if not code_ok or metadata.get("code_manifest_sha256") != file_sha256(code_path):
        raise RuntimeError(f"Production code freeze failed: {detail}")
    if config_path.exists() and metadata.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError("Configuration changed after emulator training.")
    paths = {
        "model": root / "emulator.joblib",
        "x_scaler": root / "x_scaler.joblib",
        "y_scaler": root / "y_scaler.joblib",
        "local_residual_model": root / "local_residual_model.npz",
    }
    expected = metadata.get("artifacts", {})
    for name, path in paths.items():
        if not path.exists() or sha256_file(path) != expected.get(f"{name}_sha256"):
            raise RuntimeError(f"Emulator artifact checksum failed: {path}")
    features, targets = list(metadata["features"]), list(metadata["targets"])
    covariance = np.asarray(metadata["residual_covariance_dex2"], dtype=float)
    if covariance.shape != (len(targets), len(targets)):
        raise RuntimeError("Emulator residual covariance shape is invalid.")
    source_path = Path(config["paths"]["source_hardness_table"])
    if (
        not source_path.exists()
        or sha256_file(source_path)
        != config["checksums"]["source_hardness_table_sha256"]
    ):
        raise RuntimeError("BPASS source-hardness table checksum failed.")
    source_interpolator = HardnessInterpolator.from_csv(source_path, "binary_burst")
    local_pack = np.load(paths["local_residual_model"])
    local_features = np.asarray(local_pack["normalized_features"], dtype=float)
    local_residuals = np.asarray(local_pack["residuals_dex"], dtype=float)
    local_covariances = np.asarray(local_pack["local_covariances_dex2"], dtype=float)
    if local_residuals.shape != (len(local_features), len(targets)):
        raise RuntimeError("Local emulator-residual artifact shape is invalid.")
    if local_covariances.shape != (len(local_features), len(targets), len(targets)):
        raise RuntimeError("Local covariance artifact shape is invalid.")
    local_settings = metadata["local_residual_covariance"]
    structural_path = Path(config["paths"]["structural_systematics_covariance"])
    if not structural_path.exists() or sha256_file(structural_path) != config["checksums"]["structural_systematics_covariance_sha256"]:
        raise RuntimeError("Pilot-derived structural-systematics covariance checksum failed.")
    structural_pack = np.load(structural_path)
    structural_targets = [str(value) for value in structural_pack["targets"]]
    if structural_targets != targets:
        raise RuntimeError("Structural-systematics target order differs from the emulator.")
    structural_covariance = np.asarray(structural_pack["covariance_dex2"], dtype=float)
    return FluxArtifacts(
        model=joblib.load(paths["model"]),
        x_scaler=joblib.load(paths["x_scaler"]),
        y_scaler=joblib.load(paths["y_scaler"]),
        metrics=metadata,
        features=features,
        targets=targets,
        residual_covariance=covariance,
        source_interpolator=source_interpolator,
        local_feature_tree=cKDTree(local_features),
        local_residuals=local_residuals,
        local_covariances=local_covariances,
        local_covariance_neighbors=int(local_settings["neighbors"]),
        local_covariance_global_shrinkage=float(local_settings["global_shrinkage"]),
        structural_covariance=structural_covariance,
    )


def calzetti00_k(wavelength_angstrom: np.ndarray, rv: float = 4.05) -> np.ndarray:
    """Calzetti et al. (2000) attenuation curve over its optical domain."""

    wavelength_micron = np.asarray(wavelength_angstrom, dtype=float) / 1e4
    if np.any((wavelength_micron < 0.12) | (wavelength_micron > 2.2)):
        raise ValueError("Calzetti00 received a wavelength outside 0.12--2.2 micron.")
    inverse = 1.0 / wavelength_micron
    short = wavelength_micron < 0.63
    value = np.empty_like(wavelength_micron)
    value[short] = 2.659 * (
        -2.156
        + 1.509 * inverse[short]
        - 0.198 * inverse[short] ** 2
        + 0.011 * inverse[short] ** 3
    ) + rv
    value[~short] = 2.659 * (-1.857 + 1.040 * inverse[~short]) + rv
    return value


def extinction_k(wavelength_angstrom: np.ndarray, config: dict) -> np.ndarray:
    law = config["inference"].get("extinction_law_id", "CCM89")
    rv = float(config["inference"].get("extinction_rv", 3.1))
    if law == "CCM89":
        return ccm89_k(wavelength_angstrom, rv=rv)
    if law == "Calzetti00":
        return calzetti00_k(wavelength_angstrom, rv=rv)
    raise ValueError(f"Unsupported extinction law {law!r}.")


@dataclass
class FluxObservation:
    targets: list[str]
    target_indices: np.ndarray
    fluxes: np.ndarray
    covariance: np.ndarray
    wavelengths: np.ndarray
    k_lambda: np.ndarray
    log_amplitude_bounds: tuple[float, float]
    error_scales: np.ndarray


def build_flux_observation(
    row,
    targets: list[str],
    minimum_lines: int,
    config: dict,
) -> FluxObservation:
    hb = float(row["Hb_flux"])
    hb_error = float(row["Hb_err"])
    if not np.isfinite(hb) or not np.isfinite(hb_error) or hb <= 0 or hb_error <= 0:
        raise ValueError("Hbeta must have finite positive flux and error.")

    kept_names: list[str] = []
    kept_indices: list[int] = []
    fluxes = [hb]
    configured_scales = config["inference"].get("formal_error_scale_by_line", {})
    error_scales = [float(configured_scales.get("Hb", 1.0))]
    errors = [hb_error * error_scales[0]]
    wavelengths = [HB_WAVELENGTH]
    for index, target in enumerate(targets):
        flux_column, error_column, wavelength = TARGET_OBSERVATIONS[target]
        flux = float(row[flux_column])
        error = float(row[error_column])
        if np.isfinite(flux) and np.isfinite(error) and error > 0:
            kept_names.append(target)
            kept_indices.append(index)
            fluxes.append(flux)
            scale = float(configured_scales.get(target, 1.0))
            error_scales.append(scale)
            errors.append(error * scale)
            wavelengths.append(wavelength)
    if len(fluxes) < minimum_lines:
        raise ValueError(f"Only {len(fluxes)} usable fluxes; minimum is {minimum_lines}.")

    flux_array = np.asarray(fluxes, dtype=float)
    error_array = np.asarray(errors, dtype=float)
    floor = float(config["inference"].get("calibration_fractional_floor", 0.0))
    floor_scale = np.maximum(np.abs(flux_array), error_array)
    variance = error_array**2 + (floor * floor_scale) ** 2
    covariance = np.diag(variance)
    relative = config["inference"].get("log_amplitude_relative_bounds", [-2.0, 4.0])
    center = np.log10(hb)
    log_amplitude_bounds = (center + float(relative[0]), center + float(relative[1]))
    wavelength_array = np.asarray(wavelengths, dtype=float)
    return FluxObservation(
        targets=kept_names,
        target_indices=np.asarray(kept_indices, dtype=int),
        fluxes=flux_array,
        covariance=covariance,
        wavelengths=wavelength_array,
        k_lambda=extinction_k(wavelength_array, config),
        log_amplitude_bounds=log_amplitude_bounds,
        error_scales=np.asarray(error_scales, dtype=float),
    )


def parameter_bounds(config: dict, features: list[str], observation: FluxObservation) -> np.ndarray:
    bounds = [config["grid"]["axes"][name] for name in features]
    bounds.append(config["inference"]["ebv_bounds"])
    bounds.append(observation.log_amplitude_bounds)
    return np.asarray(bounds, dtype=float)


class FluxPosterior:
    def __init__(self, observation: FluxObservation, artifacts: FluxArtifacts | Artifacts, config: dict):
        self.observation = observation
        self.artifacts = artifacts
        self.config = config
        self.bounds = parameter_bounds(config, artifacts.features, observation)
        self.emulator_covariance = artifacts.residual_covariance[
            np.ix_(observation.target_indices, observation.target_indices)
        ]
        structural = getattr(artifacts, "structural_covariance", None)
        self.structural_covariance = (
            structural[np.ix_(observation.target_indices, observation.target_indices)]
            if structural is not None
            else np.zeros_like(self.emulator_covariance)
        )

    def predict_log_ratios(self, physical: np.ndarray) -> np.ndarray:
        models = self.artifacts.model if isinstance(self.artifacts.model, (list, tuple)) else [self.artifacts.model]
        scaler = self.artifacts.x_scaler
        if hasattr(scaler, "mean_") and hasattr(scaler, "scale_") and all(hasattr(model, "coefs_") for model in models):
            scaled = (physical - scaler.mean_) / scaler.scale_
            predictions = []
            for model in models:
                activation = scaled
                for weights, intercept in zip(model.coefs_[:-1], model.intercepts_[:-1]):
                    activation = np.maximum(activation @ weights + intercept, 0.0)
                predictions.append(activation @ model.coefs_[-1] + model.intercepts_[-1])
            predicted_scaled = np.mean(predictions, axis=0)
            y_scaler = self.artifacts.y_scaler
            return predicted_scaled * y_scaler.scale_ + y_scaler.mean_
        scaled = scaler.transform(physical.reshape(1, -1))
        predicted_scaled = np.mean([model.predict(scaled) for model in models], axis=0)
        return self.artifacts.y_scaler.inverse_transform(predicted_scaled)[0]

    def model_fluxes(self, theta: np.ndarray) -> np.ndarray:
        count = len(self.artifacts.features)
        physical = np.asarray(theta[:count], dtype=float)
        predicted_log = self.predict_log_ratios(physical)
        ratios = 10.0 ** predicted_log[self.observation.target_indices]
        intrinsic = np.concatenate(([1.0], ratios))
        ebv = float(theta[-2])
        amplitude = 10.0 ** float(theta[-1])
        attenuation = 10.0 ** (-0.4 * ebv * self.observation.k_lambda)
        return amplitude * intrinsic * attenuation

    def residual_covariance(self, physical: np.ndarray) -> np.ndarray:
        tree = getattr(self.artifacts, "local_feature_tree", None)
        covariances = getattr(self.artifacts, "local_covariances", None)
        if tree is None or covariances is None:
            return self.emulator_covariance + self.structural_covariance
        scaler = self.artifacts.x_scaler
        scaled = (physical - scaler.mean_) / scaler.scale_ if hasattr(scaler, "mean_") else scaler.transform(physical.reshape(1, -1))[0]
        nearest = int(tree.query(scaled, k=1)[1])
        local_full = covariances[nearest]
        chosen = local_full[np.ix_(self.observation.target_indices, self.observation.target_indices)]
        shrinkage = float(self.artifacts.local_covariance_global_shrinkage)
        covariance = (
            (1.0 - shrinkage) * chosen
            + shrinkage * self.emulator_covariance
            + self.structural_covariance
        )
        covariance = (covariance + covariance.T) / 2
        scale = max(float(np.trace(covariance) / len(covariance)), 1e-10)
        return covariance + np.eye(len(covariance)) * scale * 1e-6

    def model_covariance(self, model: np.ndarray, physical: np.ndarray) -> np.ndarray:
        # Emulator and structural residuals are calibrated in log10(line/Hb),
        # while measurement errors are in linear flux.  Use exact correlated
        # lognormal moments (normalized to mean-one multipliers), then add only
        # covariances that are now expressed in the same flux units.
        line_covariance = lognormal_flux_covariance(
            model[1:], self.residual_covariance(physical)
        )
        covariance = self.observation.covariance.copy()
        covariance[1:, 1:] += line_covariance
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

    def log_prior(self, theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(self.bounds),) or not np.isfinite(theta).all():
            return -np.inf
        if np.any(theta < self.bounds[:, 0]) or np.any(theta > self.bounds[:, 1]):
            return -np.inf
        ebv_sigma = float(self.config["inference"]["ebv_halfnormal_sigma"])
        value = -0.5 * (theta[-2] / ebv_sigma) ** 2
        sensitivity = self.config["inference"].get("prior_sensitivity_normal", {})
        parameter_names = self.artifacts.features + ["ebv", "log_flux_scale"]
        for name, settings in sensitivity.items():
            index = parameter_names.index(name)
            value -= 0.5 * ((theta[index] - float(settings["mean"])) / float(settings["sigma"])) ** 2
        return float(value)

    def likelihood_terms(self, theta: np.ndarray) -> tuple[float, float, int]:
        model = self.model_fluxes(theta)
        physical = np.asarray(theta[: len(self.artifacts.features)], dtype=float)
        covariance = self.model_covariance(model, physical)
        residual = self.observation.fluxes - model
        factor, lower = cho_factor(covariance, lower=True, check_finite=False)
        quadratic = float(
            residual @ cho_solve((factor, lower), residual, check_finite=False)
        )
        logdet = 2.0 * float(np.log(np.diag(factor)).sum())
        return quadratic, logdet, len(residual)

    def __call__(self, theta: np.ndarray) -> float:
        prior = self.log_prior(theta)
        if not np.isfinite(prior):
            return -np.inf
        try:
            quadratic, logdet, count = self.likelihood_terms(theta)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return -np.inf
        likelihood = self.config["inference"].get("likelihood_family", "gaussian")
        if likelihood == "gaussian":
            loglike = -0.5 * (quadratic + logdet + count * np.log(2.0 * np.pi))
        elif likelihood == "student_t":
            nu = float(self.config["inference"].get("student_t_degrees_of_freedom", 5.0))
            if nu <= 2:
                raise ValueError("Student-t degrees of freedom must exceed two.")
            loglike = (
                gammaln(0.5 * (nu + count))
                - gammaln(0.5 * nu)
                - 0.5 * (logdet + count * np.log(nu * np.pi))
                - 0.5 * (nu + count) * np.log1p(quadratic / nu)
            )
        else:
            raise ValueError(f"Unsupported likelihood family {likelihood!r}.")
        return float(prior + loglike)

    def posterior_predictive_chi2(self, theta: np.ndarray) -> tuple[float, int]:
        quadratic, _, count = self.likelihood_terms(theta)
        return quadratic, count

    def posterior_predictive_residuals(self, theta: np.ndarray) -> tuple[list[str], np.ndarray]:
        """Return marginally standardized residuals for transparent line checks."""

        model = self.model_fluxes(theta)
        physical = np.asarray(theta[: len(self.artifacts.features)], dtype=float)
        covariance = self.model_covariance(model, physical)
        standard_deviation = np.sqrt(np.diag(covariance))
        residuals = (self.observation.fluxes - model) / standard_deviation
        return ["Hb"] + self.observation.targets, residuals


def marginal_prior_probabilities(posterior: FluxPosterior, bins: int) -> np.ndarray:
    """Approximate each marginal of the exact prior used by ``FluxPosterior``."""

    bounds = posterior.bounds
    probabilities = np.full((len(bounds), bins), 1.0 / bins, dtype=float)
    ebv_index = len(bounds) - 2
    ebv_edges = np.linspace(bounds[ebv_index, 0], bounds[ebv_index, 1], bins + 1)
    sigma = float(posterior.config["inference"]["ebv_halfnormal_sigma"])
    cdf = erf(ebv_edges / (sigma * np.sqrt(2.0)))
    ebv_probability = np.maximum(np.diff(cdf), np.finfo(float).eps)
    probabilities[ebv_index] = ebv_probability / ebv_probability.sum()
    return probabilities


def marginal_information(samples: np.ndarray, posterior: FluxPosterior, bins: int = 30) -> dict:
    bounds = posterior.bounds
    prior_probabilities = marginal_prior_probabilities(posterior, bins)
    values = []
    for index, (low, high) in enumerate(bounds):
        histogram, _ = np.histogram(samples[:, index], bins=bins, range=(low, high))
        probabilities = histogram / max(histogram.sum(), 1)
        positive = probabilities > 0
        kl_prior = float(
            np.sum(
                probabilities[positive]
                * np.log(probabilities[positive] / prior_probabilities[index, positive])
            )
        )
        q16, q84 = np.quantile(samples[:, index], [0.16, 0.84])
        centers = np.linspace(low, high, bins, endpoint=False) + (high - low) / (2 * bins)
        prior_mean = float(np.sum(prior_probabilities[index] * centers))
        prior_variance = float(
            np.sum(prior_probabilities[index] * (centers - prior_mean) ** 2)
        )
        posterior_variance = float(np.var(samples[:, index], ddof=1))
        values.append(
            {
                "kl_to_prior_nats": kl_prior,
                "central68_fraction_of_bound_span": float((q84 - q16) / (high - low)),
                "variance_shrinkage": float(
                    1.0 - posterior_variance / max(prior_variance, np.finfo(float).tiny)
                ),
            }
        )
    return {"histogram_bins": bins, "marginals": values}


def derived_source_summary(
    samples: np.ndarray,
    posterior: FluxPosterior,
    bins: int = 30,
) -> dict:
    """Transform latent BPASS coordinates and quantify information in hardness."""

    interpolator = getattr(posterior.artifacts, "source_interpolator", None)
    requested = list(posterior.config["inference"].get("derived_source_outputs", []))
    if interpolator is None or not requested:
        return {"names": [], "information": []}
    features = posterior.artifacts.features
    age_index = features.index("source_logAgeYr")
    metallicity_index = features.index("stellar_logZ_absolute")
    transformed = interpolator.evaluate(
        samples[:, age_index], samples[:, metallicity_index]
    )[requested].to_numpy(float)

    cache_key = (bins, tuple(requested))
    cache = getattr(posterior.artifacts, "_derived_source_prior_cache", None)
    if cache is None or cache[0] != cache_key:
        age_bounds = posterior.config["grid"]["axes"]["source_logAgeYr"]
        metallicity_bounds = posterior.config["grid"]["axes"]["stellar_logZ_absolute"]
        age = np.linspace(*map(float, age_bounds), 151)
        metallicity = np.linspace(*map(float, metallicity_bounds), 151)
        aa, zz = np.meshgrid(age, metallicity, indexing="ij")
        prior = interpolator.evaluate(aa.ravel(), zz.ravel())[requested].to_numpy(float)
        cache = (cache_key, prior)
        setattr(posterior.artifacts, "_derived_source_prior_cache", cache)
    prior = cache[1]

    quantiles = np.quantile(transformed, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
    information = []
    for index, name in enumerate(requested):
        low = min(float(prior[:, index].min()), float(transformed[:, index].min()))
        high = max(float(prior[:, index].max()), float(transformed[:, index].max()))
        posterior_counts, _ = np.histogram(
            transformed[:, index], bins=bins, range=(low, high)
        )
        prior_counts, _ = np.histogram(prior[:, index], bins=bins, range=(low, high))
        posterior_probability = posterior_counts.astype(float) + np.finfo(float).eps
        prior_probability = prior_counts.astype(float) + np.finfo(float).eps
        posterior_probability /= posterior_probability.sum()
        prior_probability /= prior_probability.sum()
        kl = float(
            np.sum(
                posterior_probability
                * np.log(posterior_probability / prior_probability)
            )
        )
        prior_variance = float(np.var(prior[:, index], ddof=1))
        posterior_variance = float(np.var(transformed[:, index], ddof=1))
        information.append(
            {
                "name": name,
                "kl_to_prior_nats": kl,
                "variance_shrinkage": float(
                    1.0
                    - posterior_variance
                    / max(prior_variance, np.finfo(float).tiny)
                ),
            }
        )
    labels = ("q025", "q16", "q50", "q84", "q975")
    return {
        "names": requested,
        **{label: values.tolist() for label, values in zip(labels, quantiles)},
        "information": information,
    }


def map_estimate(posterior: FluxPosterior, seed: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    starts = [posterior.bounds.mean(axis=1)]
    starts.extend(rng.uniform(posterior.bounds[:, 0], posterior.bounds[:, 1]) for _ in range(7))
    best = None
    for start in starts:
        result = minimize(
            lambda theta: -posterior(theta),
            start,
            method="Powell",
            bounds=[tuple(value) for value in posterior.bounds],
            options={"maxiter": 1800, "xtol": 1e-4, "ftol": 1e-4},
        )
        candidate = np.clip(result.x, posterior.bounds[:, 0], posterior.bounds[:, 1])
        value = posterior(candidate)
        if np.isfinite(value) and (best is None or value > best[1]):
            best = candidate, float(value)
    if best is None:
        raise RuntimeError("MAP optimization failed from all physical-source starts.")
    return best


def one_ensemble(posterior: FluxPosterior, start: np.ndarray, config: dict, seed: int):
    settings = config["inference"]["sampler"]
    walkers, ndim = int(settings["walkers"]), len(start)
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
        raise RuntimeError("Could not initialize all walkers inside physical BPASS support.")
    sampler = emcee.EnsembleSampler(walkers, ndim, posterior)
    # emcee owns a legacy RandomState separate from the Generator used above.
    # Seed it explicitly so row/restart seeds reproduce the proposal sequence,
    # not only the initial walker locations.
    sampler.random_state = np.random.RandomState(seed).get_state()
    interval = int(settings["check_interval_steps"])
    minimum_steps, maximum_steps = int(settings["minimum_steps"]), int(settings["maximum_steps"])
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
        burn = int(np.ceil(float(settings["burn_in_tau_multiplier"]) * np.max(tau)))
        postburn = total - burn
        multiples_ok = np.all(postburn >= float(settings["minimum_postburn_tau_multiples"]) * tau)
        ess = walkers * postburn / tau
        if multiples_ok and np.all(ess >= float(settings["minimum_ess_per_parameter"])):
            converged = True
            break
    acceptance = float(np.mean(sampler.acceptance_fraction))
    if np.isfinite(tau).all():
        burn = min(int(np.ceil(float(settings["burn_in_tau_multiplier"]) * np.max(tau))), max(total - 1, 0))
        ess = walkers * max(total - burn, 0) / tau
    else:
        burn, ess = max(total // 2, 0), np.full(ndim, np.nan)
    flat = sampler.get_chain(discard=burn, flat=True)
    postburn_chain = sampler.get_chain(discard=burn, flat=False)
    acceptance_ok = float(settings["minimum_acceptance_fraction"]) <= acceptance <= float(settings["maximum_acceptance_fraction"])
    diagnostics = {
        "steps": total, "burn_in": burn, "tau": tau.tolist(), "ess": ess.tolist(),
        "acceptance_fraction": acceptance, "iat_ess_converged": converged,
        "acceptance_passed": acceptance_ok,
        "ensemble_passed": bool(converged and acceptance_ok and len(flat) > 0),
    }
    return flat, postburn_chain, diagnostics


def posterior_predictive_summary(
    samples: np.ndarray,
    posterior: FluxPosterior,
    config: dict,
    seed: int,
) -> dict:
    """Integrate fit residuals and a replicated discrepancy over posterior draws."""

    requested = int(config["inference"].get("posterior_predictive_draws", 128))
    count = min(requested, len(samples))
    if count < 1:
        raise RuntimeError("No posterior samples are available for predictive checks.")
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(samples), size=count, replace=False))
    observed_quadratic, replicated_quadratic, residuals = [], [], []
    names = None
    family = config["inference"].get("likelihood_family", "gaussian")
    for theta in samples[indices]:
        quadratic, _, dof = posterior.likelihood_terms(theta)
        current_names, current_residuals = posterior.posterior_predictive_residuals(theta)
        if names is None:
            names = current_names
        elif current_names != names:
            raise RuntimeError("Posterior-predictive line order changed across draws.")
        observed_quadratic.append(quadratic)
        residuals.append(current_residuals)
        if family == "gaussian":
            replicated_quadratic.append(float(rng.chisquare(dof)))
        elif family == "student_t":
            nu = float(config["inference"].get("student_t_degrees_of_freedom", 5.0))
            replicated_quadratic.append(float(dof * rng.f(dof, nu)))
        else:
            raise ValueError(f"Unsupported likelihood family {family!r}.")
    observed_quadratic = np.asarray(observed_quadratic, dtype=float)
    replicated_quadratic = np.asarray(replicated_quadratic, dtype=float)
    p_value = (1.0 + float(np.sum(replicated_quadratic >= observed_quadratic))) / (count + 1.0)
    return {
        "draws": count,
        "dof": int(dof),
        "median_quadratic": float(np.median(observed_quadratic)),
        "bayesian_p_value": p_value,
        "residual_names": names,
        "median_standardized_residuals": np.median(np.asarray(residuals), axis=0).tolist(),
    }


def infer_row(row, artifacts: Artifacts, config: dict, seed: int, restarts: int) -> dict:
    observation = build_flux_observation(
        row,
        artifacts.targets,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    posterior = FluxPosterior(observation, artifacts, config)
    map_theta, map_log_probability = map_estimate(posterior, seed)
    ensembles = []
    postburn_chains = []
    diagnostics = []
    for restart in range(restarts):
        samples, postburn_chain, values = one_ensemble(
            posterior, map_theta, config, seed + 100003 * restart
        )
        ensembles.append(samples)
        postburn_chains.append(postburn_chain)
        diagnostics.append(values)

    all_pass = all(value["ensemble_passed"] for value in diagnostics)
    restart_distance = 0.0
    restart_pass = True
    if len(ensembles) > 1:
        medians = np.asarray([np.median(samples, axis=0) for samples in ensembles])
        pooled_for_width = np.vstack(ensembles)
        width = np.maximum(
            np.quantile(pooled_for_width, 0.84, axis=0)
            - np.quantile(pooled_for_width, 0.16, axis=0),
            1e-8,
        )
        restart_distance = float(np.max(np.ptp(medians, axis=0) / width))
        restart_pass = restart_distance <= float(
            config["inference"]["sampler"]["maximum_restart_median_difference_sigma"]
        )
    pooled = np.vstack(ensembles)
    quantiles = np.quantile(pooled, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
    predictive = posterior_predictive_summary(
        pooled, posterior, config, seed + 700001
    )
    derived_source = derived_source_summary(pooled, posterior)
    boundary_fraction = []
    for index, bound in enumerate(posterior.bounds):
        tolerance = 0.01 * (bound[1] - bound[0])
        boundary_fraction.append(
            float(
                np.mean(
                    (pooled[:, index] <= bound[0] + tolerance)
                    | (pooled[:, index] >= bound[1] - tolerance)
                )
            )
        )
    draw_count = int(config["inference"]["sampler"]["saved_posterior_draws"])
    rng = np.random.default_rng(seed + 900001)
    walkers = int(config["inference"]["sampler"]["walkers"])
    retained_steps = max(draw_count // (walkers * restarts), 1)
    retained = []
    for chain in postburn_chains:
        replace = len(chain) < retained_steps
        indices = np.sort(rng.choice(len(chain), size=retained_steps, replace=replace))
        retained.append(chain[indices])
    selected = np.stack(retained, axis=0)
    return {
        "valid": bool(all_pass and restart_pass),
        "likelihood_space": "catalog_flux",
        "targets_used": ["Hb"] + observation.targets,
        "parameter_names": artifacts.features + ["ebv", "log_flux_scale"],
        "map": map_theta.tolist(),
        "map_log_probability": float(map_log_probability),
        "q025": quantiles[0].tolist(),
        "q16": quantiles[1].tolist(),
        "q50": quantiles[2].tolist(),
        "q84": quantiles[3].tolist(),
        "q975": quantiles[4].tolist(),
        "diagnostics": diagnostics,
        "restart_max_median_difference_sigma": restart_distance,
        "restart_consistency_passed": restart_pass,
        "posterior_predictive_draws": predictive["draws"],
        "posterior_predictive_chi2": predictive["median_quadratic"],
        "posterior_predictive_dof": predictive["dof"],
        "posterior_predictive_p_value": predictive["bayesian_p_value"],
        "posterior_predictive_residual_names": predictive["residual_names"],
        "posterior_predictive_standardized_residuals": predictive["median_standardized_residuals"],
        "boundary_fraction": boundary_fraction,
        "information": marginal_information(pooled, posterior),
        "derived_source": derived_source,
        "samples": selected.astype(np.float32),
    }


__all__ = [
    "Artifacts",
    "FluxArtifacts",
    "FluxObservation",
    "FluxPosterior",
    "build_flux_observation",
    "calzetti00_k",
    "derived_source_summary",
    "lognormal_flux_covariance",
    "extinction_k",
    "infer_row",
    "load_artifacts",
    "posterior_predictive_summary",
    "sha256_file",
]
