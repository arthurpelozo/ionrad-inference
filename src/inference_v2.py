"""Publication-gated IonRad v2 likelihood and per-galaxy posterior sampler."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import emcee
import joblib
import numpy as np
import yaml
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from provenance_v2 import file_sha256, verify_manifest


TARGET_OBSERVATIONS = {
    "Ha_Hb": ("Ha_flux", "Ha_err", 6562.80),
    "Hg_Hb": ("Hg_flux", "Hg_err", 4340.46),
    "Hd_Hb": ("Hd_flux", "Hd_err", 4101.73),
    "OIII5007_Hb": ("OIII5007_flux", "OIII5007_err", 5006.84),
    "OIII4363_Hb": ("OIII4363_flux", "OIII4363_err", 4363.21),
    "NII6584_Hb": ("NII6584_flux", "NII6584_err", 6583.45),
    "OII3726_Hb": ("OII3726_flux", "OII3726_err", 3726.03),
    "OII3729_Hb": ("OII3729_flux", "OII3729_err", 3728.81),
    "SII6717_Hb": ("SII6717_flux", "SII6717_err", 6716.44),
    "SII6731_Hb": ("SII6731_flux", "SII6731_err", 6730.82),
    "OI6300_Hb": ("OI6300_flux", "OI6300_err", 6300.30),
    "HeI5876_Hb": ("HeI5876_flux", "HeI5876_err", 5875.66),
    "ArIII7135_Hb": ("ArIII7135_flux", "ArIII7135_err", 7135.79),
    "NeIII3869_Hb": ("NeIII3869_flux", "NeIII3869_err", 3868.76),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def ccm89_k(wavelength_angstrom: np.ndarray, rv: float = 3.1) -> np.ndarray:
    """Return A(lambda)/E(B-V) for the CCM89 optical polynomial."""
    x = 10000.0 / np.asarray(wavelength_angstrom, dtype=float)
    if np.any((x < 1.1) | (x > 3.3)):
        raise ValueError("CCM89 optical implementation received an unsupported wavelength.")
    y = x - 1.82
    a = (
        1.0
        + 0.17699 * y
        - 0.50447 * y**2
        - 0.02427 * y**3
        + 0.72085 * y**4
        + 0.01979 * y**5
        - 0.77530 * y**6
        + 0.32999 * y**7
    )
    b = (
        1.41338 * y
        + 2.28305 * y**2
        + 1.07233 * y**3
        - 5.38434 * y**4
        - 0.62251 * y**5
        + 5.30260 * y**6
        - 2.09002 * y**7
    )
    return rv * a + b


@dataclass
class Observation:
    targets: list[str]
    target_indices: np.ndarray
    ratios: np.ndarray
    covariance: np.ndarray
    delta_k: np.ndarray


@dataclass
class Artifacts:
    model: object
    x_scaler: object
    y_scaler: object
    metrics: dict
    features: list[str]
    targets: list[str]
    residual_covariance: np.ndarray


def load_artifacts(config: dict, config_path: Path = Path("config/galaxy.yaml")) -> Artifacts:
    root = Path(config["paths"]["emulator_root"])
    metadata_path = root / "emulator_metrics.json"
    if not metadata_path.exists():
        raise FileNotFoundError("Emulator metadata is absent; Gate C has not run.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("artifact_schema_version") != 3:
        raise RuntimeError("Unsupported emulator artifact schema.")
    if metadata.get("scientific_use_allowed") is not True:
        raise RuntimeError("Emulator validation gate failed; scientific inference is blocked.")
    code_manifest_path = Path(config["paths"]["code_manifest"])
    code_ok, detail = verify_manifest(code_manifest_path)
    if not code_ok or metadata.get("code_manifest_sha256") != file_sha256(code_manifest_path):
        raise RuntimeError(f"Production code freeze failed: {detail}")

    paths = {
        "model": root / "emulator.joblib",
        "x_scaler": root / "x_scaler.joblib",
        "y_scaler": root / "y_scaler.joblib",
    }
    expected = metadata["artifacts"]
    for name, path in paths.items():
        if not path.exists() or sha256_file(path) != expected[f"{name}_sha256"]:
            raise RuntimeError(f"Emulator artifact checksum failed: {path}")
    if config_path.exists() and metadata.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError("Configuration changed after emulator training; retraining is required.")

    features = list(metadata["features"])
    targets = list(metadata["targets"])
    covariance = np.asarray(metadata["residual_covariance_dex2"], dtype=float)
    if covariance.shape != (len(targets), len(targets)):
        raise RuntimeError("Emulator residual covariance shape is invalid.")
    return Artifacts(
        model=joblib.load(paths["model"]),
        x_scaler=joblib.load(paths["x_scaler"]),
        y_scaler=joblib.load(paths["y_scaler"]),
        metrics=metadata,
        features=features,
        targets=targets,
        residual_covariance=covariance,
    )


def build_observation(row, targets: list[str], minimum_ratios: int) -> Observation:
    hb = float(row["Hb_flux"])
    hb_error = float(row["Hb_err"])
    if not np.isfinite(hb) or not np.isfinite(hb_error) or hb <= 0 or hb_error <= 0:
        raise ValueError("Hbeta must have finite positive flux and error.")

    kept_names = []
    kept_indices = []
    fluxes = []
    errors = []
    wavelengths = []
    for index, target in enumerate(targets):
        flux_column, error_column, wavelength = TARGET_OBSERVATIONS[target]
        flux = float(row[flux_column])
        error = float(row[error_column])
        if np.isfinite(flux) and np.isfinite(error) and error > 0:
            kept_names.append(target)
            kept_indices.append(index)
            fluxes.append(flux)
            errors.append(error)
            wavelengths.append(wavelength)
    if len(kept_names) < minimum_ratios:
        raise ValueError(
            f"Only {len(kept_names)} usable ratios; minimum is {minimum_ratios}."
        )

    fluxes_array = np.asarray(fluxes, dtype=float)
    errors_array = np.asarray(errors, dtype=float)
    ratios = fluxes_array / hb
    covariance = np.outer(fluxes_array, fluxes_array) * hb_error**2 / hb**4
    covariance[np.diag_indices_from(covariance)] += errors_array**2 / hb**2
    scale = max(float(np.median(np.diag(covariance))), 1e-12)
    covariance += np.eye(len(covariance)) * scale * 1e-10
    k_hb = float(ccm89_k(np.array([4861.32]))[0])
    delta_k = ccm89_k(np.asarray(wavelengths)) - k_hb
    return Observation(
        targets=kept_names,
        target_indices=np.asarray(kept_indices, dtype=int),
        ratios=ratios,
        covariance=covariance,
        delta_k=delta_k,
    )


def parameter_bounds(config: dict, features: list[str]) -> np.ndarray:
    bounds = [config["grid"]["axes"][name] for name in features]
    bounds.append(config["inference"]["ebv_bounds"])
    return np.asarray(bounds, dtype=float)


class Posterior:
    def __init__(self, observation: Observation, artifacts: Artifacts, config: dict):
        self.observation = observation
        self.artifacts = artifacts
        self.config = config
        self.bounds = parameter_bounds(config, artifacts.features)
        self.emulator_covariance = artifacts.residual_covariance[
            np.ix_(observation.target_indices, observation.target_indices)
        ]

    def model_ratios(self, theta: np.ndarray) -> np.ndarray:
        physical = np.asarray(theta[: len(self.artifacts.features)], dtype=float).reshape(1, -1)
        scaled = self.artifacts.x_scaler.transform(physical)
        predicted_scaled = self.artifacts.model.predict(scaled)
        predicted_log = self.artifacts.y_scaler.inverse_transform(predicted_scaled)[0]
        predicted_log = predicted_log[self.observation.target_indices]
        attenuation = 10.0 ** (
            -0.4 * float(theta[-1]) * self.observation.delta_k
        )
        return (10.0**predicted_log) * attenuation

    def log_prior(self, theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(self.bounds),) or not np.isfinite(theta).all():
            return -np.inf
        if np.any(theta < self.bounds[:, 0]) or np.any(theta > self.bounds[:, 1]):
            return -np.inf
        ebv_sigma = float(self.config["inference"]["ebv_halfnormal_sigma"])
        return -0.5 * (theta[-1] / ebv_sigma) ** 2

    def __call__(self, theta: np.ndarray) -> float:
        prior = self.log_prior(theta)
        if not np.isfinite(prior):
            return -np.inf
        model = self.model_ratios(theta)
        jacobian = np.diag(np.log(10.0) * model)
        covariance = (
            self.observation.covariance
            + jacobian @ self.emulator_covariance @ jacobian.T
        )
        residual = self.observation.ratios - model
        try:
            factor, lower = cho_factor(covariance, lower=True, check_finite=False)
            quadratic = float(residual @ cho_solve((factor, lower), residual, check_finite=False))
            logdet = 2.0 * float(np.log(np.diag(factor)).sum())
        except np.linalg.LinAlgError:
            return -np.inf
        return prior - 0.5 * (quadratic + logdet + len(residual) * np.log(2.0 * np.pi))

    def posterior_predictive_chi2(self, theta: np.ndarray) -> tuple[float, int]:
        model = self.model_ratios(theta)
        jacobian = np.diag(np.log(10.0) * model)
        covariance = self.observation.covariance + jacobian @ self.emulator_covariance @ jacobian.T
        residual = self.observation.ratios - model
        factor, lower = cho_factor(covariance, lower=True, check_finite=False)
        value = float(residual @ cho_solve((factor, lower), residual, check_finite=False))
        return value, len(residual)


def map_estimate(posterior: Posterior, seed: int) -> tuple[np.ndarray, float]:
    bounds = [tuple(value) for value in posterior.bounds]
    center = posterior.bounds.mean(axis=1)
    starts = [center]
    rng = np.random.default_rng(seed)
    for _ in range(4):
        starts.append(rng.uniform(posterior.bounds[:, 0], posterior.bounds[:, 1]))

    best = None
    for start in starts:
        result = minimize(
            lambda theta: -posterior(theta),
            start,
            method="Powell",
            bounds=bounds,
            options={"maxiter": 1500, "xtol": 1e-4, "ftol": 1e-4},
        )
        if not np.isfinite(result.fun):
            continue
        clipped = np.clip(result.x, posterior.bounds[:, 0], posterior.bounds[:, 1])
        value = posterior(clipped)
        if np.isfinite(value) and (best is None or value > best[1]):
            best = (clipped, value)
    if best is None:
        raise RuntimeError("MAP optimization failed from all starting points.")
    return best


def one_ensemble(
    posterior: Posterior,
    start: np.ndarray,
    config: dict,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    settings = config["inference"]["sampler"]
    walkers = int(settings["walkers"])
    ndim = len(start)
    if walkers < 2 * ndim:
        raise ValueError("emcee needs at least twice as many walkers as dimensions.")
    rng = np.random.default_rng(seed)
    span = posterior.bounds[:, 1] - posterior.bounds[:, 0]
    epsilon = span * 1e-8
    local_low = np.maximum(posterior.bounds[:, 0] + epsilon, start - 0.02 * span)
    local_high = np.minimum(posterior.bounds[:, 1] - epsilon, start + 0.02 * span)
    initial = rng.uniform(local_low, local_high, size=(walkers, ndim))

    sampler = emcee.EnsembleSampler(walkers, ndim, posterior)
    interval = int(settings["check_interval_steps"])
    minimum_steps = int(settings["minimum_steps"])
    maximum_steps = int(settings["maximum_steps"])
    state = initial
    total = 0
    tau = np.full(ndim, np.nan)
    converged = False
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
        multiples_ok = np.all(
            postburn >= float(settings["minimum_postburn_tau_multiples"]) * tau
        )
        ess = walkers * postburn / tau
        if multiples_ok and np.all(ess >= float(settings["minimum_ess_per_parameter"])):
            converged = True
            break

    acceptance = float(np.mean(sampler.acceptance_fraction))
    if np.isfinite(tau).all():
        burn = min(
            int(np.ceil(float(settings["burn_in_tau_multiplier"]) * np.max(tau))),
            max(total - 1, 0),
        )
        ess = walkers * max(total - burn, 0) / tau
    else:
        burn = max(total // 2, 0)
        ess = np.full(ndim, np.nan)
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
    }
    return flat, postburn_chain, diagnostics


def infer_row(row, artifacts: Artifacts, config: dict, seed: int, restarts: int) -> dict:
    observation = build_observation(
        row,
        artifacts.targets,
        int(config["inference"]["minimum_usable_ratios"]),
    )
    posterior = Posterior(observation, artifacts, config)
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
        pooled = np.vstack(ensembles)
        width = np.maximum(
            np.quantile(pooled, 0.84, axis=0) - np.quantile(pooled, 0.16, axis=0),
            1e-8,
        )
        restart_distance = float(np.max(np.ptp(medians, axis=0) / width))
        restart_pass = restart_distance <= float(
            config["inference"]["sampler"]["maximum_restart_median_difference_sigma"]
        )
    pooled = np.vstack(ensembles)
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
    quantiles = np.quantile(pooled, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
    ppc_chi2, ppc_n = posterior.posterior_predictive_chi2(quantiles[2])
    boundary_fraction = []
    for index, bound in enumerate(posterior.bounds):
        tolerance = 0.01 * (bound[1] - bound[0])
        boundary_fraction.append(
            float(np.mean((pooled[:, index] <= bound[0] + tolerance) | (pooled[:, index] >= bound[1] - tolerance)))
        )
    valid = bool(all_pass and restart_pass)
    return {
        "valid": valid,
        "targets_used": observation.targets,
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
        "posterior_predictive_chi2": ppc_chi2,
        "posterior_predictive_dof": ppc_n,
        "boundary_fraction": boundary_fraction,
        # Shape: independent ensemble, retained step, walker, parameter. This
        # preserves sampler topology while keeping the survey archive compact.
        "samples": selected.astype(np.float32),
    }
