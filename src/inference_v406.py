"""Prospective v4.0.6 [S II] common-amplitude discrepancy posterior."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import extinction_k
from inference_v40 import FluxPosteriorV40


class FluxPosteriorV406(FluxPosteriorV40):
    """Add a regularized common multiplier to both [S II] components."""

    def __init__(self, observation, artifacts, config, settings: dict, sigma_dex: float):
        super().__init__(observation, artifacts, config)
        self.sii_settings = settings
        self.sii_sigma_dex = float(sigma_dex)
        if self.sii_sigma_dex <= 0:
            raise ValueError("The SII nuisance sigma must be positive.")
        self.sii_parameter_index = len(self.artifacts.features)
        bounds = np.asarray(settings["bounds_dex"], dtype=float)
        self.bounds = np.insert(self.bounds, self.sii_parameter_index, bounds, axis=0)
        affected = set(settings["affected_lines"])
        if affected != {"SII6717_Hb", "SII6731_Hb"}:
            raise ValueError("v4.0.6 requires the complete SII doublet.")
        self.sii_target_indices = {
            self.artifacts.targets.index(name) for name in affected
        }

    @property
    def parameter_names(self) -> list[str]:
        return (
            self.artifacts.features
            + [str(self.sii_settings["parameter_name"]), "ebv", "log_flux_scale"]
        )

    def _individual_model_fluxes(self, theta: np.ndarray, indices: np.ndarray) -> np.ndarray:
        physical_count = len(self.artifacts.features)
        predicted_log = self.predict_log_ratios(theta[:physical_count])
        selected_log = predicted_log[indices].copy()
        multiplier = float(theta[self.sii_parameter_index])
        for position, target_index in enumerate(indices):
            if int(target_index) in self.sii_target_indices:
                selected_log[position] += multiplier
        wavelengths = np.asarray(
            [TARGET_OBSERVATIONS[self.artifacts.targets[index]][2] for index in indices],
            dtype=float,
        )
        attenuation = 10.0 ** (
            -0.4 * float(theta[-2]) * extinction_k(wavelengths, self.config)
        )
        return 10.0 ** float(theta[-1]) * 10.0 ** selected_log * attenuation

    def log_prior(self, theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(self.bounds),) or not np.isfinite(theta).all():
            return -np.inf
        if np.any(theta < self.bounds[:, 0]) or np.any(theta > self.bounds[:, 1]):
            return -np.inf
        ebv_sigma = float(self.config["inference"]["ebv_halfnormal_sigma"])
        value = -0.5 * (theta[-2] / ebv_sigma) ** 2
        prior_mean = float(self.sii_settings.get("prior_mean_dex", 0.0))
        value -= 0.5 * (
            (theta[self.sii_parameter_index] - prior_mean) / self.sii_sigma_dex
        ) ** 2
        sensitivity = self.config["inference"].get("prior_sensitivity_normal", {})
        parameter_names = self.parameter_names
        for name, settings in sensitivity.items():
            index = parameter_names.index(name)
            value -= 0.5 * (
                (theta[index] - float(settings["mean"])) / float(settings["sigma"])
            ) ** 2
        return float(value)


def load_v406(path: Path = Path("config/likelihood_v406.yaml")) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def make_posterior_v406(observation, artifacts, config, amendment: dict, candidate: str):
    sigma = amendment["candidates"][candidate]["sii_amplitude_nuisance_sigma_dex"]
    if sigma is None:
        return FluxPosteriorV40(observation, artifacts, config)
    return FluxPosteriorV406(
        observation,
        artifacts,
        config,
        amendment["sii_amplitude_nuisance"],
        float(sigma),
    )


def posterior_parameter_names(posterior) -> list[str]:
    if isinstance(posterior, FluxPosteriorV406):
        return posterior.parameter_names
    return posterior.artifacts.features + ["ebv", "log_flux_scale"]


__all__ = [
    "FluxPosteriorV406",
    "load_v406",
    "make_posterior_v406",
    "posterior_parameter_names",
]
