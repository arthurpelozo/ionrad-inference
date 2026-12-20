"""Prospective v4.0.7 HII plus DIG mixture posterior.

This candidate extends v4.0.6 with a non-reportable DIG Hbeta-fraction
nuisance.  The secondary component follows the same deterministic transform
used to construct the preregistered DIG recovery spectra.  It is a screening
model until independent recovery and covariance calibration are complete.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import extinction_k
from inference_v406 import FluxPosteriorV406


def mix_log_ratios(
    hii_log_ratios: np.ndarray,
    dig_log_ratios: np.ndarray,
    dig_hbeta_fraction: float,
) -> np.ndarray:
    """Mix component ratios when ``f`` is the DIG fraction of total Hbeta."""

    fraction = float(dig_hbeta_fraction)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("The DIG Hbeta fraction must be in [0, 1].")
    return np.log10(
        (1.0 - fraction) * 10.0 ** np.asarray(hii_log_ratios, dtype=float)
        + fraction * 10.0 ** np.asarray(dig_log_ratios, dtype=float)
    )


def dig_physical_coordinates(
    physical: np.ndarray,
    feature_names: list[str],
    physical_bounds: np.ndarray,
    transform: dict,
) -> np.ndarray:
    """Apply the frozen v3.1 DIG-component transform inside emulator support."""

    value = np.asarray(physical, dtype=float).copy()
    logu = feature_names.index("logU")
    density = feature_names.index("lognH")
    age = feature_names.index("source_logAgeYr")
    value[logu] = np.clip(
        value[logu] + float(transform["logU_offset_dex"]),
        physical_bounds[logu, 0],
        physical_bounds[logu, 1],
    )
    value[density] = float(transform["lognH"])
    value[age] = np.clip(
        value[age] + float(transform["source_logAgeYr_offset_dex"]),
        physical_bounds[age, 0],
        physical_bounds[age, 1],
    )
    return value


class FluxPosteriorV407(FluxPosteriorV406):
    """v4.0.6 plus a regularized, non-reportable DIG mixture fraction."""

    def __init__(
        self,
        observation,
        artifacts,
        config: dict,
        sii_settings: dict,
        sii_sigma_dex: float,
        dig_settings: dict,
        dig_transform: dict,
    ):
        super().__init__(
            observation,
            artifacts,
            config,
            sii_settings,
            sii_sigma_dex,
        )
        self.dig_settings = dig_settings
        self.dig_transform = dig_transform
        self.fdig_index = len(self.bounds) - 2
        self.bounds = np.insert(
            self.bounds,
            self.fdig_index,
            np.asarray(dig_settings["bounds"], dtype=float),
            axis=0,
        )
        self.fdig_sigma = float(dig_settings["prior_sigma"])
        if self.fdig_sigma <= 0:
            raise ValueError("The fDIG prior sigma must be positive.")

    @property
    def parameter_names(self) -> list[str]:
        return (
            self.artifacts.features
            + [
                str(self.sii_settings["parameter_name"]),
                str(self.dig_settings["parameter_name"]),
                "ebv",
                "log_flux_scale",
            ]
        )

    def _individual_model_fluxes(self, theta: np.ndarray, indices: np.ndarray) -> np.ndarray:
        physical_count = len(self.artifacts.features)
        physical = np.asarray(theta[:physical_count], dtype=float)
        hii_log = self.predict_log_ratios(physical)
        dig_physical = dig_physical_coordinates(
            physical,
            self.artifacts.features,
            self.bounds[:physical_count],
            self.dig_transform,
        )
        dig_log = self.predict_log_ratios(dig_physical)
        selected_log = mix_log_ratios(
            hii_log[indices],
            dig_log[indices],
            float(theta[self.fdig_index]),
        )
        selected_log = selected_log.copy()
        sii_multiplier = float(theta[self.sii_parameter_index])
        for position, target_index in enumerate(indices):
            if int(target_index) in self.sii_target_indices:
                selected_log[position] += sii_multiplier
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
        sii_mean = float(self.sii_settings.get("prior_mean_dex", 0.0))
        value -= 0.5 * (
            (theta[self.sii_parameter_index] - sii_mean) / self.sii_sigma_dex
        ) ** 2
        value -= 0.5 * (theta[self.fdig_index] / self.fdig_sigma) ** 2
        sensitivity = self.config["inference"].get("prior_sensitivity_normal", {})
        for name, settings in sensitivity.items():
            index = self.parameter_names.index(name)
            value -= 0.5 * (
                (theta[index] - float(settings["mean"])) / float(settings["sigma"])
            ) ** 2
        return float(value)


def load_v407(path: Path = Path("config/likelihood_v407.yaml")) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


__all__ = [
    "FluxPosteriorV407",
    "dig_physical_coordinates",
    "load_v407",
    "mix_log_ratios",
]

