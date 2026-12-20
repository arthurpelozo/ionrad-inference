"""Prospective v4.0.8 DIG-mixture posterior without a free SII amplitude.

This is an ablation candidate: the coherent HII+DIG mixture replaces the
empirical common [S II] multiplier used by v4.0.6.  It remains diagnostic-only
until independent recovery, calibration, and population checks are complete.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import extinction_k
from inference_v40 import FluxPosteriorV40
from inference_v407 import dig_physical_coordinates, mix_log_ratios


class FluxPosteriorV408(FluxPosteriorV40):
    """v4.0.5 observation model plus a regularized DIG mixture fraction."""

    def __init__(
        self,
        observation,
        artifacts,
        config: dict,
        dig_settings: dict,
        dig_transform: dict,
    ):
        super().__init__(observation, artifacts, config)
        self.dig_settings = dig_settings
        self.dig_transform = dig_transform
        self.fdig_index = len(self.artifacts.features)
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
        return self.artifacts.features + [
            str(self.dig_settings["parameter_name"]),
            "ebv",
            "log_flux_scale",
        ]

    def _individual_model_fluxes(
        self, theta: np.ndarray, indices: np.ndarray
    ) -> np.ndarray:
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
        wavelengths = np.asarray(
            [
                TARGET_OBSERVATIONS[self.artifacts.targets[index]][2]
                for index in indices
            ],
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
        value -= 0.5 * (theta[self.fdig_index] / self.fdig_sigma) ** 2
        sensitivity = self.config["inference"].get(
            "prior_sensitivity_normal", {}
        )
        for name, settings in sensitivity.items():
            index = self.parameter_names.index(name)
            value -= 0.5 * (
                (theta[index] - float(settings["mean"]))
                / float(settings["sigma"])
            ) ** 2
        return float(value)


def load_v408(path: Path = Path("config/likelihood_v408.yaml")) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


__all__ = ["FluxPosteriorV408", "load_v408"]

