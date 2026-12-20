"""Equivalent blackbody temperature for an integrated photon hardness ratio.

The returned quantity is an interpretive re-expression of hardness.  It is
not a stellar effective-temperature measurement.
"""

from __future__ import annotations

import numpy as np


BOLTZMANN_EV_PER_K = 8.617333262e-5


def photon_integral(x: np.ndarray, terms: int = 500) -> np.ndarray:
    """Evaluate integral_x^infinity t^2/(exp(t)-1) dt by an exponential series."""
    x = np.asarray(x, dtype=float)
    n = np.arange(1, int(terms) + 1, dtype=float)
    flat = x.ravel()[:, None]
    values = np.sum(
        np.exp(-flat * n[None, :])
        * (
            flat**2 / n[None, :]
            + 2.0 * flat / n[None, :] ** 2
            + 2.0 / n[None, :] ** 3
        ),
        axis=1,
    )
    return values.reshape(x.shape)


def log10_photon_ratio(
    temperature_k: np.ndarray,
    numerator_threshold_ev: float,
    denominator_threshold_ev: float = 13.598,
) -> np.ndarray:
    """Log10 Q(>E_num)/Q(>E_den) for a Planck spectrum."""
    temperature_k = np.asarray(temperature_k, dtype=float)
    if np.any(temperature_k <= 0):
        raise ValueError("Blackbody temperature must be positive.")
    numerator_x = numerator_threshold_ev / (BOLTZMANN_EV_PER_K * temperature_k)
    denominator_x = denominator_threshold_ev / (BOLTZMANN_EV_PER_K * temperature_k)
    return np.log10(photon_integral(numerator_x) / photon_integral(denominator_x))


class EquivalentTemperatureInterpolator:
    """Monotonic inversion of a blackbody photon-ratio hardness coordinate."""

    def __init__(
        self,
        numerator_threshold_ev: float,
        denominator_threshold_ev: float = 13.598,
        minimum_temperature_k: float = 15000.0,
        maximum_temperature_k: float = 200000.0,
        grid_points: int = 5000,
    ):
        self.numerator_threshold_ev = float(numerator_threshold_ev)
        self.denominator_threshold_ev = float(denominator_threshold_ev)
        self.temperature_grid = np.linspace(
            float(minimum_temperature_k), float(maximum_temperature_k), int(grid_points)
        )
        self.hardness_grid = log10_photon_ratio(
            self.temperature_grid,
            self.numerator_threshold_ev,
            self.denominator_threshold_ev,
        )
        if not np.all(np.diff(self.hardness_grid) > 0):
            raise RuntimeError("The blackbody hardness grid is not monotonic.")

    def evaluate(self, log10_hardness: np.ndarray) -> np.ndarray:
        values = np.asarray(log10_hardness, dtype=float)
        if np.any(values < self.hardness_grid[0]) or np.any(
            values > self.hardness_grid[-1]
        ):
            raise ValueError("Hardness lies outside the equivalent-temperature grid.")
        return np.interp(values, self.hardness_grid, self.temperature_grid)


__all__ = [
    "BOLTZMANN_EV_PER_K",
    "EquivalentTemperatureInterpolator",
    "log10_photon_ratio",
    "photon_integral",
]

