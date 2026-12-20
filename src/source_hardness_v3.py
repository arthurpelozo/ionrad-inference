"""Interpolate physically realized BPASS hardness coordinates for IonRad v3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree


Q_COLUMNS = [
    "Qrel_H",
    "Qrel_He",
    "Qrel_Oplus",
    "Qrel_Neplus",
    "Qrel_Heplus",
]


@dataclass
class HardnessInterpolator:
    ages: np.ndarray
    metallicities: np.ndarray
    interpolators: dict[str, RegularGridInterpolator]

    @classmethod
    def from_csv(cls, path: Path, family: str = "binary_burst"):
        frame = pd.read_csv(path)
        frame = frame[frame.family == family].copy()
        if frame.empty:
            raise ValueError(f"No BPASS hardness rows for family {family!r}.")
        ages = np.sort(frame.logAgeYr.unique())
        metallicities = np.sort(frame.stellar_logZ_absolute.unique())
        expected = len(ages) * len(metallicities)
        if len(frame) != expected:
            raise ValueError("BPASS hardness table is not a complete age-metallicity grid.")
        interpolators = {}
        for column in Q_COLUMNS:
            pivot = frame.pivot(
                index="logAgeYr", columns="stellar_logZ_absolute", values=column
            ).reindex(index=ages, columns=metallicities)
            if pivot.isna().any().any() or (pivot.to_numpy() <= 0).any():
                raise ValueError(f"Invalid photon-rate grid for {column}.")
            interpolators[column] = RegularGridInterpolator(
                (ages, metallicities),
                np.log10(pivot.to_numpy(float)),
                bounds_error=True,
            )
        return cls(ages=ages, metallicities=metallicities, interpolators=interpolators)

    def evaluate(self, log_age: np.ndarray, stellar_logz: np.ndarray) -> pd.DataFrame:
        log_age, stellar_logz = np.broadcast_arrays(
            np.asarray(log_age, dtype=float), np.asarray(stellar_logz, dtype=float)
        )
        points = np.column_stack((log_age.ravel(), stellar_logz.ravel()))
        logq = {name: self.interpolators[name](points) for name in Q_COLUMNS}
        return pd.DataFrame(
            {
                "h_He": logq["Qrel_He"] - logq["Qrel_H"],
                "h_Oplus": logq["Qrel_Oplus"] - logq["Qrel_H"],
                "h_Neplus": logq["Qrel_Neplus"] - logq["Qrel_H"],
                "h_Heplus": logq["Qrel_Heplus"] - logq["Qrel_H"],
            }
        )


def tied_stellar_logz(
    oh12: np.ndarray,
    offset: np.ndarray,
    solar_oh12: float = 8.6902,
    stellar_solar_z: float = 0.02,
) -> np.ndarray:
    return np.log10(stellar_solar_z) + (np.asarray(oh12) - solar_oh12) + np.asarray(offset)


@dataclass
class SourceSupport:
    center: np.ndarray
    scale: np.ndarray
    tree: cKDTree
    acceptance_distance: float

    def distance(self, oh12: float, h_he: float, h_oplus: float) -> float:
        point = (np.asarray([oh12, h_he, h_oplus]) - self.center) / self.scale
        return float(self.tree.query(point, k=1)[0])

    def contains(self, oh12: float, h_he: float, h_oplus: float) -> bool:
        return self.distance(oh12, h_he, h_oplus) <= self.acceptance_distance


@dataclass
class HardnessSupport:
    center: np.ndarray
    scale: np.ndarray
    tree: cKDTree
    acceptance_distance: float

    def distance(self, h_he: float, h_oplus: float) -> float:
        point = (np.asarray([h_he, h_oplus]) - self.center) / self.scale
        return float(self.tree.query(point, k=1)[0])

    def contains(self, h_he: float, h_oplus: float) -> bool:
        return self.distance(h_he, h_oplus) <= self.acceptance_distance


def build_hardness_support(
    interpolator: HardnessInterpolator,
    age_bounds: tuple[float, float],
    stellar_logz_bounds: tuple[float, float],
    samples_per_axis: int = 151,
) -> tuple[pd.DataFrame, HardnessSupport]:
    ages = np.linspace(*age_bounds, samples_per_axis)
    metallicities = np.linspace(*stellar_logz_bounds, samples_per_axis)
    aa, zz = np.meshgrid(ages, metallicities, indexing="ij")
    hardness = interpolator.evaluate(aa.ravel(), zz.ravel())
    frame = pd.DataFrame(
        {
            "source_logAgeYr": aa.ravel(),
            "stellar_logZ_absolute": zz.ravel(),
            **{name: hardness[name].to_numpy() for name in hardness},
        }
    )
    coordinates = frame[["h_He", "h_Oplus"]].to_numpy(float)
    center = coordinates.mean(axis=0)
    scale = np.maximum(coordinates.std(axis=0, ddof=1), 1e-8)
    normalized = (coordinates - center) / scale
    tree = cKDTree(normalized)
    nearest = tree.query(normalized, k=2)[0][:, 1]
    acceptance = 1.5 * float(np.quantile(nearest, 0.999))
    return frame, HardnessSupport(center, scale, tree, acceptance)


def build_source_support(
    interpolator: HardnessInterpolator,
    oh_bounds: tuple[float, float],
    age_bounds: tuple[float, float],
    offset_bounds: tuple[float, float],
    solar_oh12: float = 8.6902,
    stellar_solar_z: float = 0.02,
    samples_per_axis: int = 31,
) -> tuple[pd.DataFrame, SourceSupport]:
    oh = np.linspace(*oh_bounds, samples_per_axis)
    age = np.linspace(*age_bounds, samples_per_axis)
    offset = np.linspace(*offset_bounds, samples_per_axis)
    oo, aa, dd = np.meshgrid(oh, age, offset, indexing="ij")
    stellar_logz = tied_stellar_logz(oo, dd, solar_oh12, stellar_solar_z)
    valid = (
        (stellar_logz >= interpolator.metallicities.min())
        & (stellar_logz <= interpolator.metallicities.max())
    )
    hardness = interpolator.evaluate(aa[valid], stellar_logz[valid])
    frame = pd.DataFrame(
        {
            "oh12": oo[valid],
            "source_logAgeYr": aa[valid],
            "stellar_logZ_offset": dd[valid],
            "stellar_logZ_absolute": stellar_logz[valid],
            **{name: hardness[name].to_numpy() for name in hardness},
        }
    )
    coordinates = frame[["oh12", "h_He", "h_Oplus"]].to_numpy(float)
    center = coordinates.mean(axis=0)
    scale = np.maximum(coordinates.std(axis=0, ddof=1), 1e-8)
    normalized = (coordinates - center) / scale
    tree = cKDTree(normalized)
    # The support threshold is set from the 99.9th percentile nearest-neighbour
    # spacing of the dense physical map, with a small interpolation margin.
    nearest = tree.query(normalized, k=2)[0][:, 1]
    acceptance = 1.5 * float(np.quantile(nearest, 0.999))
    return frame, SourceSupport(center, scale, tree, acceptance)


__all__ = [
    "HardnessInterpolator",
    "HardnessSupport",
    "SourceSupport",
    "build_source_support",
    "build_hardness_support",
    "tied_stellar_logz",
]
