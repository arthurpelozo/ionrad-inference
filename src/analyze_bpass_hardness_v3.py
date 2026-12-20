"""Characterize BPASS ionizing hardness without running a Cloudy nebula.

The Cloudy-format BPASS files are close to 1 GB each after decompression.  This
module reads them as a stream (including directly from ``.xz``), integrates
photon rates above physically relevant thresholds, and writes a small table
that can be audited before choosing an inference coordinate.
"""

from __future__ import annotations

import argparse
import json
import lzma
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.stats import spearmanr


THRESHOLDS_EV = {
    "H": 13.5984,
    "He": 24.5874,
    "Oplus": 35.1211,
    # Ne+ -> Ne++ is directly relevant to the fitted [Ne III] 3869 line.
    # It was absent from the original three-ratio dimensionality audit and is
    # retained in v3.1 specifically to diagnose source-SED collisions.
    "Neplus": 40.9620,
    "Heplus": 54.4178,
}
HC_EV_ANGSTROM = 12398.419843320026


class NumberStream:
    """Buffered numeric token reader for a large ASCII stream."""

    def __init__(self, stream, chunk_bytes: int = 4 * 1024 * 1024):
        self.stream = stream
        self.chunk_bytes = chunk_bytes
        self.carry = b""
        self.values = np.empty(0, dtype=float)
        self.eof = False

    def _fill(self) -> None:
        raw = self.stream.read(self.chunk_bytes)
        if not raw:
            self.eof = True
            complete, self.carry = self.carry, b""
        else:
            data = self.carry + raw
            split = max(data.rfind(b" "), data.rfind(b"\n"), data.rfind(b"\t"))
            if split < 0:
                self.carry = data
                return
            complete, self.carry = data[: split + 1], data[split + 1 :]
        if complete.strip():
            parsed = np.fromstring(complete.decode("ascii"), sep=" ")
            self.values = (
                parsed
                if self.values.size == 0
                else np.concatenate((self.values, parsed))
            )

    def take(self, count: int) -> np.ndarray:
        while self.values.size < count and not self.eof:
            self._fill()
        if self.values.size < count:
            raise EOFError(f"Needed {count} values, only {self.values.size} remain.")
        answer = self.values[:count].copy()
        self.values = self.values[count:].copy()
        return answer


@dataclass(frozen=True)
class BpassHeader:
    version: int
    dimensions: int
    parameters: int
    labels: tuple[str, ...]
    models: int
    wavelengths: int
    wavelength_type: str
    wavelength_conversion: float
    flux_type: str
    flux_conversion: float


def _open(path: Path):
    return lzma.open(path, "rb") if path.suffix.lower() == ".xz" else path.open("rb")


def _line(stream) -> str:
    value = stream.readline()
    if not value:
        raise EOFError("Unexpected end of BPASS header.")
    return value.decode("ascii").strip()


def read_header(stream) -> BpassHeader:
    version = int(_line(stream))
    dimensions = int(_line(stream))
    parameters = int(_line(stream))
    labels = tuple(_line(stream) for _ in range(parameters))
    header = BpassHeader(
        version=version,
        dimensions=dimensions,
        parameters=parameters,
        labels=labels,
        models=int(_line(stream)),
        wavelengths=int(_line(stream)),
        wavelength_type=_line(stream),
        wavelength_conversion=float(_line(stream)),
        flux_type=_line(stream),
        flux_conversion=float(_line(stream)),
    )
    if header.version != 20060612:
        raise ValueError(f"Unsupported Cloudy stellar-grid version {header.version}.")
    if header.parameters != 2 or header.labels not in {
        ("Age", "log(Z)"),
        ("Duration", "log(Z)"),
        ("Dur", "log(Z)"),
    }:
        raise ValueError(f"Unexpected BPASS parameterization: {header.labels}.")
    if header.wavelength_type != "lambda" or header.flux_type not in {"F_lambda", "H_lambda"}:
        raise ValueError("Hardness integration expects wavelength and per-wavelength flux.")
    return header


def photon_integral(wavelength: np.ndarray, flux: np.ndarray, threshold_ev: float) -> float:
    limit = HC_EV_ANGSTROM / threshold_ev
    mask = np.isfinite(flux) & (flux > 0.0) & (wavelength <= limit)
    if mask.sum() < 2:
        return 0.0
    x = wavelength[mask]
    y = flux[mask] * x
    order = np.argsort(x)
    # Constants common to all thresholds cancel in hardness ratios.
    return float(abs(np.trapezoid(y[order], x[order])))


def analyze_file(path: Path, family: str) -> tuple[pd.DataFrame, dict]:
    rows: list[dict] = []
    with _open(path) as stream:
        header = read_header(stream)
        numbers = NumberStream(stream)
        coordinates = numbers.take(header.models * header.parameters).reshape(
            header.models, header.parameters
        )
        wavelength = numbers.take(header.wavelengths) * header.wavelength_conversion
        if not np.isfinite(wavelength).all() or np.unique(wavelength).size != wavelength.size:
            raise ValueError("Invalid or repeated BPASS wavelength grid.")
        for index, (age, logz) in enumerate(coordinates):
            flux = numbers.take(header.wavelengths) * header.flux_conversion
            q = {
                name: photon_integral(wavelength, flux, threshold)
                for name, threshold in THRESHOLDS_EV.items()
            }
            if q["H"] <= 0 or any(value < 0 for value in q.values()):
                raise ValueError(f"Non-positive ionizing integral for model {index}.")
            rows.append(
                {
                    "family": family,
                    "source_index": index,
                    "source_time_label": header.labels[0],
                    "age_yr": age,
                    "logAgeYr": np.log10(age),
                    "stellar_logZ_absolute": logz,
                    **{f"Qrel_{name}": value for name, value in q.items()},
                    **{
                        f"h_{name}": np.log10(
                            max(value, np.finfo(float).tiny) / q["H"]
                        )
                        for name, value in q.items()
                        if name != "H"
                    },
                }
            )
    frame = pd.DataFrame(rows)
    metadata = {
        "path": str(path),
        "family": family,
        "header": header.__dict__,
        "rows": len(frame),
        "age_range_yr": [float(frame.age_yr.min()), float(frame.age_yr.max())],
        "stellar_logZ_range": [
            float(frame.stellar_logZ_absolute.min()),
            float(frame.stellar_logZ_absolute.max()),
        ],
    }
    return frame, metadata


def continuous_sfh_hardness(frame: pd.DataFrame, durations: list[float]) -> pd.DataFrame:
    """Integrate burst photon rates for a constant SFR up to each duration."""

    rows = []
    q_columns = [f"Qrel_{name}" for name in THRESHOLDS_EV]
    for (family, logz), group in frame.groupby(["family", "stellar_logZ_absolute"]):
        group = group.sort_values("age_yr")
        ages = group.age_yr.to_numpy(float)
        # BPASS begins at 1 Myr.  The youngest bin is extended to zero; its
        # contribution and this approximation are explicitly recorded.
        integration_ages = np.concatenate(([0.0], ages))
        cumulative = {}
        for column in q_columns:
            values = group[column].to_numpy(float)
            extended = np.concatenate(([values[0]], values))
            cumulative[column] = cumulative_trapezoid(
                extended, integration_ages, initial=0.0
            )
        for duration in durations:
            if duration < ages.min() or duration > ages.max():
                raise ValueError(f"SFH duration {duration} lies outside the BPASS age grid.")
            q = {
                name: float(np.interp(duration, integration_ages, cumulative[f"Qrel_{name}"]))
                for name in THRESHOLDS_EV
            }
            rows.append(
                {
                    "family": f"{family}_constant_sfr",
                    "parent_family": family,
                    "duration_yr": duration,
                    "logDurationYr": np.log10(duration),
                    "stellar_logZ_absolute": logz,
                    **{f"Qrel_{name}": value for name, value in q.items()},
                    **{
                        f"h_{name}": np.log10(
                            max(value, np.finfo(float).tiny) / q["H"]
                        )
                        for name, value in q.items()
                        if name != "H"
                    },
                    "youngest_bin_extrapolated_to_zero_yr": True,
                }
            )
    return pd.DataFrame(rows)


def dimensionality_summary(frame: pd.DataFrame) -> dict:
    labels = set(frame.get("source_time_label", pd.Series(["Age"])).astype(str))
    if labels == {"Age"}:
        ionizing = frame[(frame.logAgeYr >= 6.0) & (frame.logAgeYr <= 7.0)].copy()
        sample_definition = "burst spectra with 6.0 <= logAgeYr <= 7.0"
    else:
        ionizing = frame.copy()
        sample_definition = "all supplied composite-SFH durations"
    columns = ["h_He", "h_Oplus", "h_Neplus", "h_Heplus"]
    clean = ionizing.replace([np.inf, -np.inf], np.nan).dropna(subset=columns)
    matrix = clean[columns].to_numpy(float)
    standardized = (matrix - matrix.mean(axis=0)) / np.maximum(
        matrix.std(axis=0, ddof=1), 1e-12
    )
    singular = np.linalg.svd(standardized, full_matrices=False, compute_uv=False)
    variance = singular**2
    explained = variance / variance.sum()
    correlations = {}
    monotonic_failures = 0
    for (family, logz), group in clean.groupby(["family", "stellar_logZ_absolute"]):
        group = group.sort_values("logAgeYr")
        rho = (
            float(spearmanr(group.logAgeYr, group.h_Oplus).statistic)
            if len(group) >= 2
            else np.nan
        )
        correlations[f"{family}|{logz:.6f}"] = rho
        differences = np.diff(group.h_Oplus.to_numpy(float))
        if np.any(differences > 0) and np.any(differences < 0):
            monotonic_failures += 1
    return {
        "sample_definition": sample_definition,
        "rows": len(clean),
        "features": columns,
        "pca_explained_variance_fraction": explained.tolist(),
        "pca_interpretation": (
            "Descriptive variance of four integrated photon ratios only; it is "
            "not a sufficiency test for the full SED or for Cloudy line predictions."
        ),
        "raw_hHe_hOplus_sufficiency_claim_allowed": False,
        "spearman_logAge_h_Oplus_by_family_and_logZ": correlations,
        "nonmonotonic_family_metallicity_tracks": monotonic_failures,
        "tracks_tested": len(correlations),
        "one_coordinate_adequate_at_99pct_variance": bool(explained[0] >= 0.99),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--single", required=True)
    parser.add_argument("--binary-family", default="binary_burst")
    parser.add_argument("--single-family", default="single_burst")
    parser.add_argument(
        "--out-root", default="runs/ionrad_v3_20260910/validation/source_hardness"
    )
    parser.add_argument(
        "--continuous-durations-myr", nargs="+", type=float, default=[10.0, 30.0, 100.0]
    )
    args = parser.parse_args()
    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    frames = []
    metadata = []
    for path, family in (
        (Path(args.binary), args.binary_family),
        (Path(args.single), args.single_family),
    ):
        frame, value = analyze_file(path, family)
        frames.append(frame)
        metadata.append(value)
        print(f"Analyzed {len(frame)} spectra from {family}.", flush=True)
    burst = pd.concat(frames, ignore_index=True)
    source_is_burst = all(value["header"]["labels"][0] == "Age" for value in metadata)
    continuous = (
        continuous_sfh_hardness(
            burst, [value * 1e6 for value in args.continuous_durations_myr]
        )
        if source_is_burst
        else pd.DataFrame()
    )
    burst.to_csv(root / "bpass_burst_hardness.csv", index=False)
    if not continuous.empty:
        continuous.to_csv(root / "bpass_constant_sfr_hardness.csv", index=False)
    summary = {
        "schema_version": 1,
        "scientific_role": "pre-Cloudy BPASS hardness and dimensionality audit",
        "thresholds_eV": THRESHOLDS_EV,
        "inputs": metadata,
        "dimensionality": dimensionality_summary(burst),
        "continuous_sfh": {
            "durations_Myr": args.continuous_durations_myr,
            "construction": (
                "time integral of burst SSP photon rates at constant SFR"
                if source_is_burst
                else "not repeated because the supplied files are already composite"
            ),
            "youngest_age_approximation": "the 1 Myr BPASS value is extended from 0 to 1 Myr",
            "rows": len(continuous),
        },
    }
    (root / "hardness_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
