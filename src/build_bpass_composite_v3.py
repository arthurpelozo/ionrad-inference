"""Build auditable constant-SFR BPASS spectra from burst SSP grids.

BPASS burst spectra are linear in formed stellar mass.  A constant recent star
formation history is therefore the time integral of the burst SSP spectrum.
The derived Cloudy-format grids are used as a discrete validation family, not
silently substituted for an independently released BPASS product.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_bpass_hardness_v3 import NumberStream, _open, read_header


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def integration_weights(ages: np.ndarray, duration: float) -> np.ndarray:
    """Return linear-trapezoid SSP weights for constant SFR from 0 to duration."""

    ages = np.asarray(ages, dtype=float)
    if np.any(np.diff(ages) <= 0) or duration < ages[0] or duration > ages[-1]:
        raise ValueError("Duration must lie within a strictly increasing BPASS age grid.")
    weights = np.zeros(len(ages), dtype=float)
    # BPASS starts at 1 Myr. Extend that first spectrum to zero age.
    weights[0] += ages[0]
    for index in range(1, len(ages)):
        start, end = ages[index - 1], ages[index]
        if duration <= start:
            break
        fraction = min((duration - start) / (end - start), 1.0)
        interval = end - start
        weights[index - 1] += interval * (fraction - 0.5 * fraction**2)
        weights[index] += interval * 0.5 * fraction**2
        if fraction < 1.0:
            break
    if not np.isclose(weights.sum(), duration, rtol=1e-10, atol=1e-5):
        raise AssertionError("Constant-SFR integration weights do not sum to duration.")
    return weights / duration


def _write_values(stream, values: np.ndarray, per_line: int = 5) -> None:
    values = np.asarray(values, dtype=float)
    for start in range(0, len(values), per_line):
        chunk = values[start : start + per_line]
        stream.write(("  ".join(f"{value:.8e}" for value in chunk) + "\n").encode("ascii"))


def build(input_path: Path, output_path: Path, durations_myr: list[float]) -> dict:
    durations = np.asarray(durations_myr, dtype=float) * 1e6
    with _open(input_path) as source:
        header = read_header(source)
        numbers = NumberStream(source)
        coordinates = numbers.take(header.models * header.parameters).reshape(
            header.models, header.parameters
        )
        wavelength = numbers.take(header.wavelengths)
        metallicities = np.unique(coordinates[:, 1])
        model_keys = []
        weight_by_source: list[list[tuple[int, float]]] = [[] for _ in range(header.models)]
        for logz in metallicities:
            indices = np.flatnonzero(np.isclose(coordinates[:, 1], logz, rtol=0.0, atol=1e-10))
            order = indices[np.argsort(coordinates[indices, 0])]
            ages = coordinates[order, 0]
            for duration in durations:
                weights = integration_weights(ages, float(duration))
                target_index = len(model_keys)
                model_keys.append((float(duration), float(logz)))
                for source_index, weight in zip(order, weights):
                    if weight > 0:
                        weight_by_source[int(source_index)].append((target_index, float(weight)))

        accumulated = np.zeros((len(model_keys), header.wavelengths), dtype=np.float64)
        for source_index in range(header.models):
            flux = numbers.take(header.wavelengths)
            for target_index, weight in weight_by_source[source_index]:
                accumulated[target_index] += weight * flux
            if (source_index + 1) % 100 == 0:
                print(f"Integrated {source_index + 1}/{header.models} SSP spectra.", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("wb") as target:
        # Cloudy C25 reads parameter labels with a six-character field width.
        target.write(b"  20060612\n  2\n  2\n  Dur\n  log(Z)\n")
        target.write(f"  {len(model_keys)}\n  {header.wavelengths}\n".encode("ascii"))
        target.write(b"  lambda\n")
        target.write(f"  {header.wavelength_conversion:.8e}\n".encode("ascii"))
        target.write(b"  F_lambda\n")
        target.write(f"  {header.flux_conversion:.8e}\n".encode("ascii"))
        _write_values(target, np.asarray(model_keys).reshape(-1), per_line=4)
        _write_values(target, wavelength, per_line=5)
        for index, spectrum in enumerate(accumulated):
            _write_values(target, spectrum, per_line=5)
            print(f"Wrote composite spectrum {index + 1}/{len(model_keys)}.", flush=True)
    temporary.replace(output_path)
    metadata = {
        "schema_version": 1,
        "scientific_role": "derived BPASS constant-SFR validation family",
        "input": str(input_path),
        "input_sha256": sha256(input_path),
        "output": str(output_path),
        "output_sha256": sha256(output_path),
        "durations_Myr": durations_myr,
        "metallicities": metallicities.tolist(),
        "models": len(model_keys),
        "wavelengths": header.wavelengths,
        "normalization": "time-averaged burst SSP spectrum; absolute scale is arbitrary because Cloudy fixes U",
        "integration": "piecewise-linear trapezoid in linear age",
        "youngest_age_approximation": "the BPASS 1 Myr spectrum is held constant from 0 to 1 Myr",
    }
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--durations-myr", nargs="+", type=float, default=[10.0, 30.0, 100.0])
    args = parser.parse_args()
    print(
        json.dumps(
            build(Path(args.input), Path(args.output), args.durations_myr), indent=2
        )
    )


if __name__ == "__main__":
    main()
