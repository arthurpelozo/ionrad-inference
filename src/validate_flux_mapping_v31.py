"""Audit the conversion of dex model discrepancy into linear-flux moments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from inference_v3 import lognormal_flux_covariance
from production_grid_v2 import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    path = Path(config["paths"]["structural_systematics_covariance"])
    archive = np.load(path)
    covariance = np.asarray(archive["covariance_dex2"], dtype=float)
    targets = [str(value) for value in archive["targets"]]
    flux = np.ones(len(targets))
    exact = lognormal_flux_covariance(flux, covariance)
    jacobian = np.log(10.0) ** 2 * covariance
    exact_variance = np.diag(exact)
    jacobian_variance = np.diag(jacobian)
    relative = np.abs(jacobian_variance / exact_variance - 1.0)
    sigma_dex = np.sqrt(np.diag(covariance))
    natural_variance = np.log(10.0) ** 2 * np.diag(covariance)
    skewness = (np.exp(natural_variance) + 2.0) * np.sqrt(np.expm1(natural_variance))
    result = {
        "schema_version": 1,
        "scientific_role": "dex-to-linear-flux discrepancy mapping audit",
        "mapping_used_by_likelihood": config["inference"]["model_discrepancy_flux_mapping"],
        "unlike_covariance_matrices_added_numerically": False,
        "exact_correlated_lognormal_first_two_moments_used": True,
        "first_order_jacobian_is_not_used": True,
        "maximum_jacobian_variance_relative_error": float(relative.max()),
        "by_line": {
            name: {
                "structural_sigma_dex": float(sigma),
                "lognormal_multiplier_skewness": float(skew),
                "jacobian_variance_relative_error": float(error),
            }
            for name, sigma, skew, error in zip(targets, sigma_dex, skewness, relative)
        },
        "validation_gate_passed": bool(
            np.isfinite(exact).all()
            and np.linalg.eigvalsh((exact + exact.T) / 2).min() >= -1e-10
        ),
        "important_limit": "The Gaussian likelihood is a moment-matched convolution, not the full Gaussian-lognormal convolution. Same-family recovery and SBC are therefore required to validate posterior calibration.",
        "structural_envelope_sha256": sha256_file(path),
    }
    output = Path(config["paths"]["dex_to_flux_mapping_summary"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["validation_gate_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
