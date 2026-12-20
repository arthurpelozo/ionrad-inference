"""Numerically audit posterior-predictive covariances from the v4.1.0 reference stage.

This is a read-only diagnostic: it reconstructs nominal flux covariances for a
deterministic subset of the saved equal-weight posterior samples and records
symmetry, eigenvalue, and Cholesky diagnostics.  It never changes case records
or posterior samples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inference_sampler_v406 import VectorizedFluxPosteriorV406
from inference_v3 import load_artifacts
from inference_v40 import build_flux_observation_v40
from run_reference_stage1000_v410 import load_context, sample_path
from screen_observation_model_v40 import required_columns
from screen_observation_model_v405 import atomic_json


def audit(settings_path: Path, draws_per_case: int) -> dict:
    (
        settings,
        base_path,
        base,
        config,
        amendment406,
        sigma,
        _,
        rows,
        _,
        provenance,
    ) = load_context(settings_path)
    artifacts = load_artifacts(config, base_path)
    observations = pd.read_csv(
        Path(amendment406["observation_table"]["output"]),
        usecols=required_columns(list(base["emulator"]["targets"])),
    )

    matrices = 0
    nonfinite = 0
    cholesky_failures = 0
    negative_eigenvalues = 0
    materially_negative_eigenvalues = 0
    worst_relative_minimum_eigenvalue = np.inf
    worst_absolute_minimum_eigenvalue = np.inf
    maximum_relative_asymmetry = 0.0
    affected_cases: set[int] = set()

    for row in rows.itertuples(index=False):
        order = int(row.analysis_order)
        row_index = int(row.row_index)
        observed = observations.iloc[row_index]
        observation = build_flux_observation_v40(
            observed,
            artifacts,
            int(config["inference"]["minimum_usable_lines"]),
            config,
        )
        posterior = VectorizedFluxPosteriorV406(
            observation,
            artifacts,
            config,
            amendment406["sii_amplitude_nuisance"],
            sigma,
        )
        archive = np.load(sample_path(Path(settings["output_root"]), order, row_index))
        samples = np.asarray(archive["samples"], dtype=float)
        count = min(draws_per_case, len(samples))
        indices = np.linspace(0, len(samples) - 1, count, dtype=int)
        for theta in samples[indices]:
            model = posterior.model_fluxes(theta)
            covariance = posterior._nominal_covariance(theta, model)
            matrices += 1
            if not np.isfinite(covariance).all():
                nonfinite += 1
                affected_cases.add(order)
                continue
            scale = max(float(np.max(np.abs(np.diag(covariance)))), np.finfo(float).tiny)
            asymmetry = float(np.max(np.abs(covariance - covariance.T)) / scale)
            maximum_relative_asymmetry = max(maximum_relative_asymmetry, asymmetry)
            symmetric = (covariance + covariance.T) / 2.0
            minimum = float(np.linalg.eigvalsh(symmetric)[0])
            relative = minimum / scale
            worst_absolute_minimum_eigenvalue = min(
                worst_absolute_minimum_eigenvalue, minimum
            )
            worst_relative_minimum_eigenvalue = min(
                worst_relative_minimum_eigenvalue, relative
            )
            if minimum < 0.0:
                negative_eigenvalues += 1
                affected_cases.add(order)
            if relative < -1e-10:
                materially_negative_eigenvalues += 1
                affected_cases.add(order)
            try:
                np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError:
                cholesky_failures += 1
                affected_cases.add(order)

    result = {
        "schema_version": 1,
        "scientific_role": "read-only numerical covariance audit of v4.1.0 posterior predictive draws",
        "reference_provenance": provenance,
        "cases": len(rows),
        "draws_per_case": draws_per_case,
        "covariance_matrices": matrices,
        "nonfinite_matrices": nonfinite,
        "cholesky_failures": cholesky_failures,
        "negative_eigenvalue_matrices": negative_eigenvalues,
        "materially_negative_eigenvalue_matrices_relative_below_minus_1e_10": materially_negative_eigenvalues,
        "worst_absolute_minimum_eigenvalue": worst_absolute_minimum_eigenvalue,
        "worst_relative_minimum_eigenvalue": worst_relative_minimum_eigenvalue,
        "maximum_relative_asymmetry": maximum_relative_asymmetry,
        "affected_analysis_orders": sorted(affected_cases),
        "passed": bool(
            nonfinite == 0
            and cholesky_failures == 0
            and materially_negative_eigenvalues == 0
        ),
        "interpretation": (
            "Tiny negative eigenvalues above the material threshold are floating-point "
            "roundoff only; any Cholesky failure or relative eigenvalue below -1e-10 fails."
        ),
    }
    output = (
        Path(settings["output_root"])
        / "reference_stage1000_covariance_audit_v410.json"
    )
    atomic_json(result, output)
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/reference_stage1000_v410.yaml")
    parser.add_argument("--draws-per-case", type=int, default=64)
    args = parser.parse_args()
    if args.draws_per_case <= 0:
        raise ValueError("draws-per-case must be positive")
    result = audit(Path(args.config), args.draws_per_case)
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
