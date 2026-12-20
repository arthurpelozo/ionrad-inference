"""Numerical-equivalence and timing diagnostic for the v3.4 sampler."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import inference_v3
from inference_sampler_v33 import one_ensemble_preallocated
from inference_sampler_v34 import (
    VectorizedFluxPosterior,
    one_ensemble_vectorized,
)
import sbc_v33
from synthetic_recovery_v3 import synthetic_row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument(
        "--sampler-amendment", default="config/sampler_v33.yaml"
    )
    parser.add_argument(
        "--output",
        default=(
            "runs/ionrad_v3_20260910/recovery/"
            "sampler_vectorization_diagnostic_v34.json"
        ),
    )
    parser.add_argument("--benchmark-batches", type=int, default=40)
    parser.add_argument("--chain-steps", type=int, default=1000)
    args = parser.parse_args()

    config_path = Path(args.config)
    config, _, _, _, _ = sbc_v33.load_context(
        config_path, Path(args.sampler_amendment)
    )
    artifacts = inference_v3.load_artifacts(config, config_path)
    grid = pd.read_csv(
        Path(config["paths"]["grid_root"]) / "production_grid.csv.gz"
    )
    row = grid[
        (grid.role == "validation")
        & (grid.validation_purpose == "posterior_recovery")
    ].iloc[0]
    observation_row = synthetic_row(
        row,
        artifacts.targets,
        ebv=0.2,
        log_amplitude=2.0,
        config=config,
        rng=np.random.default_rng(34001),
        structural_covariance=artifacts.structural_covariance,
    )
    observation = inference_v3.build_flux_observation(
        observation_row,
        artifacts.targets,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    scalar = inference_v3.FluxPosterior(observation, artifacts, config)
    vectorized = VectorizedFluxPosterior(observation, artifacts, config)
    start, _ = inference_v3.map_estimate(scalar, 34002)

    rng = np.random.default_rng(34003)
    proposals = rng.uniform(
        scalar.bounds[:, 0], scalar.bounds[:, 1], size=(256, len(start))
    )
    proposals[0, 0] = scalar.bounds[0, 0] - 0.1
    scalar_values = np.asarray([scalar(value) for value in proposals])
    vector_values = np.asarray(vectorized(proposals))
    finite_match = np.array_equal(
        np.isfinite(scalar_values), np.isfinite(vector_values)
    )
    finite = np.isfinite(scalar_values) & np.isfinite(vector_values)
    differences = np.abs(scalar_values[finite] - vector_values[finite])
    maximum_absolute = float(differences.max(initial=0.0))
    maximum_relative = float(
        np.max(
            differences
            / np.maximum(np.abs(scalar_values[finite]), 1.0),
            initial=0.0,
        )
    )

    walker_batch = proposals[1:49]
    started = time.perf_counter()
    for _ in range(args.benchmark_batches):
        np.asarray([scalar(value) for value in walker_batch])
    scalar_seconds = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(args.benchmark_batches):
        vectorized(walker_batch)
    vector_seconds = time.perf_counter() - started

    short = copy.deepcopy(config)
    short["inference"]["sampler"]["minimum_steps"] = args.chain_steps
    short["inference"]["sampler"]["maximum_steps"] = args.chain_steps
    scalar_flat, scalar_chain, scalar_diagnostics = one_ensemble_preallocated(
        scalar, start, short, 34004
    )
    vector_flat, vector_chain, vector_diagnostics = one_ensemble_vectorized(
        vectorized, start, short, 34004
    )
    chain_equal = np.array_equal(scalar_chain, vector_chain)
    flat_equal = np.array_equal(scalar_flat, vector_flat)
    chain_difference = float(
        np.max(np.abs(scalar_chain - vector_chain), initial=0.0)
    )

    result = {
        "schema_version": 1,
        "fixed_seed": 34001,
        "posterior_evaluations": len(proposals),
        "finite_mask_exact": bool(finite_match),
        "maximum_absolute_log_posterior_difference": maximum_absolute,
        "maximum_relative_log_posterior_difference": maximum_relative,
        "absolute_log_posterior_tolerance": 1e-5,
        "relative_log_posterior_tolerance": 1e-12,
        "posterior_equivalence_passed": bool(
            finite_match
            and maximum_absolute <= 1e-5
            and maximum_relative <= 1e-12
        ),
        "benchmark_batches": args.benchmark_batches,
        "walkers_per_batch": len(walker_batch),
        "scalar_seconds": scalar_seconds,
        "vectorized_seconds": vector_seconds,
        "speedup": scalar_seconds / max(vector_seconds, np.finfo(float).tiny),
        "chain_steps": args.chain_steps,
        "chain_exact": bool(chain_equal),
        "flat_chain_exact": bool(flat_equal),
        "maximum_chain_difference": chain_difference,
        "scalar_diagnostics": scalar_diagnostics,
        "vectorized_diagnostics": vector_diagnostics,
        "sampler_equivalence_passed": bool(
            chain_equal
            and flat_equal
            and scalar_diagnostics["steps"]
            == vector_diagnostics["steps"]
        ),
    }
    result["accepted_for_use"] = bool(
        result["posterior_equivalence_passed"]
        and result["sampler_equivalence_passed"]
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(result, indent=2))
    if not result["accepted_for_use"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
