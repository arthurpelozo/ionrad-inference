"""Verify scalar/vector equivalence for both IonRad v4 likelihood candidates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from inference_sampler_v33 import one_ensemble_preallocated
from inference_sampler_v34 import one_ensemble_vectorized
from inference_sampler_v40 import VectorizedFluxPosteriorV40
from inference_v3 import load_artifacts
from inference_v40 import (
    FluxPosteriorV40,
    build_flux_observation_v40,
    candidate_config,
    load_v40_amendment,
)
from provenance_v3 import atomic_replace, file_sha256


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def main() -> None:
    maximum_absolute_difference = 1e-5
    maximum_relative_difference = 1e-12
    amendment_path = Path("config/likelihood_v40.yaml")
    amendment = load_v40_amendment(amendment_path)
    base_path = Path(amendment["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    artifacts = load_artifacts(base, base_path)
    table_path = Path(amendment["observation_table"]["output"])
    row_index = 11393
    row = pd.read_csv(table_path).iloc[row_index]
    screen_path = Path(
        "runs/ionrad_v3_20260910/observation_model_v40/map_screen/map_screen_v40.json"
    )
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    maps = {
        record["candidate"]: np.asarray(record["map"], dtype=float)
        for record in screen["records"]
        if int(record["row_index"]) == row_index
    }

    rng = np.random.default_rng(20260929)
    candidate_results = {}
    accepted = True
    for candidate in amendment["candidates"]:
        config = candidate_config(base, amendment, candidate)
        observation = build_flux_observation_v40(
            row,
            artifacts,
            int(config["inference"]["minimum_usable_lines"]),
            config,
        )
        scalar = FluxPosteriorV40(observation, artifacts, config)
        vectorized = VectorizedFluxPosteriorV40(observation, artifacts, config)
        proposals = rng.uniform(
            scalar.bounds[:, 0], scalar.bounds[:, 1], size=(256, len(scalar.bounds))
        )
        proposals[0, 0] = scalar.bounds[0, 0] - 0.1
        scalar_values = np.asarray([scalar(value) for value in proposals])
        vector_values = np.asarray(vectorized(proposals))
        finite = np.isfinite(scalar_values) & np.isfinite(vector_values)
        support_equal = bool(
            np.array_equal(np.isfinite(scalar_values), np.isfinite(vector_values))
        )
        absolute = float(
            np.max(np.abs(scalar_values[finite] - vector_values[finite]))
        )
        relative = float(
            np.max(
                np.abs(scalar_values[finite] - vector_values[finite])
                / np.maximum(np.abs(scalar_values[finite]), 1.0)
            )
        )

        short = json.loads(json.dumps(config))
        sampler = short["inference"]["sampler"]
        sampler.update(
            {
                "walkers": 16,
                "check_interval_steps": 10,
                "minimum_steps": 20,
                "maximum_steps": 40,
                "minimum_acceptance_fraction": 0.0,
                "maximum_acceptance_fraction": 1.0,
            }
        )
        start = maps[candidate]
        _, scalar_chain, scalar_diagnostics = one_ensemble_preallocated(
            vectorized, start, short, 9017
        )
        _, vector_chain, vector_diagnostics = one_ensemble_vectorized(
            vectorized, start, short, 9017
        )
        chains_exact = bool(np.array_equal(scalar_chain, vector_chain))
        passed = bool(
            support_equal
            and absolute <= maximum_absolute_difference
            and relative <= maximum_relative_difference
            and chains_exact
        )
        accepted &= passed
        candidate_results[candidate] = {
            "posterior_evaluations": len(proposals),
            "finite_support_mask_equal": support_equal,
            "maximum_absolute_log_posterior_difference": absolute,
            "maximum_relative_log_posterior_difference": relative,
            "seeded_short_chain_exact": chains_exact,
            "short_chain_steps": scalar_diagnostics["steps"],
            "vector_short_chain_steps": vector_diagnostics["steps"],
            "passed": passed,
        }

    output = {
        "schema_version": 1,
        "accepted_for_v40_validation": bool(accepted),
        "row_index": row_index,
        "acceptance_thresholds": {
            "maximum_absolute_log_posterior_difference": maximum_absolute_difference,
            "maximum_relative_log_posterior_difference": maximum_relative_difference,
            "require_seeded_short_chain_exact": True,
        },
        "candidates": candidate_results,
        "provenance": {
            "likelihood_amendment_sha256": file_sha256(amendment_path),
            "base_config_sha256": file_sha256(base_path),
            "observation_table_sha256": file_sha256(table_path),
            "map_screen_sha256": file_sha256(screen_path),
            "scalar_implementation_sha256": file_sha256(Path("src/inference_v40.py")),
            "vector_implementation_sha256": file_sha256(
                Path("src/inference_sampler_v40.py")
            ),
        },
    }
    output_path = Path(
        "runs/ionrad_v3_20260910/observation_model_v40/"
        "sampler_vectorization_diagnostic_v40.json"
    )
    atomic_json(output, output_path)
    print(json.dumps(output, indent=2))
    if not accepted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
