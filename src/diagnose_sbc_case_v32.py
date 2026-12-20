"""Reproduce one frozen v3.1 SBC case while retaining sampler diagnostics."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from inference_v3 import infer_row, load_artifacts
from provenance_v3 import verify_manifest
from sbc_v31 import draw_truth, emulator_prediction
from synthetic_recovery_v3 import synthetic_row
from validate_grid_domain_v32 import verify_amendment


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def reproduce_case(config: dict, config_path: Path, case_id: int) -> dict:
    artifacts = load_artifacts(config, config_path)
    settings = config["v31_validation"]["sbc"]
    expected = int(settings["cases"])
    if not 0 <= case_id < expected:
        raise ValueError(f"case-id must be between 0 and {expected - 1}.")

    seed = int(settings["seed"]) + case_id
    rng = np.random.default_rng(seed)
    physical, ebv, log_amplitude = draw_truth(config, artifacts.features, rng)
    prediction = emulator_prediction(artifacts, physical)
    grid_row = pd.Series(
        {name: value for name, value in zip(artifacts.targets, prediction)}
    )
    recovery_config = json.loads(json.dumps(config))
    recovery_config["recovery"]["missing_line_probability"] = 0.0
    scaled = artifacts.x_scaler.transform(physical.reshape(1, -1))[0]
    nearest = int(artifacts.local_feature_tree.query(scaled, k=1)[1])
    shrinkage = float(artifacts.local_covariance_global_shrinkage)
    total_model_covariance = (
        (1.0 - shrinkage) * artifacts.local_covariances[nearest]
        + shrinkage * artifacts.residual_covariance
        + artifacts.structural_covariance
    )
    observation = synthetic_row(
        grid_row,
        artifacts.targets,
        ebv,
        log_amplitude,
        recovery_config,
        rng,
        structural_covariance=total_model_covariance,
    )
    truth = np.concatenate((physical, [ebv, log_amplitude]))
    result = infer_row(observation, artifacts, config, seed + 1_000_000, 1)
    samples = np.asarray(result.pop("samples"), dtype=float).reshape(-1, len(truth))
    result["case_id"] = case_id
    result["truth"] = truth.tolist()
    result["ranks"] = [
        int(np.sum(samples[:, index] < value))
        for index, value in enumerate(truth)
    ]
    result["posterior_draws"] = int(len(samples))
    result["nearest_local_covariance_training_index"] = nearest

    previous_path = (
        Path(config["paths"]["sbc_summary"]).parent
        / "cases"
        / f"sbc_{case_id:04d}.json"
    )
    if previous_path.exists():
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        previous_truth = np.asarray(previous.get("truth", []), dtype=float)
        previous_ranks = previous.get("ranks")
        result["reproduction_checks"] = {
            "truth_matches_existing_record": bool(
                previous_truth.shape == truth.shape
                and np.array_equal(previous_truth, truth)
            ),
            "ranks_match_existing_record": previous_ranks == result["ranks"],
            "valid_matches_existing_record": previous.get("valid") == result["valid"],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--amendment", default="config/observable_domain_v32.yaml")
    parser.add_argument("--case-id", type=int, default=0)
    parser.add_argument(
        "--maximum-steps",
        type=int,
        help="In-memory sampler ceiling for a documented convergence test.",
    )
    parser.add_argument("--output")
    args = parser.parse_args()

    config_path = Path(args.config)
    amendment_path = Path(args.amendment)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_ok, base_detail = verify_manifest(Path(config["paths"]["code_manifest"]))
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    amendment_ok, amendment_detail = verify_amendment(
        Path(amendment["amendment_manifest"])
    )
    if not base_ok or not amendment_ok:
        raise RuntimeError(
            "Frozen-code provenance failed: "
            f"base={base_detail}; amendment={amendment_detail}"
        )

    original_maximum_steps = int(
        config["inference"]["sampler"]["maximum_steps"]
    )
    if args.maximum_steps is not None:
        if args.maximum_steps < original_maximum_steps:
            raise ValueError("The diagnostic ceiling cannot be lower than the frozen value.")
        config["inference"]["sampler"]["maximum_steps"] = args.maximum_steps

    result = reproduce_case(config, config_path, args.case_id)
    result["sampler_ceiling_diagnostic"] = {
        "frozen_maximum_steps": original_maximum_steps,
        "tested_maximum_steps": int(
            config["inference"]["sampler"]["maximum_steps"]
        ),
        "posterior_or_prior_changed": False,
    }
    output = Path(args.output) if args.output else (
        Path(config["paths"]["sbc_summary"]).parent
        / "diagnostics"
        / f"sbc_{args.case_id:04d}_diagnostic.json"
    )
    atomic_json(result, output)
    print(json.dumps({
        "output": str(output),
        "case_id": args.case_id,
        "valid": result["valid"],
        "diagnostics": result["diagnostics"],
        "reproduction_checks": result.get("reproduction_checks"),
    }, indent=2))


if __name__ == "__main__":
    main()
