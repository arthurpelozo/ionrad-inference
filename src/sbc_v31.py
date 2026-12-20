"""Resumable simulation-based calibration for the frozen v3.1 posterior."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kstest
import yaml

from inference_v3 import infer_row, load_artifacts
from production_grid_v2 import sha256_file
from provenance_v3 import file_sha256, verify_manifest
from synthetic_recovery_v3 import synthetic_row


def emulator_prediction(artifacts, physical: np.ndarray) -> np.ndarray:
    models = artifacts.model if isinstance(artifacts.model, (list, tuple)) else [artifacts.model]
    scaled = artifacts.x_scaler.transform(physical.reshape(1, -1))
    member = np.stack([model.predict(scaled) for model in models])
    return artifacts.y_scaler.inverse_transform(member.mean(axis=0))[0]


def draw_truth(config: dict, features: list[str], rng: np.random.Generator) -> tuple[np.ndarray, float, float]:
    physical = np.asarray([
        rng.uniform(*map(float, config["grid"]["axes"][name])) for name in features
    ])
    sigma = float(config["inference"]["ebv_halfnormal_sigma"])
    maximum = float(config["inference"]["ebv_bounds"][1])
    ebv = abs(float(rng.normal(0.0, sigma)))
    while ebv > maximum:
        ebv = abs(float(rng.normal(0.0, sigma)))
    return physical, ebv, 2.0


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def run(config: dict, config_path: Path, max_cases: int | None) -> None:
    artifacts = load_artifacts(config, config_path)
    root = Path(config["paths"]["sbc_summary"]).parent
    cases_root = root / "cases"
    cases_root.mkdir(parents=True, exist_ok=True)
    settings = config["v31_validation"]["sbc"]
    expected = int(settings["cases"])
    provenance = {
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": file_sha256(Path(config["paths"]["code_manifest"])),
        "emulator_metrics_sha256": sha256_file(Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"),
        "structural_envelope_sha256": sha256_file(Path(config["paths"]["structural_systematics_covariance"])),
    }
    pending = []
    for case_id in range(expected):
        path = cases_root / f"sbc_{case_id:04d}.json"
        reusable = False
        if path.exists():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
                reusable = previous.get("status") == "success" and previous.get("provenance") == provenance
            except (json.JSONDecodeError, OSError):
                pass
        if not reusable:
            pending.append((case_id, path))
    if max_cases is not None:
        pending = pending[:max_cases]
    for case_id, path in pending:
        seed = int(settings["seed"]) + case_id
        rng = np.random.default_rng(seed)
        physical, ebv, log_amplitude = draw_truth(config, artifacts.features, rng)
        prediction = emulator_prediction(artifacts, physical)
        grid_row = pd.Series({name: value for name, value in zip(artifacts.targets, prediction)})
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
        try:
            result = infer_row(observation, artifacts, config, seed + 1_000_000, 1)
            samples = np.asarray(result.pop("samples"), dtype=float).reshape(-1, len(truth))
            ranks = [
                int(np.sum(samples[:, index] < value))
                for index, value in enumerate(truth)
            ]
            derived_names = list(config["inference"]["derived_source_outputs"])
            age_index = artifacts.features.index("source_logAgeYr")
            z_index = artifacts.features.index("stellar_logZ_absolute")
            derived_samples = artifacts.source_interpolator.evaluate(
                samples[:, age_index], samples[:, z_index]
            )[derived_names].to_numpy(float)
            derived_truth = artifacts.source_interpolator.evaluate(
                np.asarray([physical[age_index]]), np.asarray([physical[z_index]])
            )[derived_names].to_numpy(float)[0]
            derived_ranks = [int(np.sum(derived_samples[:, index] < value)) for index, value in enumerate(derived_truth)]
            derived_result = result["derived_source"]
            record = {
                "case_id": case_id,
                "status": "success",
                "valid": bool(result["valid"]),
                "parameter_names": result["parameter_names"],
                "truth": truth.tolist(),
                "ranks": ranks,
                "posterior_draws": len(samples),
                "covered68": ((truth >= np.asarray(result["q16"])) & (truth <= np.asarray(result["q84"]))).tolist(),
                "covered95": ((truth >= np.asarray(result["q025"])) & (truth <= np.asarray(result["q975"]))).tolist(),
                "derived_names": derived_names,
                "derived_truth": derived_truth.tolist(),
                "derived_ranks": derived_ranks,
                "derived_covered68": ((derived_truth >= np.asarray(derived_result["q16"])) & (derived_truth <= np.asarray(derived_result["q84"]))).tolist(),
                "derived_covered95": ((derived_truth >= np.asarray(derived_result["q025"])) & (derived_truth <= np.asarray(derived_result["q975"]))).tolist(),
                "provenance": provenance,
            }
        except Exception as error:
            record = {"case_id": case_id, "status": "failed", "valid": False, "failure_reason": f"{type(error).__name__}: {error}", "provenance": provenance}
        atomic_json(record, path)
        print(f"sbc={case_id} status={record['status']} valid={record['valid']}", flush=True)


def summarize(config: dict, config_path: Path) -> dict:
    root = Path(config["paths"]["sbc_summary"]).parent
    settings = config["v31_validation"]["sbc"]
    expected = int(settings["cases"])
    paths = sorted((root / "cases").glob("sbc_*.json"))
    if len(paths) != expected:
        raise RuntimeError(f"SBC incomplete: {len(paths)}/{expected} case records.")
    cases = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    successful = [case for case in cases if case["status"] == "success"]
    if len(successful) != expected:
        raise RuntimeError(f"SBC has {expected - len(successful)} failed cases.")
    names = successful[0]["parameter_names"]
    ranks = np.asarray([case["ranks"] for case in successful], dtype=float)
    draws = np.asarray([case["posterior_draws"] for case in successful], dtype=float)[:, None]
    normalized = (ranks + 0.5) / (draws + 1.0)
    coverage68 = np.mean([case["covered68"] for case in successful], axis=0)
    coverage95 = np.mean([case["covered95"] for case in successful], axis=0)
    pvalues = np.asarray([kstest(normalized[:, index], "uniform").pvalue for index in range(len(names))])
    rank_gate = pvalues >= float(settings["minimum_rank_uniformity_pvalue"])
    coverage_gate = (
        (coverage68 >= float(config["recovery"]["coverage68_bounds"][0]))
        & (coverage68 <= float(config["recovery"]["coverage68_bounds"][1]))
        & (coverage95 >= float(config["recovery"]["coverage95_bounds"][0]))
        & (coverage95 <= float(config["recovery"]["coverage95_bounds"][1]))
    )
    valid_fraction = float(np.mean([case["valid"] for case in successful]))
    derived_names = successful[0]["derived_names"]
    derived_ranks = np.asarray([case["derived_ranks"] for case in successful], dtype=float)
    derived_normalized = (derived_ranks + 0.5) / (draws + 1.0)
    derived_pvalues = np.asarray([kstest(derived_normalized[:, index], "uniform").pvalue for index in range(len(derived_names))])
    derived_coverage68 = np.mean([case["derived_covered68"] for case in successful], axis=0)
    derived_coverage95 = np.mean([case["derived_covered95"] for case in successful], axis=0)
    derived_gate = (
        (derived_pvalues >= float(settings["minimum_rank_uniformity_pvalue"]))
        & (derived_coverage68 >= float(config["recovery"]["coverage68_bounds"][0]))
        & (derived_coverage68 <= float(config["recovery"]["coverage68_bounds"][1]))
        & (derived_coverage95 >= float(config["recovery"]["coverage95_bounds"][0]))
        & (derived_coverage95 <= float(config["recovery"]["coverage95_bounds"][1]))
    )
    passed = bool(valid_fraction >= float(settings["minimum_valid_fraction"]) and rank_gate.all() and coverage_gate.all() and derived_gate.all())
    summary = {
        "schema_version": 1,
        "sbc_gate_passed": passed,
        "cases": expected,
        "valid_fraction": valid_fraction,
        "parameters": {
            name: {
                "rank_uniformity_pvalue": float(pvalues[index]),
                "coverage68": float(coverage68[index]),
                "coverage95": float(coverage95[index]),
                "passed": bool(rank_gate[index] and coverage_gate[index]),
            }
            for index, name in enumerate(names)
        },
        "derived_hardness": {
            name: {
                "rank_uniformity_pvalue": float(derived_pvalues[index]),
                "coverage68": float(derived_coverage68[index]),
                "coverage95": float(derived_coverage95[index]),
                "passed": bool(derived_gate[index]),
            }
            for index, name in enumerate(derived_names)
        },
        "layers": [
            "emulator-level prior-predictive SBC (this artifact)",
            "independent same-family CLOUDY recovery",
            "out-of-family physical, DIG, and multi-HII recovery",
        ],
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": file_sha256(Path(config["paths"]["code_manifest"])),
    }
    atomic_json(summary, Path(config["paths"]["sbc_summary"]))
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit(2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "summarize", "status"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ok, detail = verify_manifest(Path(config["paths"]["code_manifest"]))
    if not ok:
        raise RuntimeError(f"Code-freeze gate failed: {detail}")
    if args.action == "run":
        run(config, config_path, args.max_cases)
    elif args.action == "summarize":
        summarize(config, config_path)
    else:
        root = Path(config["paths"]["sbc_summary"]).parent / "cases"
        print(json.dumps({"expected": int(config["v31_validation"]["sbc"]["cases"]), "completed": len(list(root.glob('sbc_*.json'))) if root.exists() else 0}, indent=2))


if __name__ == "__main__":
    main()
