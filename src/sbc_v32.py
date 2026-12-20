"""Resumable SBC with the documented v3.2 sampler-ceiling amendment."""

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
from sbc_v31 import draw_truth, emulator_prediction
from synthetic_recovery_v3 import synthetic_row
from validate_grid_domain_v32 import verify_amendment


SAMPLER_AMENDMENT_FILES = (
    "config/sampler_v32.yaml",
    "src/sbc_v32.py",
    "src/run_sbc_parallel_v32.py",
    "src/diagnose_sbc_case_v32.py",
    "runs/ionrad_v3_20260910/recovery/sbc/diagnostics/sbc_0000_diagnostic.json",
    "runs/ionrad_v3_20260910/recovery/sbc/diagnostics/sbc_0000_extended_ceiling.json",
)


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def verify_sampler_manifest(path: Path) -> tuple[bool, dict]:
    if not path.is_file():
        return False, {"missing_sampler_manifest": str(path)}
    frozen = json.loads(path.read_text(encoding="utf-8"))
    differences = {}
    for name in SAMPLER_AMENDMENT_FILES:
        item = Path(name)
        actual = file_sha256(item) if item.is_file() else None
        expected = frozen.get("files", {}).get(name)
        if actual != expected:
            differences[name] = {"frozen": expected, "actual": actual}
    extra = sorted(
        set(frozen.get("files", {})) - set(SAMPLER_AMENDMENT_FILES)
    )
    return not differences and not extra, {
        "differences": differences,
        "extra": extra,
    }


def load_context(
    config_path: Path,
    sampler_amendment_path: Path,
) -> tuple[dict, dict, Path]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_ok, base_detail = verify_manifest(Path(config["paths"]["code_manifest"]))
    sampler_amendment = yaml.safe_load(
        sampler_amendment_path.read_text(encoding="utf-8")
    )
    if Path(sampler_amendment["base_config"]) != config_path:
        raise RuntimeError("Sampler amendment does not point to the requested base config.")
    domain_path = Path(sampler_amendment["domain_amendment"])
    domain_amendment = yaml.safe_load(domain_path.read_text(encoding="utf-8"))
    domain_ok, domain_detail = verify_amendment(
        Path(domain_amendment["amendment_manifest"])
    )
    sampler_manifest_path = Path(sampler_amendment["sampler_manifest"])
    sampler_ok, sampler_detail = verify_sampler_manifest(sampler_manifest_path)
    if not base_ok or not domain_ok or not sampler_ok:
        raise RuntimeError(
            "Frozen provenance failed: "
            f"base={base_detail}; domain={domain_detail}; sampler={sampler_detail}"
        )

    configured = int(config["inference"]["sampler"]["maximum_steps"])
    diagnosed = int(
        sampler_amendment["diagnostic_basis"]["frozen_maximum_steps"]
    )
    if configured != diagnosed:
        raise RuntimeError(
            f"Frozen maximum_steps changed unexpectedly: {configured} != {diagnosed}."
        )
    override = int(sampler_amendment["sampler_override"]["maximum_steps"])
    if override <= configured:
        raise RuntimeError("Sampler amendment must only extend the convergence ceiling.")
    config["inference"]["sampler"]["maximum_steps"] = override
    return config, sampler_amendment, sampler_manifest_path


def provenance_record(
    config: dict,
    config_path: Path,
    sampler_amendment_path: Path,
    sampler_manifest_path: Path,
) -> dict:
    return {
        "base_config_sha256": sha256_file(config_path),
        "base_code_manifest_sha256": file_sha256(
            Path(config["paths"]["code_manifest"])
        ),
        "emulator_metrics_sha256": sha256_file(
            Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"
        ),
        "structural_envelope_sha256": sha256_file(
            Path(config["paths"]["structural_systematics_covariance"])
        ),
        "sampler_amendment_sha256": sha256_file(sampler_amendment_path),
        "sampler_manifest_sha256": file_sha256(sampler_manifest_path),
    }


def run(
    config: dict,
    config_path: Path,
    sampler_amendment_path: Path,
    sampler_manifest_path: Path,
    max_cases: int | None,
    worker_index: int,
    worker_count: int,
) -> None:
    if worker_count < 1 or not 0 <= worker_index < worker_count:
        raise ValueError("worker-index must satisfy 0 <= index < worker-count.")
    artifacts = load_artifacts(config, config_path)
    root = Path(config["paths"]["sbc_summary"]).parent
    cases_root = root / "cases"
    cases_root.mkdir(parents=True, exist_ok=True)
    settings = config["v31_validation"]["sbc"]
    expected = int(settings["cases"])
    provenance = provenance_record(
        config,
        config_path,
        sampler_amendment_path,
        sampler_manifest_path,
    )
    pending = []
    for case_id in range(worker_index, expected, worker_count):
        path = cases_root / f"sbc_{case_id:04d}.json"
        reusable = False
        if path.exists():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
                reusable = (
                    previous.get("status") == "success"
                    and previous.get("provenance") == provenance
                )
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
        try:
            result = infer_row(observation, artifacts, config, seed + 1_000_000, 1)
            samples = np.asarray(result.pop("samples"), dtype=float).reshape(
                -1, len(truth)
            )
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
                np.asarray([physical[age_index]]),
                np.asarray([physical[z_index]]),
            )[derived_names].to_numpy(float)[0]
            derived_ranks = [
                int(np.sum(derived_samples[:, index] < value))
                for index, value in enumerate(derived_truth)
            ]
            derived_result = result["derived_source"]
            record = {
                "schema_version": 2,
                "case_id": case_id,
                "status": "success",
                "valid": bool(result["valid"]),
                "parameter_names": result["parameter_names"],
                "truth": truth.tolist(),
                "ranks": ranks,
                "posterior_draws": len(samples),
                "covered68": (
                    (truth >= np.asarray(result["q16"]))
                    & (truth <= np.asarray(result["q84"]))
                ).tolist(),
                "covered95": (
                    (truth >= np.asarray(result["q025"]))
                    & (truth <= np.asarray(result["q975"]))
                ).tolist(),
                "derived_names": derived_names,
                "derived_truth": derived_truth.tolist(),
                "derived_ranks": derived_ranks,
                "derived_covered68": (
                    (derived_truth >= np.asarray(derived_result["q16"]))
                    & (derived_truth <= np.asarray(derived_result["q84"]))
                ).tolist(),
                "derived_covered95": (
                    (derived_truth >= np.asarray(derived_result["q025"]))
                    & (derived_truth <= np.asarray(derived_result["q975"]))
                ).tolist(),
                "sampler_diagnostics": result["diagnostics"],
                "restart_consistency_passed": result[
                    "restart_consistency_passed"
                ],
                "sampler_maximum_steps": int(
                    config["inference"]["sampler"]["maximum_steps"]
                ),
                "provenance": provenance,
            }
        except Exception as error:
            record = {
                "schema_version": 2,
                "case_id": case_id,
                "status": "failed",
                "valid": False,
                "failure_reason": f"{type(error).__name__}: {error}",
                "sampler_maximum_steps": int(
                    config["inference"]["sampler"]["maximum_steps"]
                ),
                "provenance": provenance,
            }
        atomic_json(record, path)
        print(
            f"sbc={case_id} status={record['status']} valid={record['valid']}",
            flush=True,
        )


def summarize(
    config: dict,
    config_path: Path,
    sampler_amendment_path: Path,
    sampler_manifest_path: Path,
) -> dict:
    root = Path(config["paths"]["sbc_summary"]).parent
    settings = config["v31_validation"]["sbc"]
    expected = int(settings["cases"])
    paths = sorted((root / "cases").glob("sbc_*.json"))
    if len(paths) != expected:
        raise RuntimeError(f"SBC incomplete: {len(paths)}/{expected} case records.")
    cases = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    provenance = provenance_record(
        config,
        config_path,
        sampler_amendment_path,
        sampler_manifest_path,
    )
    mismatched = [
        case.get("case_id")
        for case in cases
        if case.get("provenance") != provenance
    ]
    if mismatched:
        raise RuntimeError(
            f"SBC contains {len(mismatched)} records from another provenance."
        )
    successful = [case for case in cases if case["status"] == "success"]
    if len(successful) != expected:
        raise RuntimeError(f"SBC has {expected - len(successful)} failed cases.")

    names = successful[0]["parameter_names"]
    ranks = np.asarray([case["ranks"] for case in successful], dtype=float)
    draws = np.asarray(
        [case["posterior_draws"] for case in successful], dtype=float
    )[:, None]
    normalized = (ranks + 0.5) / (draws + 1.0)
    coverage68 = np.mean([case["covered68"] for case in successful], axis=0)
    coverage95 = np.mean([case["covered95"] for case in successful], axis=0)
    pvalues = np.asarray(
        [kstest(normalized[:, index], "uniform").pvalue for index in range(len(names))]
    )
    rank_gate = pvalues >= float(settings["minimum_rank_uniformity_pvalue"])
    coverage_gate = (
        (coverage68 >= float(config["recovery"]["coverage68_bounds"][0]))
        & (coverage68 <= float(config["recovery"]["coverage68_bounds"][1]))
        & (coverage95 >= float(config["recovery"]["coverage95_bounds"][0]))
        & (coverage95 <= float(config["recovery"]["coverage95_bounds"][1]))
    )
    valid_fraction = float(np.mean([case["valid"] for case in successful]))
    derived_names = successful[0]["derived_names"]
    derived_ranks = np.asarray(
        [case["derived_ranks"] for case in successful], dtype=float
    )
    derived_normalized = (derived_ranks + 0.5) / (draws + 1.0)
    derived_pvalues = np.asarray(
        [
            kstest(derived_normalized[:, index], "uniform").pvalue
            for index in range(len(derived_names))
        ]
    )
    derived_coverage68 = np.mean(
        [case["derived_covered68"] for case in successful], axis=0
    )
    derived_coverage95 = np.mean(
        [case["derived_covered95"] for case in successful], axis=0
    )
    derived_gate = (
        (derived_pvalues >= float(settings["minimum_rank_uniformity_pvalue"]))
        & (derived_coverage68 >= float(config["recovery"]["coverage68_bounds"][0]))
        & (derived_coverage68 <= float(config["recovery"]["coverage68_bounds"][1]))
        & (derived_coverage95 >= float(config["recovery"]["coverage95_bounds"][0]))
        & (derived_coverage95 <= float(config["recovery"]["coverage95_bounds"][1]))
    )
    passed = bool(
        valid_fraction >= float(settings["minimum_valid_fraction"])
        and rank_gate.all()
        and coverage_gate.all()
        and derived_gate.all()
    )
    summary = {
        "schema_version": 2,
        "sbc_gate_passed": passed,
        "cases": expected,
        "valid_fraction": valid_fraction,
        "sampler_maximum_steps": int(
            config["inference"]["sampler"]["maximum_steps"]
        ),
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
        "provenance": provenance,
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
    parser.add_argument("--sampler-amendment", default="config/sampler_v32.yaml")
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    args = parser.parse_args()

    config_path = Path(args.config)
    sampler_amendment_path = Path(args.sampler_amendment)
    config, _, sampler_manifest_path = load_context(
        config_path, sampler_amendment_path
    )
    if args.action == "run":
        run(
            config,
            config_path,
            sampler_amendment_path,
            sampler_manifest_path,
            args.max_cases,
            args.worker_index,
            args.worker_count,
        )
    elif args.action == "summarize":
        summarize(
            config,
            config_path,
            sampler_amendment_path,
            sampler_manifest_path,
        )
    else:
        root = Path(config["paths"]["sbc_summary"]).parent / "cases"
        print(
            json.dumps(
                {
                    "expected": int(config["v31_validation"]["sbc"]["cases"]),
                    "completed": len(list(root.glob("sbc_*.json")))
                    if root.exists()
                    else 0,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
