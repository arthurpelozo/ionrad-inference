"""Reweight the exact v4.0.8 pilot to broader fDIG priors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from benchmark_samplers_v404 import weighted_quantile
from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


def log_prior_kernel(fdig: np.ndarray, settings: dict) -> np.ndarray:
    family = settings["family"]
    if family == "half_normal_truncated_at_bounds":
        sigma = float(settings["sigma"])
        return -0.5 * (np.asarray(fdig, dtype=float) / sigma) ** 2
    if family == "uniform":
        return np.zeros_like(fdig, dtype=float)
    raise ValueError(f"Unsupported prior family {family!r}.")


def normalized_importance_weights(
    fdig: np.ndarray, source_sigma: float, alternative: dict
) -> tuple[np.ndarray, float]:
    source = -0.5 * (np.asarray(fdig, dtype=float) / source_sigma) ** 2
    log_weight = log_prior_kernel(fdig, alternative) - source
    log_weight -= np.max(log_weight)
    weight = np.exp(log_weight)
    weight /= np.sum(weight)
    ess = float(1.0 / np.sum(weight**2))
    return weight, ess


def summarize(settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    source_summary_path = Path(settings["source_summary"])
    source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))
    if source_summary.get("fits") != 16:
        raise RuntimeError("The exact DIG source pilot is not complete.")
    root = Path(settings["source_root"])
    candidate = str(settings["candidate"])
    case_paths = sorted((root / "cases").glob(f"*_{candidate}.json"))
    if len(case_paths) != 8:
        raise RuntimeError(f"Expected 8 v4.0.8 cases, found {len(case_paths)}.")

    records = []
    for path in case_paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "success":
            raise RuntimeError(f"Non-success source record: {path}.")
        sample_path = Path(record["sample_file"])
        if file_sha256(sample_path) != record["sample_file_sha256"]:
            raise RuntimeError(f"Sample hash mismatch: {sample_path}.")
        samples = np.asarray(np.load(sample_path)["samples"], dtype=float)
        names = record["posterior"]["parameter_names"]
        records.append((record, samples, names, path, sample_path))

    primary = ["oh12", "logU", "logNO", "ebv"]
    alternatives = {
        "source_halfnormal_sigma0p20": {
            "family": "half_normal_truncated_at_bounds",
            "sigma": float(settings["source_fDIG_prior_sigma"]),
        },
        **settings["alternative_priors"],
    }
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "diagnostic_only": True,
        "candidate": candidate,
        "priors": {},
        "minimum_importance_effective_sample_size": int(
            settings["minimum_importance_effective_sample_size"]
        ),
        "production_authorized": False,
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "source_config_sha256": file_sha256(Path(settings["source_config"])),
            "source_summary_sha256": file_sha256(source_summary_path),
            "script_sha256": file_sha256(Path(__file__)),
            "source_case_sha256": {
                path.name: file_sha256(path) for _, _, _, path, _ in records
            },
            "source_sample_sha256": {
                sample.name: file_sha256(sample) for _, _, _, _, sample in records
            },
        },
    }
    minimum_ess = int(settings["minimum_importance_effective_sample_size"])
    for label, prior in alternatives.items():
        case_rows = []
        for record, samples, names, _, _ in records:
            fdig_index = names.index("fDIG")
            weights, ess = normalized_importance_weights(
                samples[:, fdig_index],
                float(settings["source_fDIG_prior_sigma"]),
                prior,
            )
            row = {
                "case_id": record["case_id"],
                "family": record["family"],
                "importance_effective_sample_size": ess,
                "importance_ess_passed": bool(ess >= minimum_ess),
                "parameters": {},
            }
            for name in [*primary, "fDIG"]:
                index = names.index(name)
                quantiles = weighted_quantile(
                    samples[:, index], weights, [0.025, 0.16, 0.5, 0.84, 0.975]
                )
                truth = (
                    float(record["truth"][name])
                    if name != "fDIG"
                    else float(record["truth"]["fDIG"])
                )
                row["parameters"][name] = {
                    "q025": float(quantiles[0]),
                    "q16": float(quantiles[1]),
                    "q50": float(quantiles[2]),
                    "q84": float(quantiles[3]),
                    "q975": float(quantiles[4]),
                    "truth": truth,
                }
            case_rows.append(row)

        family_metrics = {}
        for family in ("same_family", "DIG"):
            selected = [row for row in case_rows if row["family"] == family]
            metrics = {
                "cases": len(selected),
                "minimum_importance_effective_sample_size": float(
                    min(row["importance_effective_sample_size"] for row in selected)
                ),
                "all_importance_ess_passed": bool(
                    all(row["importance_ess_passed"] for row in selected)
                ),
                "parameters": {},
            }
            for name in [*primary, "fDIG"]:
                values = [row["parameters"][name] for row in selected]
                biases = [value["q50"] - value["truth"] for value in values]
                metrics["parameters"][name] = {
                    "median_bias": float(np.median(biases)),
                    "median_absolute_bias": float(np.median(np.abs(biases))),
                    "median_q50": float(np.median([value["q50"] for value in values])),
                    "median_68pct_width": float(
                        np.median([value["q84"] - value["q16"] for value in values])
                    ),
                    "coverage68": int(
                        np.sum(
                            [
                                value["q16"] <= value["truth"] <= value["q84"]
                                for value in values
                            ]
                        )
                    ),
                    "coverage95": int(
                        np.sum(
                            [
                                value["q025"] <= value["truth"] <= value["q975"]
                                for value in values
                            ]
                        )
                    ),
                }
            family_metrics[family] = metrics
        result["priors"][label] = {
            "definition": prior,
            "family_metrics": family_metrics,
            "case_rows": case_rows,
        }

    dig_logu = {
        label: value["family_metrics"]["DIG"]["parameters"]["logU"]
        for label, value in result["priors"].items()
    }
    result["decision_metrics"] = {
        "DIG_logU_by_prior": dig_logu,
        "logU_is_prior_robust_at_fDIG0p40": bool(
            all(metric["median_absolute_bias"] <= 0.30 for metric in dig_logu.values())
            and all(metric["coverage95"] == 4 for metric in dig_logu.values())
        ),
    }
    atomic_json(result, Path(settings["output"]))
    print(json.dumps(result["decision_metrics"], indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/dig_prior_sensitivity_v409.yaml")
    args = parser.parse_args()
    summarize(Path(args.config))


if __name__ == "__main__":
    main()

