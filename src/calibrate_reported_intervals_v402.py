"""Cross-fit and freeze conformal scale factors for reported v4 intervals.

This is a post-v4.0.1 repair of interval calibration, not a new posterior fit.
The two disjoint sets of independent CLOUDY models are used symmetrically: a
factor learned on one fold is evaluated only on the other fold.  The deployed
factor is the conservative maximum of the two fold-specific factors.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.stats import binomtest

from calibrate_hardness_intervals_v40 import asymmetric_score
from confirm_hardness_v401 import collect_records as collect_confirmation_records
from provenance_v3 import atomic_replace, file_sha256
from recovery_v40 import collect_records as collect_recovery_records


QUANTILES = {
    0.68: ("q16", "q84"),
    0.95: ("q025", "q975"),
}


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def finite_sample_factor(scores: list[float], target: float) -> tuple[float, int]:
    if not scores:
        raise ValueError("At least one calibration score is required.")
    ordered = np.sort(np.asarray(scores, dtype=float))
    if not np.isfinite(ordered).all():
        raise ValueError("Calibration scores must be finite.")
    rank = min(int(math.ceil((len(ordered) + 1) * target)), len(ordered))
    return max(1.0, float(ordered[rank - 1])), rank


def scaled_bounds(
    median: float,
    lower: float,
    upper: float,
    factor: float,
    support: tuple[float, float],
) -> tuple[float, float]:
    if factor < 1.0:
        raise ValueError("Intervals may not be shrunk by calibration.")
    low = median - factor * max(median - lower, 0.0)
    high = median + factor * max(upper - median, 0.0)
    return max(float(support[0]), low), min(float(support[1]), high)


def holm_rejections(pvalues: dict[str, float], alpha: float) -> dict[str, bool]:
    """Return Holm step-down rejections while preserving every named test."""
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    rejected = {name: False for name in pvalues}
    total = len(ordered)
    for index, (name, value) in enumerate(ordered):
        threshold = alpha / (total - index)
        if value > threshold:
            break
        rejected[name] = True
    return rejected


def valid_folds(settings: dict) -> tuple[list[dict], list[dict], dict]:
    _, _, recovery_records = collect_recovery_records(Path(settings["recovery_config"]))
    fold_a = [
        record
        for record in recovery_records
        if record["status"] == "success"
        and record["valid"]
        and int(record["replicate"]) == 0
    ]
    _, _, _, confirmation_records = collect_confirmation_records(
        Path(settings["confirmation_config"])
    )
    fold_b = [
        record
        for record in confirmation_records
        if record["status"] == "success" and record["valid"]
    ]
    ids_a = {str(record["model_id"]) for record in fold_a}
    ids_b = {str(record["model_id"]) for record in fold_b}
    if len(ids_a) != len(fold_a) or len(ids_b) != len(fold_b):
        raise RuntimeError("Each fold must contain at most one record per CLOUDY model.")
    overlap = sorted(ids_a & ids_b)
    return fold_a, fold_b, {
        "fold_a_valid": len(fold_a),
        "fold_b_valid": len(fold_b),
        "pooled_valid": len(fold_a) + len(fold_b),
        "model_overlap": overlap,
    }


def output_specifications(settings: dict, base: dict) -> list[dict[str, Any]]:
    physical_support = {
        name: tuple(map(float, base["grid"]["axes"][name]))
        for name in settings["method"]["catalog_physical_outputs"]
        if name != "ebv"
    }
    physical_support["ebv"] = tuple(map(float, base["inference"]["ebv_bounds"]))
    specs = [
        {
            "name": name,
            "kind": "physical_parameter",
            "support": physical_support[name],
            "maximum_absolute_median_bias": float(
                base["recovery"]["maximum_absolute_median_bias"][name]
            ),
        }
        for name in settings["method"]["catalog_physical_outputs"]
    ]
    specs.extend(
        {
            "name": name,
            "kind": "derived_hardness",
            "support": tuple(map(float, base["grid"]["derived_hardness_bounds"][name])),
            "maximum_absolute_median_bias": float(
                base["recovery"]["maximum_absolute_median_derived_hardness_bias"][name]
            ),
        }
        for name in settings["method"]["conditional_catalog_hardness_outputs"]
    )
    return specs


def values(record: dict, spec: dict) -> dict[str, float]:
    if spec["kind"] == "physical_parameter":
        index = record["result"]["parameter_names"].index(spec["name"])
        truth = float(record["truth"][index])
        source = record["result"]
    else:
        index = record["derived_names"].index(spec["name"])
        truth = float(record["derived_truth"][index])
        source = record["result"]["derived_source"]
    return {
        "truth": truth,
        **{
            label: float(source[label][index])
            for label in ("q025", "q16", "q50", "q84", "q975")
        },
    }


def scores(records: list[dict], spec: dict, level: float) -> list[float]:
    low_label, high_label = QUANTILES[level]
    result = []
    for record in records:
        item = values(record, spec)
        result.append(
            asymmetric_score(
                item["truth"], item["q50"], item[low_label], item[high_label]
            )
        )
    return result


def evaluate(records: list[dict], spec: dict, level: float, factor: float) -> dict:
    low_label, high_label = QUANTILES[level]
    covered, raw_widths, calibrated_widths = [], [], []
    for record in records:
        item = values(record, spec)
        low, high = scaled_bounds(
            item["q50"], item[low_label], item[high_label], factor, spec["support"]
        )
        covered.append(low <= item["truth"] <= high)
        raw_widths.append(item[high_label] - item[low_label])
        calibrated_widths.append(high - low)
    count = int(np.sum(covered))
    total = len(covered)
    pvalue = float(binomtest(count, total, level, alternative="less").pvalue)
    return {
        "covered": count,
        "total": total,
        "coverage": float(count / total),
        "one_sided_pvalue_against_nominal_undercoverage": pvalue,
        "median_raw_width": float(np.median(raw_widths)),
        "median_calibrated_width": float(np.median(calibrated_widths)),
        "median_calibrated_to_raw_width_ratio": float(
            np.median(np.asarray(calibrated_widths) / np.asarray(raw_widths))
        ),
    }


def pooled_cross_fitted(
    fold_a: list[dict],
    fold_b: list[dict],
    spec: dict,
    level: float,
    factor_a: float,
    factor_b: float,
) -> dict:
    # Factor A is learned on A and evaluated on B; factor B is the converse.
    evaluations = {
        "fold_a_evaluated_with_factor_from_fold_b": evaluate(
            fold_a, spec, level, factor_b
        ),
        "fold_b_evaluated_with_factor_from_fold_a": evaluate(
            fold_b, spec, level, factor_a
        ),
    }
    count = sum(item["covered"] for item in evaluations.values())
    total = sum(item["total"] for item in evaluations.values())
    widths_raw, widths_cal = [], []
    for records, factor in ((fold_a, factor_b), (fold_b, factor_a)):
        low_label, high_label = QUANTILES[level]
        for record in records:
            item = values(record, spec)
            low, high = scaled_bounds(
                item["q50"], item[low_label], item[high_label], factor, spec["support"]
            )
            widths_raw.append(item[high_label] - item[low_label])
            widths_cal.append(high - low)
    return {
        "covered": count,
        "total": total,
        "coverage": float(count / total),
        "one_sided_pvalue_against_nominal_undercoverage": float(
            binomtest(count, total, level, alternative="less").pvalue
        ),
        "median_raw_width": float(np.median(widths_raw)),
        "median_calibrated_width": float(np.median(widths_cal)),
        "median_calibrated_to_raw_width_ratio": float(
            np.median(np.asarray(widths_cal) / np.asarray(widths_raw))
        ),
        "fold_evaluations": evaluations,
    }


def calibrate(settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    fold_a, fold_b, fold_integrity = valid_folds(settings)
    levels = [float(value) for value in settings["method"]["coverage_levels"]]
    output_results = {}
    pvalues = {}
    for spec in output_specifications(settings, base):
        fold_values = {
            "fold_a": [values(record, spec) for record in fold_a],
            "fold_b": [values(record, spec) for record in fold_b],
        }
        pooled_bias = float(
            np.median(
                [
                    item["q50"] - item["truth"]
                    for group in fold_values.values()
                    for item in group
                ]
            )
        )
        level_results = {}
        for level in levels:
            factor_a, rank_a = finite_sample_factor(scores(fold_a, spec, level), level)
            factor_b, rank_b = finite_sample_factor(scores(fold_b, spec, level), level)
            cross_fitted = pooled_cross_fitted(
                fold_a, fold_b, spec, level, factor_a, factor_b
            )
            key = f"{spec['name']}@{level}"
            pvalues[key] = cross_fitted[
                "one_sided_pvalue_against_nominal_undercoverage"
            ]
            level_results[str(level)] = {
                "factor_learned_on_fold_a": factor_a,
                "factor_learned_on_fold_b": factor_b,
                "fold_a_order_statistic_rank_one_based": rank_a,
                "fold_b_order_statistic_rank_one_based": rank_b,
                "deployment_scale_factor": max(factor_a, factor_b),
                "cross_fitted_validation": cross_fitted,
            }
        output_results[spec["name"]] = {
            "kind": spec["kind"],
            "support": list(spec["support"]),
            "pooled_raw_median_bias": pooled_bias,
            "maximum_absolute_median_bias": spec[
                "maximum_absolute_median_bias"
            ],
            "bias_passed": abs(pooled_bias)
            <= spec["maximum_absolute_median_bias"],
            "levels": level_results,
        }

    alpha = float(settings["gate"]["undercoverage_familywise_alpha"])
    rejected = holm_rejections(pvalues, alpha)
    lower_by_level = {
        0.68: float(settings["gate"]["minimum_cross_fitted_coverage68"]),
        0.95: float(settings["gate"]["minimum_cross_fitted_coverage95"]),
    }
    maximum_factor = float(settings["gate"]["maximum_deployment_scale_factor"])
    maximum_width_ratio = float(
        settings["gate"]["maximum_median_cross_fitted_to_raw_width_ratio"]
    )
    for name, result in output_results.items():
        for level_text, item in result["levels"].items():
            level = float(level_text)
            key = f"{name}@{level}"
            validation = item["cross_fitted_validation"]
            item["cross_fitted_empirical_coverage_passed"] = (
                validation["coverage"] >= lower_by_level[level]
            )
            item["holm_undercoverage_rejected"] = rejected[key]
            item["undercoverage_test_passed"] = not rejected[key]
            item["deployment_scale_factor_passed"] = (
                item["deployment_scale_factor"] <= maximum_factor
            )
            item["efficiency_passed"] = (
                validation["median_calibrated_to_raw_width_ratio"]
                <= maximum_width_ratio
            )
        result["interval_gate_passed"] = bool(
            result["bias_passed"]
            and all(
                item[criterion]
                for item in result["levels"].values()
                for criterion in (
                    "cross_fitted_empirical_coverage_passed",
                    "undercoverage_test_passed",
                    "deployment_scale_factor_passed",
                    "efficiency_passed",
                )
            )
        )

    minimum_fold = int(settings["gate"]["minimum_valid_models_per_fold"])
    integrity_passed = bool(
        fold_integrity["fold_a_valid"] >= minimum_fold
        and fold_integrity["fold_b_valid"] >= minimum_fold
        and not fold_integrity["model_overlap"]
    )
    passed = bool(
        integrity_passed
        and output_results
        and all(value["interval_gate_passed"] for value in output_results.values())
    )
    output = {
        "schema_version": 1,
        "reported_interval_calibration_gate_passed": passed,
        "v401_independent_confirmation_gate_remains_failed": True,
        "method": settings["method"],
        "gate": settings["gate"],
        "fold_integrity": {**fold_integrity, "passed": integrity_passed},
        "outputs": output_results,
        "multiple_testing": {
            "family": "all reported outputs at both coverage levels",
            "tests": len(pvalues),
            "correction": "Holm",
            "familywise_alpha": alpha,
            "one_sided_undercoverage_pvalues": pvalues,
            "rejected": rejected,
            "any_undercoverage_rejected": any(rejected.values()),
        },
        "catalog_recipe": {
            "center": "unchanged posterior median",
            "scale_factors": {
                name: {
                    level: item["deployment_scale_factor"]
                    for level, item in result["levels"].items()
                }
                for name, result in output_results.items()
            },
            "clip_to_support": {
                name: result["support"] for name, result in output_results.items()
            },
            "raw_posterior_quantiles_must_also_be_retained": True,
            "label": "cross-validated conformal marginal-coverage interval",
            "not_a_Bayesian_credible_interval": True,
        },
        "interpretation": {
            **settings["interpretation"],
            "upper_coverage_is_reported_but_not_a_gate": True,
            "deployment_is_authorized_only_for_outputs_whose_interval_gate_passed": True,
            "hardness_still_requires_per_galaxy_information_gain_and_shrinkage": True,
        },
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "base_config_sha256": file_sha256(base_path),
            "recovery_config_sha256": file_sha256(Path(settings["recovery_config"])),
            "confirmation_config_sha256": file_sha256(
                Path(settings["confirmation_config"])
            ),
            "recovery_summary_sha256": file_sha256(
                Path(settings["recovery_summary"])
            ),
            "confirmation_summary_sha256": file_sha256(
                Path(settings["confirmation_summary"])
            ),
            "diagnostic_summary_sha256": file_sha256(
                Path(settings["diagnostic_summary"])
            ),
            "calibration_code_sha256": file_sha256(
                Path("src/calibrate_reported_intervals_v402.py")
            ),
        },
    }
    atomic_json(output, Path(settings["output"]))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/uncertainty_calibration_v402.yaml")
    parser.add_argument("--no-fail", action="store_true")
    args = parser.parse_args()
    result = calibrate(Path(args.config))
    print(json.dumps(result, indent=2))
    if not args.no_fail and not result["reported_interval_calibration_gate_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
