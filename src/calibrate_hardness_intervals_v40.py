"""Freeze cluster-aware conformal scale factors for v4 hardness intervals."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from provenance_v3 import atomic_replace, file_sha256
from recovery_v40 import collect_records


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def asymmetric_score(
    truth: float, median: float, lower: float, upper: float
) -> float:
    tiny = np.finfo(float).tiny
    if truth <= median:
        return float((median - truth) / max(median - lower, tiny))
    return float((truth - median) / max(upper - median, tiny))


def conformal_factor(scores: list[float], target: float, never_shrink: bool) -> tuple[float, int]:
    ordered = np.sort(np.asarray(scores, dtype=float))
    rank = min(int(math.ceil((len(ordered) + 1) * target)), len(ordered))
    value = float(ordered[rank - 1])
    if never_shrink:
        value = max(1.0, value)
    return value, rank


def calibrated_bounds(
    median: float, lower: float, upper: float, factor: float
) -> tuple[float, float]:
    return (
        float(median - factor * (median - lower)),
        float(median + factor * (upper - median)),
    )


def calibrate(settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    recovery_path = Path(settings["recovery_config"])
    recovery_settings, _, records = collect_records(recovery_path)
    valid = [record for record in records if record["status"] == "success" and record["valid"]]
    method = settings["method"]
    requested = list(method["calibrated_outputs"])
    levels = [float(value) for value in method["coverage_levels"]]
    never_shrink = bool(method["never_shrink_original_interval"])
    labels = {
        0.68: ("q16", "q84"),
        0.95: ("q025", "q975"),
    }
    unknown = set(levels) - set(labels)
    if unknown:
        raise ValueError(f"Unsupported interval levels: {sorted(unknown)}")

    factors = {}
    for name in requested:
        by_model: dict[str, dict[float, list[float]]] = {}
        for record in valid:
            index = record["derived_names"].index(name)
            result = record["result"]["derived_source"]
            truth = float(record["derived_truth"][index])
            median = float(result["q50"][index])
            model = str(record["model_id"])
            by_model.setdefault(model, {level: [] for level in levels})
            for level in levels:
                low_label, high_label = labels[level]
                score = asymmetric_score(
                    truth,
                    median,
                    float(result[low_label][index]),
                    float(result[high_label][index]),
                )
                by_model[model][level].append(score)
        item = {"calibration_clusters": len(by_model), "levels": {}}
        for level in levels:
            cluster_scores = [
                max(values[level]) for values in by_model.values() if values[level]
            ]
            factor, rank = conformal_factor(cluster_scores, level, never_shrink)
            covered_cases = 0
            for record in valid:
                index = record["derived_names"].index(name)
                result = record["result"]["derived_source"]
                truth = float(record["derived_truth"][index])
                median = float(result["q50"][index])
                low_label, high_label = labels[level]
                lower, upper = calibrated_bounds(
                    median,
                    float(result[low_label][index]),
                    float(result[high_label][index]),
                    factor,
                )
                covered_cases += int(lower <= truth <= upper)
            item["levels"][str(level)] = {
                "scale_factor": factor,
                "finite_sample_order_statistic_rank_one_based": rank,
                "cluster_scores": len(cluster_scores),
                "calibration_case_coverage_after_scaling": covered_cases / len(valid),
            }
        factors[name] = item

    maximum = max(
        level["scale_factor"]
        for item in factors.values()
        for level in item["levels"].values()
    )
    accepted = bool(maximum <= float(method["maximum_allowed_scale_factor"]))
    output = {
        "schema_version": 1,
        "hardness_interval_calibration_accepted_for_independent_confirmation": accepted,
        "method": method,
        "calibration_cases_valid": len(valid),
        "calibration_unique_cloudy_models": len({record["model_id"] for record in valid}),
        "scale_factors": factors,
        "maximum_scale_factor": maximum,
        "interpretation": {
            "posterior_medians_unchanged": True,
            "raw_posterior_intervals_preserved": True,
            "calibrated_intervals_are_frequentist_marginal_coverage_intervals": True,
            "calibrated_intervals_are_not_relabelled_as_Bayesian_credible_intervals": True,
            "independent_confirmation_is_required_before_catalog_use": True,
        },
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "recovery_config_sha256": file_sha256(recovery_path),
            "recovery_summary_sha256": file_sha256(Path(settings["calibration_summary"])),
            "calibration_code_sha256": file_sha256(Path("src/calibrate_hardness_intervals_v40.py")),
            "source_recovery_provenance": valid[0]["provenance"],
        },
    }
    atomic_json(output, Path(settings["output"]))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/hardness_calibration_v40.yaml")
    args = parser.parse_args()
    result = calibrate(Path(args.config))
    print(json.dumps(result, indent=2))
    if not result["hardness_interval_calibration_accepted_for_independent_confirmation"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
