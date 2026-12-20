"""Freeze independent-model conformal factors for v4 hardness intervals."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from calibrate_hardness_intervals_v40 import (
    asymmetric_score,
    calibrated_bounds,
)
from provenance_v3 import atomic_replace, file_sha256
from recovery_v40 import collect_records


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def finite_sample_factor(scores: list[float], target: float) -> tuple[float, int]:
    ordered = np.sort(np.asarray(scores, dtype=float))
    rank = min(int(math.ceil((len(ordered) + 1) * target)), len(ordered))
    return max(1.0, float(ordered[rank - 1])), rank


def case_scores(record: dict, name: str, levels: list[float]) -> dict[float, float]:
    labels = {0.68: ("q16", "q84"), 0.95: ("q025", "q975")}
    index = record["derived_names"].index(name)
    result = record["result"]["derived_source"]
    truth = float(record["derived_truth"][index])
    median = float(result["q50"][index])
    return {
        level: asymmetric_score(
            truth,
            median,
            float(result[labels[level][0]][index]),
            float(result[labels[level][1]][index]),
        )
        for level in levels
    }


def coverage_after_factor(records: list[dict], name: str, level: float, factor: float) -> float:
    labels = {0.68: ("q16", "q84"), 0.95: ("q025", "q975")}
    covered = []
    for record in records:
        index = record["derived_names"].index(name)
        result = record["result"]["derived_source"]
        truth = float(record["derived_truth"][index])
        median = float(result["q50"][index])
        lower, upper = calibrated_bounds(
            median,
            float(result[labels[level][0]][index]),
            float(result[labels[level][1]][index]),
            factor,
        )
        covered.append(lower <= truth <= upper)
    return float(np.mean(covered)) if covered else float("nan")


def calibrate(settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    recovery_path = Path(settings["recovery_config"])
    _, _, records = collect_records(recovery_path)
    successful = [record for record in records if record["status"] == "success"]
    selected_replicate = int(
        settings["method"]["calibration_replicate_selected_before_factor_estimation"]
    )
    calibration = [
        record
        for record in successful
        if int(record["replicate"]) == selected_replicate and record["valid"]
    ]
    sensitivity = [
        record
        for record in successful
        if int(record["replicate"]) != selected_replicate and record["valid"]
    ]
    calibration_models = {record["model_id"] for record in calibration}
    if len(calibration_models) != len(calibration):
        raise RuntimeError("Calibration does not contain one case per CLOUDY model.")
    levels = [float(value) for value in settings["method"]["coverage_levels"]]
    outputs = list(settings["method"]["calibrated_outputs"])
    factors = {}
    for name in outputs:
        item = {"independent_calibration_models": len(calibration), "levels": {}}
        scores_by_case = [case_scores(record, name, levels) for record in calibration]
        for level in levels:
            factor, rank = finite_sample_factor(
                [value[level] for value in scores_by_case], level
            )
            item["levels"][str(level)] = {
                "scale_factor": factor,
                "finite_sample_order_statistic_rank_one_based": rank,
                "calibration_coverage": coverage_after_factor(
                    calibration, name, level, factor
                ),
                "replicate_1_internal_sensitivity_coverage": coverage_after_factor(
                    sensitivity, name, level, factor
                ),
            }
        factors[name] = item
    maximum = max(
        entry["scale_factor"]
        for item in factors.values()
        for entry in item["levels"].values()
    )
    accepted = bool(
        maximum <= float(settings["method"]["maximum_allowed_scale_factor"])
    )
    output = {
        "schema_version": 1,
        "hardness_interval_calibration_accepted_for_independent_confirmation": accepted,
        "method": settings["method"],
        "calibration_cases_valid": len(calibration),
        "calibration_unique_cloudy_models": len(calibration_models),
        "replicate_1_sensitivity_cases_valid": len(sensitivity),
        "scale_factors": factors,
        "maximum_scale_factor": maximum,
        "superseded_attempt": {
            "config": settings["supersedes_nonconfirmatory_attempt"],
            "reason": settings["supersession_reason"],
            "no_independent_confirmation_was_run_under_that_attempt": True,
        },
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
            "calibration_code_sha256": file_sha256(Path("src/calibrate_hardness_intervals_v401.py")),
            "source_recovery_provenance": calibration[0]["provenance"],
        },
    }
    atomic_json(output, Path(settings["output"]))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/hardness_calibration_v401.yaml")
    args = parser.parse_args()
    result = calibrate(Path(args.config))
    print(json.dumps(result, indent=2))
    if not result["hardness_interval_calibration_accepted_for_independent_confirmation"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
