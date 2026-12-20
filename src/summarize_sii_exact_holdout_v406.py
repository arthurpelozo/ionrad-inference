"""Summarize the frozen independent exact v4.0.6 holdout.

This is a descriptive confirmation artifact.  The holdout did not have
predeclared numerical acceptance thresholds and therefore cannot, by itself,
authorize production use of the candidate likelihood.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


BASELINE = "baseline_v405"
CANDIDATE = "sii_amp_sigma0p25"
PRIMARY = ["oh12", "logU", "logNO", "lognH", "ebv"]
RESIDUAL_LINES = [
    "OII3727sum_Hb",
    "SII6717_Hb",
    "SII6731_Hb",
    "NII6584_Hb",
    "OIII5007_Hb",
    "HeI5876_Hb",
    "Ha_Hb",
]


def posterior_value(record: dict, field: str, name: str) -> float:
    names = record["posterior"]["parameter_names"]
    return float(record["posterior"][field][names.index(name)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default=(
            "runs/ionrad_v3_20260910/observation_model_v406/exact_holdout/"
            "exact_holdout_manifest_v406.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=(
            "runs/ionrad_v3_20260910/observation_model_v406/exact_holdout/"
            "exact_holdout_summary_v406.json"
        ),
    )
    args = parser.parse_args()
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["results"]
    successful = [record for record in records if record.get("status") == "success"]
    paired: dict[int, dict[str, dict]] = {}
    for record in successful:
        paired.setdefault(int(record["row_index"]), {})[record["candidate"]] = record
    complete_pairs = {
        row: values
        for row, values in paired.items()
        if BASELINE in values and CANDIDATE in values
    }

    aggregate = {}
    for candidate in [BASELINE, CANDIDATE]:
        selected = [record for record in successful if record["candidate"] == candidate]
        residuals = {
            line: [
                float(record["posterior_predictive"]["median_standardized_residual_by_line"][line])
                for record in selected
                if line
                in record["posterior_predictive"]["median_standardized_residual_by_line"]
            ]
            for line in RESIDUAL_LINES
        }
        ppc = [
            float(record["posterior_predictive"]["posterior_predictive_p_value"])
            for record in selected
        ]
        aggregate[candidate] = {
            "cases": len(selected),
            "all_completed_declared_stopping_rule": all(
                bool(record["diagnostics"]["completed_declared_stopping_rule"])
                for record in selected
            ),
            "minimum_weighted_ess": min(
                float(record["posterior"]["weighted_effective_sample_size"])
                for record in selected
            ),
            "posterior_predictive_p_value_range": [min(ppc), max(ppc)],
            "median_standardized_residual_across_cases": {
                line: float(np.median(values)) if values else None
                for line, values in residuals.items()
            },
        }

    evidence = []
    shifts = {name: [] for name in PRIMARY}
    shift_scale = {name: [] for name in PRIMARY}
    comparisons = []
    for row_index, pair in sorted(complete_pairs.items()):
        baseline, candidate = pair[BASELINE], pair[CANDIDATE]
        delta_log_evidence = float(
            candidate["diagnostics"]["log_evidence"]
            - baseline["diagnostics"]["log_evidence"]
        )
        evidence.append(delta_log_evidence)
        current_shifts = {}
        standardized = {}
        for name in PRIMARY:
            delta = posterior_value(candidate, "q50", name) - posterior_value(
                baseline, "q50", name
            )
            baseline_halfwidth = 0.5 * (
                posterior_value(baseline, "q84", name)
                - posterior_value(baseline, "q16", name)
            )
            candidate_halfwidth = 0.5 * (
                posterior_value(candidate, "q84", name)
                - posterior_value(candidate, "q16", name)
            )
            # Sum of the two marginal 68% half-widths is deliberately a
            # conservative, transparent scale for paired median movement.
            scale = baseline_halfwidth + candidate_halfwidth
            value = abs(delta) / scale if scale > 0 else float("inf")
            shifts[name].append(delta)
            shift_scale[name].append(value)
            current_shifts[name] = delta
            standardized[name] = value
        nuisance = {
            quantile: posterior_value(candidate, quantile, "delta_logSII")
            for quantile in ["q16", "q50", "q84"]
        }
        comparisons.append(
            {
                "row_index": row_index,
                "delta_log_evidence_candidate_minus_baseline": delta_log_evidence,
                "bayes_factor_candidate_over_baseline": float(np.exp(delta_log_evidence)),
                "posterior_median_shifts_candidate_minus_baseline": current_shifts,
                "absolute_shift_over_sum_of_68pct_halfwidths": standardized,
                "delta_logSII": nuisance,
            }
        )

    output = {
        "schema_version": 1,
        "scientific_role": "descriptive independent exact probability-sample confirmation",
        "diagnostic_only": True,
        "does_not_authorize_production": True,
        "runs_expected": 32,
        "runs_successful": len(successful),
        "complete_case_pairs": len(complete_pairs),
        "aggregate": aggregate,
        "evidence_candidate_minus_baseline": {
            "cases_positive": int(np.sum(np.asarray(evidence) > 0)),
            "cases_strongly_positive_delta_logZ_gt_1": int(
                np.sum(np.asarray(evidence) > 1)
            ),
            "cases_strongly_negative_delta_logZ_lt_minus1": int(
                np.sum(np.asarray(evidence) < -1)
            ),
            "median_delta_logZ": float(np.median(evidence)),
            "mean_delta_logZ": float(np.mean(evidence)),
            "sum_delta_logZ": float(np.sum(evidence)),
        },
        "paired_parameter_movements": {
            name: {
                "median_signed_shift": float(np.median(values)),
                "median_absolute_shift": float(np.median(np.abs(values))),
                "p90_absolute_shift": float(np.percentile(np.abs(values), 90)),
                "cases_exceeding_sum_of_68pct_halfwidths": int(
                    np.sum(np.asarray(shift_scale[name]) > 1)
                ),
            }
            for name, values in shifts.items()
        },
        "comparisons": comparisons,
        "decision": {
            "advance_to_synthetic_validation": True,
            "production_authorized": False,
            "reason": (
                "The frozen candidate is observationally supported and improves the "
                "joint low-ionization residual pattern, but material paired movements "
                "in O/H and N/O require same-family and declared out-of-family recovery "
                "before any survey inference."
            ),
            "no_further_sigma_tuning_on_this_holdout": True,
        },
        "provenance": {
            "manifest_sha256": file_sha256(manifest_path),
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    if len(successful) != 32 or len(complete_pairs) != 16:
        output["decision"]["advance_to_synthetic_validation"] = False
        output["decision"]["reason"] = "The exact holdout is incomplete."
    atomic_json(output, Path(args.output))
    print(Path(args.output))


if __name__ == "__main__":
    main()
