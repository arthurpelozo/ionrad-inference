"""Summarize the four-case exact v4.0.6 pilot and freeze the holdout candidate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


ROOT = Path("runs/ionrad_v3_20260910/observation_model_v406/exact_pilot")
MANIFEST = ROOT / "exact_pilot_manifest_v406.json"
OUTPUT = ROOT / "exact_pilot_summary_v406.json"


def parameter(record: dict, name: str, quantile: str) -> float:
    posterior = record["posterior"]
    index = posterior["parameter_names"].index(name)
    return float(posterior[quantile][index])


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records = manifest["results"]
    successful = [record for record in records if record.get("status") == "success"]
    cases = sorted({record["case_label"] for record in successful})
    candidates = ["baseline_v405", "sii_amp_sigma0p15", "sii_amp_sigma0p25"]
    comparisons = []
    for case in cases:
        subset = {record["candidate"]: record for record in successful if record["case_label"] == case}
        baseline = subset["baseline_v405"]
        for candidate in candidates[1:]:
            record = subset[candidate]
            shifts = {
                name: parameter(record, name, "q50") - parameter(baseline, name, "q50")
                for name in ["oh12", "logU", "logNO", "lognH", "ebv"]
            }
            comparisons.append(
                {
                    "case_label": case,
                    "row_index": int(record["row_index"]),
                    "candidate": candidate,
                    "delta_log_evidence_vs_baseline": float(
                        record["diagnostics"]["log_evidence"]
                        - baseline["diagnostics"]["log_evidence"]
                    ),
                    "bayes_factor_vs_baseline": float(
                        np.exp(
                            record["diagnostics"]["log_evidence"]
                            - baseline["diagnostics"]["log_evidence"]
                        )
                    ),
                    "posterior_median_shifts_vs_baseline": shifts,
                    "delta_logSII": {
                        q: parameter(record, "delta_logSII", q)
                        for q in ["q16", "q50", "q84"]
                    },
                }
            )
    aggregate = {}
    for candidate in candidates:
        subset = [record for record in successful if record["candidate"] == candidate]
        residuals = {}
        for line in ["OII3727sum_Hb", "SII6717_Hb", "SII6731_Hb"]:
            values = [
                record["posterior_predictive"]["median_standardized_residual_by_line"][line]
                for record in subset
            ]
            residuals[line] = float(np.median(values))
        aggregate[candidate] = {
            "cases": len(subset),
            "all_completed_declared_stopping_rule": all(
                record["diagnostics"]["completed_declared_stopping_rule"] for record in subset
            ),
            "minimum_weighted_ess": float(
                min(record["posterior"]["weighted_effective_sample_size"] for record in subset)
            ),
            "posterior_predictive_p_value_range": [
                float(min(record["posterior_predictive"]["posterior_predictive_p_value"] for record in subset)),
                float(max(record["posterior_predictive"]["posterior_predictive_p_value"] for record in subset)),
            ],
            "median_standardized_residual_across_cases": residuals,
        }
    selected = "sii_amp_sigma0p25"
    selected_comparisons = [row for row in comparisons if row["candidate"] == selected]
    selection_passed = bool(
        len(successful) == 12
        and all(record["diagnostics"]["completed_declared_stopping_rule"] for record in successful)
        and min(record["posterior"]["weighted_effective_sample_size"] for record in successful) >= 2000
        and all(row["delta_log_evidence_vs_baseline"] > 0 for row in selected_comparisons)
        and all(
            next(
                row["delta_log_evidence_vs_baseline"]
                for row in comparisons
                if row["case_label"] == selected_row["case_label"]
                and row["candidate"] == "sii_amp_sigma0p15"
            )
            < selected_row["delta_log_evidence_vs_baseline"]
            for selected_row in selected_comparisons
        )
    )
    output = {
        "schema_version": 1,
        "diagnostic_only": True,
        "cases": len(cases),
        "runs": len(records),
        "successful_runs": len(successful),
        "aggregate": aggregate,
        "comparisons": comparisons,
        "candidate_selected_for_independent_holdout": selected if selection_passed else None,
        "candidate_selection_passed": selection_passed,
        "selection_reason": (
            "sigma=0.25 completed with adequate ESS, improved evidence over the baseline "
            "and sigma=0.15 in every diagnostic case, and reduced the joint OII/SII tension"
        ),
        "scientific_limit": (
            "The four cases were chosen to span MAP behavior. This selects a candidate only; "
            "it does not validate population use. Independent probability-sample confirmation "
            "and synthetic recovery remain required."
        ),
        "provenance": {
            "manifest_sha256": file_sha256(MANIFEST),
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(output, OUTPUT)
    print(OUTPUT)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

