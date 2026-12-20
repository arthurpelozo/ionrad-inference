"""Apply the frozen diagnostic gates to the exact v4.0.6 synthetic pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


BASELINE = "baseline_v405"
CANDIDATE = "sii_amp_sigma0p25"


def parameter(record: dict, quantile: str, name: str) -> float:
    names = record["posterior"]["parameter_names"]
    return float(record["posterior"][quantile][names.index(name)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/sii_synthetic_pilot_v406.yaml")
    parser.add_argument(
        "--manifest",
        default=(
            "runs/ionrad_v3_20260910/observation_model_v406/synthetic_pilot/"
            "synthetic_pilot_manifest_v406.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=(
            "runs/ionrad_v3_20260910/observation_model_v406/synthetic_pilot/"
            "synthetic_pilot_summary_v406.json"
        ),
    )
    args = parser.parse_args()
    config_path, manifest_path = Path(args.config), Path(args.manifest)
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    gate = settings["preregistered_diagnostic_gate"]
    parameters = list(gate["parameters"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["results"]
    expected = len(settings["cases"]) * len(settings["candidates"])
    successful = [record for record in records if record.get("status") == "success"]
    pairs: dict[str, dict[str, dict]] = {}
    for record in successful:
        pairs.setdefault(record["case_id"], {})[record["candidate"]] = record
    complete = {
        case_id: pair
        for case_id, pair in pairs.items()
        if BASELINE in pair and CANDIDATE in pair
    }

    completion_gate = len(records) == expected and len(successful) == expected
    stopping_gate = completion_gate and all(
        bool(record["diagnostics"]["completed_declared_stopping_rule"])
        for record in successful
    )
    minimum_ess = (
        min(
            float(record["posterior"]["weighted_effective_sample_size"])
            for record in successful
        )
        if successful
        else 0.0
    )
    ess_gate = minimum_ess >= float(gate["minimum_weighted_ess"])

    family_results = {}
    for family in ["same_family", "DIG", "S_over_O"]:
        family_pairs = [
            pair for pair in complete.values() if pair[BASELINE]["family"] == family
        ]
        candidate_excess = {}
        coverage = {}
        loss = {BASELINE: [], CANDIDATE: []}
        parameter_metrics = {}
        for name in parameters:
            biases = {BASELINE: [], CANDIDATE: []}
            covered = {BASELINE: 0, CANDIDATE: 0}
            for pair in family_pairs:
                truth = float(pair[BASELINE]["truth"][name])
                scale = float(gate["normalized_loss_scales"][name])
                for candidate in [BASELINE, CANDIDATE]:
                    median = parameter(pair[candidate], "q50", name)
                    absolute_bias = abs(median - truth)
                    biases[candidate].append(absolute_bias)
                    loss[candidate].append(absolute_bias / scale)
                    covered[candidate] += int(
                        parameter(pair[candidate], "q16", name)
                        <= truth
                        <= parameter(pair[candidate], "q84", name)
                    )
            median_bias = {
                candidate: float(np.median(values))
                for candidate, values in biases.items()
            }
            excess = median_bias[CANDIDATE] - median_bias[BASELINE]
            allowed = float(
                gate["maximum_candidate_excess_median_absolute_bias"][name]
            )
            coverage_loss = covered[BASELINE] - covered[CANDIDATE]
            candidate_excess[name] = {
                "candidate_minus_baseline": excess,
                "maximum_allowed": allowed,
                "passed": excess <= allowed,
            }
            coverage[name] = {
                "baseline_covered": covered[BASELINE],
                "candidate_covered": covered[CANDIDATE],
                "candidate_coverage_loss": coverage_loss,
                "maximum_allowed_loss": int(
                    gate["maximum_coverage68_loss_cases_per_parameter"]
                ),
                "passed": coverage_loss
                <= int(gate["maximum_coverage68_loss_cases_per_parameter"]),
            }
            parameter_metrics[name] = {
                "median_absolute_bias": median_bias,
                "candidate_minus_baseline": excess,
            }
        aggregate_loss = {
            candidate: float(np.mean(values)) for candidate, values in loss.items()
        }
        loss_ratio = aggregate_loss[CANDIDATE] / aggregate_loss[BASELINE]
        maximum_ratio = float(
            gate[
                "maximum_same_family_loss_ratio"
                if family == "same_family"
                else "maximum_each_mismatch_family_loss_ratio"
            ]
        )
        family_results[family] = {
            "case_pairs": len(family_pairs),
            "parameter_metrics": parameter_metrics,
            "candidate_excess_bias_gates": candidate_excess,
            "coverage68_gates": coverage,
            "mean_normalized_absolute_bias": aggregate_loss,
            "candidate_to_baseline_loss_ratio": loss_ratio,
            "maximum_allowed_loss_ratio": maximum_ratio,
            "loss_ratio_passed": loss_ratio <= maximum_ratio,
            "all_bias_and_coverage_gates_passed": all(
                item["passed"] for item in candidate_excess.values()
            )
            and all(item["passed"] for item in coverage.values()),
        }

    mismatch_improved = sum(
        family_results[family]["candidate_to_baseline_loss_ratio"] < 1.0
        for family in ["DIG", "S_over_O"]
    )
    nuisance = []
    evidence = []
    for pair in complete.values():
        candidate = pair[CANDIDATE]
        nuisance.append(parameter(candidate, "q50", "delta_logSII"))
        evidence.append(
            float(
                candidate["diagnostics"]["log_evidence"]
                - pair[BASELINE]["diagnostics"]["log_evidence"]
            )
        )
    family_gate = all(
        result["loss_ratio_passed"]
        and result["all_bias_and_coverage_gates_passed"]
        for result in family_results.values()
    )
    improvement_gate = mismatch_improved >= int(
        gate["minimum_mismatch_families_improved"]
    )
    passed = bool(
        completion_gate
        and stopping_gate
        and ess_gate
        and family_gate
        and improvement_gate
    )
    output = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "diagnostic_only": True,
        "does_not_authorize_production": True,
        "runs_expected": expected,
        "runs_successful": len(successful),
        "complete_case_pairs": len(complete),
        "global_gates": {
            "completion_passed": completion_gate,
            "stopping_rule_passed": stopping_gate,
            "minimum_weighted_ess": minimum_ess,
            "minimum_required_weighted_ess": float(gate["minimum_weighted_ess"]),
            "ess_passed": ess_gate,
            "mismatch_families_improved": mismatch_improved,
            "minimum_mismatch_families_improved": int(
                gate["minimum_mismatch_families_improved"]
            ),
            "improvement_passed": improvement_gate,
        },
        "families": family_results,
        "descriptive_candidate_behavior": {
            "median_delta_logSII": float(np.median(nuisance)) if nuisance else None,
            "median_absolute_delta_logSII": (
                float(np.median(np.abs(nuisance))) if nuisance else None
            ),
            "cases_with_positive_delta_log_evidence": int(
                np.sum(np.asarray(evidence) > 0)
            ),
            "median_delta_log_evidence": (
                float(np.median(evidence)) if evidence else None
            ),
        },
        "synthetic_pilot_gate_passed": passed,
        "decision": (
            "advance_to_expanded_recovery"
            if passed
            else "do_not_advance_and_diagnose_failed_gate"
        ),
        "provenance": {
            "config_sha256": file_sha256(config_path),
            "manifest_sha256": file_sha256(manifest_path),
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(output, Path(args.output))
    print(Path(args.output))


if __name__ == "__main__":
    main()
