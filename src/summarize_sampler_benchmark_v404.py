"""Summarize the preregistered phase-0 nested-sampler comparison."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from provenance_v3 import atomic_replace, file_sha256


CONFIG = Path("config/sampler_benchmark_v404.yaml")


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def reference_case(root: Path, order: int) -> dict:
    matches = list(root.glob(f"case_{order:03d}_row_*.json"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one frozen reference for order {order}.")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def summarize() -> dict:
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    root = Path(settings["output_root"])
    reference_root = Path(
        "runs/ionrad_v3_20260910/gate_f/exact_stage100_v403/cases"
    )
    minimum_ess = min(
        int(settings["benchmark"][method][key])
        for method, key in (("nautilus", "n_eff"), ("dynesty", "n_effective"))
    )
    records = []
    method_checks = {}
    for method in ("nautilus", "dynesty"):
        by_order = {}
        for order in settings["benchmark"]["phase0_analysis_orders"]:
            path = root / "cases" / f"{method}_order_{order:03d}_rep_00.json"
            if not path.exists():
                by_order[str(order)] = {"status": "missing", "path": str(path)}
                continue
            current = json.loads(path.read_text(encoding="utf-8"))
            reference = reference_case(reference_root, int(order))
            posterior = current["posterior"]
            ref_posterior = reference["result"]
            q16 = np.asarray(posterior["q16"], dtype=float)
            q50 = np.asarray(posterior["q50"], dtype=float)
            q84 = np.asarray(posterior["q84"], dtype=float)
            ref_q16 = np.asarray(ref_posterior["q16"], dtype=float)
            ref_q50 = np.asarray(ref_posterior["q50"], dtype=float)
            ref_q84 = np.asarray(ref_posterior["q84"], dtype=float)
            ref_width = ref_q84 - ref_q16
            width_ratio = (q84 - q16) / ref_width
            normalized_shift = np.abs(q50 - ref_q50) / ref_width
            samples = np.load(current["sample_file"])["samples"]
            high_metallicity_fraction = float(np.mean(samples[:, 0] > 8.6))
            item = {
                "status": "complete",
                "path": str(path),
                "sha256": file_sha256(path),
                "elapsed_seconds": float(current["elapsed_seconds"]),
                "likelihood_evaluations": int(
                    current["diagnostics"]["likelihood_evaluations"]
                ),
                "weighted_ess": float(
                    posterior["weighted_effective_sample_size"]
                ),
                "completed_declared_stopping_rule": bool(
                    current["diagnostics"]["completed_declared_stopping_rule"]
                ),
                "maximum_log_likelihood": float(
                    current["diagnostics"]["maximum_log_likelihood"]
                ),
                "maximum_median_shift_in_reference_68_widths": float(
                    np.max(normalized_shift)
                ),
                "interval_width_ratio_range": [
                    float(np.min(width_ratio)),
                    float(np.max(width_ratio)),
                ],
                "oh12_fraction_above_8p6": high_metallicity_fraction,
            }
            by_order[str(order)] = item
            records.append(current)

        control = by_order.get("72", {})
        multimodal = by_order.get("92", {})
        control_pass = (
            control.get("status") == "complete"
            and control.get("completed_declared_stopping_rule") is True
            and control.get("weighted_ess", 0.0) >= minimum_ess
            and control.get("maximum_median_shift_in_reference_68_widths", np.inf)
            <= 0.25
            and control.get("interval_width_ratio_range", [0.0, np.inf])[0]
            >= 0.67
            and control.get("interval_width_ratio_range", [0.0, np.inf])[1]
            <= 1.50
        )
        mode_fraction = multimodal.get("oh12_fraction_above_8p6", np.nan)
        multimodal_pass = (
            multimodal.get("status") == "complete"
            and multimodal.get("completed_declared_stopping_rule") is True
            and multimodal.get("weighted_ess", 0.0) >= minimum_ess
            and 0.05 <= mode_fraction <= 0.95
        )
        method_checks[method] = {
            "orders": by_order,
            "control_accuracy_passed": bool(control_pass),
            "multimodal_discovery_passed": bool(multimodal_pass),
            "phase0_passed": bool(control_pass and multimodal_pass),
        }

    passed = [
        method for method, values in method_checks.items() if values["phase0_passed"]
    ]
    if len(passed) == 1:
        recommendation = passed[0]
        decision = "advance_one_method_to_repeated_four_case_validation"
    elif len(passed) > 1:
        costs = {
            method: sum(
                item["elapsed_seconds"]
                for item in method_checks[method]["orders"].values()
                if item.get("status") == "complete"
            )
            for method in passed
        }
        recommendation = min(costs, key=costs.get)
        decision = "advance_lower_wall_time_passing_method"
    else:
        recommendation = None
        decision = "do_not_advance; revise_sampler_strategy"

    result = {
        "schema_version": 1,
        "diagnostic_only": True,
        "changes_v403_gate_verdict": False,
        "minimum_phase0_weighted_ess": minimum_ess,
        "preregistered_checks": {
            "control_order": 72,
            "multimodal_order": 92,
            "control_maximum_median_shift_reference_68_widths": 0.25,
            "control_interval_width_ratio": [0.67, 1.50],
            "multimodal_oh12_split": 8.6,
            "required_mode_probability_range": [0.05, 0.95],
        },
        "methods": method_checks,
        "recommended_method": recommendation,
        "decision": decision,
        "emcee_120k_extension": {
            "status": "stopped_before_any_case_completed",
            "reason": (
                "The frozen 70k tau projection predicted that 120k would not "
                "resolve most difficult cases and could not repair PPC failures."
            ),
        },
        "scientific_limit": (
            "Sampler success addresses posterior exploration only; it cannot "
            "repair the frozen v4.0.3 posterior-predictive and line-residual failures."
        ),
        "provenance": {
            "config_sha256": file_sha256(CONFIG),
            "script_sha256": file_sha256(Path(__file__)),
            "frozen_stage_config_sha256": file_sha256(
                Path(settings["frozen_stage_config"])
            ),
        },
    }
    output = root / "phase0_summary_v404.json"
    atomic_json(result, output)
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
