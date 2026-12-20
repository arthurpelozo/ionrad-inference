"""Summarize repeated four-case Nautilus validation for IonRad v4.0.4."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from provenance_v3 import atomic_replace, file_sha256


CONFIG = Path("config/nautilus_validation_v404.yaml")
REFERENCE_ROOT = Path(
    "runs/ionrad_v3_20260910/gate_f/exact_stage100_v403/cases"
)


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def reference_case(order: int) -> dict:
    matches = list(REFERENCE_ROOT.glob(f"case_{order:03d}_row_*.json"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one frozen reference for order {order}.")
    return json.loads(matches[0].read_text(encoding="utf-8"))


def load_result(root: Path, order: int, repetition: int) -> dict:
    path = root / "cases" / f"nautilus_order_{order:03d}_rep_{repetition:02d}.json"
    if not path.exists():
        return {"status": "missing", "path": str(path)}
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("profile") != "selected_validation" or value.get("smoke"):
        raise RuntimeError(f"Unexpected result profile in {path}.")
    samples = np.load(value["sample_file"])["samples"]
    return {
        "status": "complete",
        "path": str(path),
        "sha256": file_sha256(path),
        "raw": value,
        "elapsed_seconds": float(value["elapsed_seconds"]),
        "likelihood_evaluations": int(
            value["diagnostics"]["likelihood_evaluations"]
        ),
        "weighted_ess": float(
            value["posterior"]["weighted_effective_sample_size"]
        ),
        "completed_declared_stopping_rule": bool(
            value["diagnostics"]["completed_declared_stopping_rule"]
        ),
        "maximum_log_likelihood": float(
            value["diagnostics"]["maximum_log_likelihood"]
        ),
        "oh12_fraction_above_8p6": float(np.mean(samples[:, 0] > 8.6)),
    }


def summarize() -> dict:
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    selected = settings["benchmark"]["selected_method_validation"]
    root = Path(settings["output_root"]) / "selected_validation"
    minimum_ess = int(selected["minimum_weighted_ess"])
    maximum_repeat_shift = float(
        selected["maximum_repeat_median_difference_pooled_68_widths"]
    )
    width_low, width_high = map(float, selected["repeat_interval_width_ratio"])
    maximum_mode_difference = float(
        selected["order92_maximum_mode_fraction_difference"]
    )

    orders = {}
    all_individual_valid = True
    all_repeat_valid = True
    for order in map(int, selected["analysis_orders"]):
        runs = [
            load_result(root, order, repetition)
            for repetition in range(int(selected["repetitions"]))
        ]
        individual_valid = all(
            run.get("status") == "complete"
            and run.get("completed_declared_stopping_rule") is True
            and run.get("weighted_ess", 0.0) >= minimum_ess
            for run in runs
        )
        all_individual_valid &= individual_valid
        repeat = {
            "available": False,
            "maximum_median_difference_pooled_68_widths": None,
            "interval_width_ratio_range": None,
            "median_consistency_passed": False,
            "interval_consistency_passed": False,
        }
        if all(run.get("status") == "complete" for run in runs):
            first, second = (run["raw"]["posterior"] for run in runs)
            first_q16 = np.asarray(first["q16"], dtype=float)
            first_q50 = np.asarray(first["q50"], dtype=float)
            first_q84 = np.asarray(first["q84"], dtype=float)
            second_q16 = np.asarray(second["q16"], dtype=float)
            second_q50 = np.asarray(second["q50"], dtype=float)
            second_q84 = np.asarray(second["q84"], dtype=float)
            first_width = first_q84 - first_q16
            second_width = second_q84 - second_q16
            pooled_width = 0.5 * (first_width + second_width)
            normalized_difference = np.abs(first_q50 - second_q50) / pooled_width
            width_ratio = second_width / first_width
            repeat.update(
                available=True,
                maximum_median_difference_pooled_68_widths=float(
                    np.max(normalized_difference)
                ),
                interval_width_ratio_range=[
                    float(np.min(width_ratio)),
                    float(np.max(width_ratio)),
                ],
                median_consistency_passed=bool(
                    np.max(normalized_difference) <= maximum_repeat_shift
                ),
                interval_consistency_passed=bool(
                    np.all((width_ratio >= width_low) & (width_ratio <= width_high))
                ),
            )
        repeat_valid = bool(
            repeat["median_consistency_passed"]
            and repeat["interval_consistency_passed"]
        )
        all_repeat_valid &= repeat_valid

        mode_check = None
        if order == 92 and all(run.get("status") == "complete" for run in runs):
            fractions = [run["oh12_fraction_above_8p6"] for run in runs]
            mode_check = {
                "fractions_above_8p6": fractions,
                "absolute_difference": abs(fractions[0] - fractions[1]),
                "both_modes_present_each_run": all(
                    0.05 <= fraction <= 0.95 for fraction in fractions
                ),
                "fraction_stability_passed": abs(fractions[0] - fractions[1])
                <= maximum_mode_difference,
            }
            all_repeat_valid &= bool(
                mode_check["both_modes_present_each_run"]
                and mode_check["fraction_stability_passed"]
            )

        control_check = None
        if order == 72 and all(run.get("status") == "complete" for run in runs):
            reference = reference_case(order)["result"]
            ref_q16 = np.asarray(reference["q16"], dtype=float)
            ref_q50 = np.asarray(reference["q50"], dtype=float)
            ref_q84 = np.asarray(reference["q84"], dtype=float)
            ref_width = ref_q84 - ref_q16
            checks = []
            for run in runs:
                posterior = run["raw"]["posterior"]
                q16 = np.asarray(posterior["q16"], dtype=float)
                q50 = np.asarray(posterior["q50"], dtype=float)
                q84 = np.asarray(posterior["q84"], dtype=float)
                checks.append(
                    {
                        "maximum_median_shift_reference_68_widths": float(
                            np.max(np.abs(q50 - ref_q50) / ref_width)
                        ),
                        "interval_width_ratio_range": [
                            float(np.min((q84 - q16) / ref_width)),
                            float(np.max((q84 - q16) / ref_width)),
                        ],
                    }
                )
            control_check = {
                "runs": checks,
                "passed": all(
                    item["maximum_median_shift_reference_68_widths"] <= 0.25
                    and item["interval_width_ratio_range"][0] >= 0.67
                    and item["interval_width_ratio_range"][1] <= 1.50
                    for item in checks
                ),
            }
            all_repeat_valid &= bool(control_check["passed"])

        for run in runs:
            run.pop("raw", None)
        orders[str(order)] = {
            "runs": runs,
            "individual_validity_passed": bool(individual_valid),
            "repeat_consistency": repeat,
            "order92_mode_check": mode_check,
            "order72_control_check": control_check,
        }

    passed = bool(all_individual_valid and all_repeat_valid)
    result = {
        "schema_version": 1,
        "diagnostic_only": True,
        "changes_v403_gate_verdict": False,
        "method": "nautilus",
        "orders": orders,
        "all_individual_runs_valid": bool(all_individual_valid),
        "all_repeatability_checks_passed": bool(all_repeat_valid),
        "selected_method_validation_passed": passed,
        "decision": (
            "nautilus_sampler_validated_for_next_prospective_model_test"
            if passed
            else "do_not_advance; investigate_failed_validation_checks"
        ),
        "scientific_limit": (
            "Passing validates posterior exploration, not the observation model; "
            "the frozen v4.0.3 PPC and line-residual failures remain unresolved."
        ),
        "provenance": {
            "config_sha256": file_sha256(CONFIG),
            "script_sha256": file_sha256(Path(__file__)),
            "benchmark_runner_sha256": file_sha256(
                Path("src/benchmark_samplers_v404.py")
            ),
            "frozen_stage_config_sha256": file_sha256(
                Path(settings["frozen_stage_config"])
            ),
        },
    }
    atomic_json(result, root / "selected_validation_summary_v404.json")
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
