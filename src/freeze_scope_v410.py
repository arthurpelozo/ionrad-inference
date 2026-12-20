"""Freeze the narrowed post-DIG reporting scope without changing thresholds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


def freeze(path: Path) -> dict:
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    expanded_path = Path(settings["expanded_recovery"])
    dig_path = Path(settings["dig_exact_pilot"])
    prior_path = Path(settings["dig_prior_sensitivity"])
    expanded = json.loads(expanded_path.read_text(encoding="utf-8"))
    dig = json.loads(dig_path.read_text(encoding="utf-8"))
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    gates = expanded["primary_parameter_gates"]
    checks = {
        "expanded_completion_and_sampler_gate_passed": bool(
            expanded["completion_and_sampler_gate_passed"]
        ),
        "oh12_gate_passed": gates["oh12"]["passed"] is True,
        "logNO_gate_passed": gates["logNO"]["passed"] is True,
        "ebv_gate_passed": gates["ebv"]["passed"] is True,
        "logU_gate_failure_preserved": gates["logU"]["passed"] is False,
        "lognH_gate_failure_preserved": (
            expanded["diagnostic_parameter_gates"]["lognH"]["passed"] is False
        ),
        "expanded_composite_failure_preserved": (
            expanded["expanded_recovery_primary_gate_passed"] is False
        ),
        "dig_exact_pilot_complete": dig.get("fits") == 16,
        "dig_candidates_not_production_authorized": (
            dig.get("production_authorized") is False
        ),
        "logU_prior_nonrobustness_preserved": (
            prior["decision_metrics"]["logU_is_prior_robust_at_fDIG0p40"]
            is False
        ),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"v4.1.0 scope prerequisites failed: {failed}.")
    scope = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "scientific_scope_frozen": True,
        "reporting_scope": settings["reporting_scope"],
        "model_decision": settings["model_decision"],
        "authorization": settings["authorization"],
        "checks": checks,
        "frozen_evidence": {
            "oh12_maximum_absolute_nonadversarial_variant_median_bias": gates[
                "oh12"
            ]["maximum_absolute_nonadversarial_variant_median_bias"],
            "logNO_maximum_absolute_nonadversarial_variant_median_bias": gates[
                "logNO"
            ]["maximum_absolute_nonadversarial_variant_median_bias"],
            "ebv_maximum_absolute_nonadversarial_variant_median_bias": gates[
                "ebv"
            ]["maximum_absolute_nonadversarial_variant_median_bias"],
            "logU_failed_bias": gates["logU"][
                "maximum_absolute_nonadversarial_variant_median_bias"
            ],
            "lognH_failed_bias": expanded["diagnostic_parameter_gates"]["lognH"][
                "maximum_absolute_nonadversarial_variant_median_bias"
            ],
            "best_DIG_candidate_exact_logU_median_absolute_bias": dig[
                "candidate_metrics"
            ]["dig_only_v408"]["DIG"]["logU"]["median_absolute_bias"],
            "uniform_fDIG_prior_logU_median_absolute_bias": prior[
                "decision_metrics"
            ]["DIG_logU_by_prior"]["uniform_0_0p5"]["median_absolute_bias"],
        },
        "provenance": {
            "settings_sha256": file_sha256(path),
            "base_config_sha256": file_sha256(Path(settings["base_config"])),
            "selected_likelihood_sha256": file_sha256(
                Path(settings["selected_likelihood"])
            ),
            "expanded_recovery_sha256": file_sha256(expanded_path),
            "dig_exact_pilot_sha256": file_sha256(dig_path),
            "dig_prior_sensitivity_sha256": file_sha256(prior_path),
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(scope, Path(settings["output"]))
    print(json.dumps(scope, indent=2))
    return scope


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/scientific_scope_v410.yaml")
    args = parser.parse_args()
    freeze(Path(args.config))


if __name__ == "__main__":
    main()

