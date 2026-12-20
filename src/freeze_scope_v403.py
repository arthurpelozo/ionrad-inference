"""Freeze the v4.0.3 scientific reporting scope without erasing failed gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from provenance_v3 import atomic_replace, file_sha256


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def freeze(settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    interval_path = Path(settings["interval_calibration"])
    out_path = Path(settings["out_of_family_summary"])
    interval = json.loads(interval_path.read_text(encoding="utf-8"))
    out = json.loads(out_path.read_text(encoding="utf-8"))
    rules = settings["decision_rules"]
    scope = settings["reporting_scope"]

    checks = {
        "interval_calibration_passed": (
            interval.get("reported_interval_calibration_gate_passed") is True
            if rules["require_interval_calibration_pass"]
            else True
        ),
        "v401_raw_failure_preserved": (
            interval.get("v401_independent_confirmation_gate_remains_failed") is True
            if rules["require_v401_raw_confirmation_failure_preserved"]
            else True
        ),
        "out_of_family_case_count": int(out.get("cases_expected", -1))
        == int(rules["expected_out_of_family_cases"]),
        "out_of_family_success_fraction": float(out.get("success_fraction", -1))
        >= float(rules["minimum_out_of_family_success_fraction"]),
        "out_of_family_sampler_valid_fraction": float(
            out.get("sampler_valid_fraction", -1)
        )
        >= float(rules["minimum_out_of_family_sampler_valid_fraction"]),
        "global_out_of_family_failure_preserved": (
            out.get("out_of_family_recovery_gate_passed") is False
            if rules["require_global_out_of_family_failure_preserved"]
            else True
        ),
        "primary_parameter_gates_pass": all(
            out.get("parameter_gates", {}).get(name, {}).get("passed") is True
            for name in scope["robust_primary_parameters"]
        ),
        "density_gate_failure_preserved": (
            out.get("parameter_gates", {}).get("lognH", {}).get("passed") is False
            if rules["require_lognH_gate_fail"]
            else True
        ),
    }
    frozen = all(checks.values())
    result = {
        "schema_version": 1,
        "scientific_scope_frozen": frozen,
        "checks": checks,
        "reporting_scope": scope,
        "authorization": {
            "exploratory_MAP_1000": bool(
                frozen and rules["authorize_exploratory_MAP_1000"]
            ),
            "full_catalog": bool(frozen and rules["authorize_full_catalog"]),
            "exact_posterior_stage_validation_still_required": True,
        },
        "preserved_failures": {
            "v401_raw_same_family_confirmation": True,
            "v402_global_out_of_family_gate": True,
            "v402_lognH_out_of_family_gate": True,
        },
        "out_of_family_evidence": {
            "cases_successful": out["cases_successful"],
            "cases_sampler_valid": out["cases_sampler_valid"],
            "parameter_gates": out["parameter_gates"],
        },
        "interpretation": settings["interpretation"],
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "base_config_sha256": file_sha256(Path(settings["base_config"])),
            "likelihood_amendment_sha256": file_sha256(
                Path(settings["likelihood_amendment"])
            ),
            "interval_calibration_sha256": file_sha256(interval_path),
            "out_of_family_summary_sha256": file_sha256(out_path),
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    if not frozen and rules["fail_closed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"Cannot freeze v4.0.3 scope; failed checks: {failed}")
    atomic_json(result, Path(settings["output"]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/scientific_scope_v403.yaml")
    args = parser.parse_args()
    result = freeze(Path(args.config))
    print(json.dumps(result["checks"], indent=2))
    print(f"scope={Path(yaml.safe_load(Path(args.config).read_text())['output'])}")


if __name__ == "__main__":
    main()
