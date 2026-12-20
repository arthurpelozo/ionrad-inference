"""Consolidate fail-closed v3.9 pre-batch validation gates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from production_grid_v2 import sha256_file
from runtime_v39 import load_context, provenance


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(config_path: Path, runtime_path: Path, write: bool = True) -> dict:
    config, runtime = load_context(config_path, runtime_path)
    run_root = Path(config["paths"]["run_root"])
    paths = {
        "scientific_validation": run_root / "validation/SCIENTIFIC_VALIDATION_SUMMARY.json",
        "domain": run_root / "gate_b/production_grid/observable_domain_validation_v32.json",
        "emulator": run_root / "gate_c/emulator/emulator_metrics.json",
        "emulator_calibration": run_root / "gate_c/emulator/emulator_uncertainty_calibration_v32.json",
        "sbc": run_root / "recovery/sbc/sbc_summary.json",
        "same_family": run_root / "gate_d/recovery/same_family_recovery_summary_v36.json",
        "out_of_family": Path(runtime["outputs"]["out_of_family_root"]) / "systematic_recovery_summary_v39.json",
        "selection_forward": Path(runtime["outputs"]["selection_forward_root"]) / "selection_forward_summary_v39.json",
        "unique_targets": run_root / "prebatch_v39/unique_target_audit.json",
        "survey_design": Path("runs/ionrad_v3_20260910/gate_f/survey_v39/SURVEY_DESIGN_V39.json"),
        "sample_balance": Path("runs/ionrad_v3_20260910/gate_f/survey_v39/stage_1000/sample_balance_report.json"),
    }
    artifacts, missing = {}, []
    for name, path in paths.items():
        if path.is_file():
            artifacts[name] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "value": read_json(path),
            }
        else:
            missing.append(name)

    criteria = {
        "scientific_validation": artifacts.get("scientific_validation", {}).get("value", {}).get("ready_for_production") is True,
        "domain_support_for_emulator": artifacts.get("domain", {}).get("value", {}).get("emulator_training_gate_passed") is True,
        "emulator_mean_and_covariance": (
            artifacts.get("emulator", {}).get("value", {}).get("scientific_use_allowed") is True
            and artifacts.get("emulator", {}).get("value", {}).get("validation_gate_passed") is True
            and artifacts.get("emulator_calibration", {}).get("value", {}).get("passed") is True
        ),
        "simulation_based_calibration": artifacts.get("sbc", {}).get("value", {}).get("sbc_gate_passed") is True,
        "same_family_numerical_recovery": (
            artifacts.get("same_family", {}).get("value", {}).get("numerical_bias_and_coverage_gate_passed") is True
            and float(artifacts.get("same_family", {}).get("value", {}).get("valid_fraction", 0.0))
            >= float(runtime["acceptance"]["same_family_minimum_valid_fraction"])
        ),
        "out_of_family_recovery": artifacts.get("out_of_family", {}).get("value", {}).get("out_of_family_recovery_gate_passed") is True,
        "selection_forward": artifacts.get("selection_forward", {}).get("value", {}).get("selection_forward_gate_passed") is True,
        "unique_target_definition": artifacts.get("unique_targets", {}).get("value", {}).get("canonical_unique_targets") == 168211,
        "representative_stage_design": (
            artifacts.get("survey_design", {}).get("value", {}).get("design_gate_passed") is True
            and artifacts.get("sample_balance", {}).get("value", {}).get("passed") is True
        ),
    }
    observed_stage_ready = not missing and all(criteria.values())
    same = artifacts.get("same_family", {}).get("value", {})
    result = {
        "schema_version": 1,
        "prebatch_validation_passed_for_observed_stages_100_and_1000": bool(observed_stage_ready),
        "full_exact_mcmc_catalog_authorized": False,
        "full_catalog_ready": False,
        "full_catalog_blocker": runtime["full_catalog_policy"]["reason"],
        "criteria": criteria,
        "missing_artifacts": missing,
        "same_family_conditional_acceptance": {
            "original_strict_all_cases_gate_passed": same.get("same_family_recovery_gate_passed"),
            "numerical_bias_and_coverage_gate_passed": same.get("numerical_bias_and_coverage_gate_passed"),
            "valid_fraction": same.get("valid_fraction"),
            "minimum_valid_fraction": runtime["acceptance"]["same_family_minimum_valid_fraction"],
            "invalid_case_ids_retained_and_disclosed": same.get("invalid_case_ids", []),
            "interpretation": "The two invalid chains are not silently promoted; the predeclared >=99% valid-fraction policy permits staged observed inference while every nonconverged observed object remains masked.",
        },
        "sample": {
            "frozen_selected_spectra": 179858,
            "canonical_unique_targets": 168211,
            "stage_100_role": "fixed stress panel; no population reporting",
            "stage_1000_role": "100 certainty stress targets plus 900 probability-sampled targets; population reporting requires stored weights",
        },
        "artifacts": {
            name: {"path": item["path"], "sha256": item["sha256"]}
            for name, item in artifacts.items()
        },
        "runtime_provenance": provenance(config, config_path, runtime_path, runtime),
    }
    output = Path(runtime["outputs"]["prebatch_summary"])
    ready = Path("runs/ionrad_v3_20260910/gate_f/survey_v39/READY_FOR_STAGE_100_V39.json")
    if write:
        atomic_json(result, output)
        if observed_stage_ready:
            atomic_json(
                {
                    "ready": True,
                    "scope": "exact-MCMC observed stages 100 and 1000 only",
                    "prebatch_summary_sha256": sha256_file(output),
                    "full_catalog_authorized": False,
                },
                ready,
            )
        elif ready.exists():
            ready.unlink()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--runtime", default="config/runtime_v39.yaml")
    args = parser.parse_args()
    result = evaluate(Path(args.config), Path(args.runtime))
    print(json.dumps(result, indent=2))
    if not result["prebatch_validation_passed_for_observed_stages_100_and_1000"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
