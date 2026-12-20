"""Held-out out-of-family recovery for the matched physical pilot variants."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from inference_v3 import infer_row, load_artifacts, sha256_file
from provenance_v3 import file_sha256, verify_manifest
from production_grid_v2 import TARGET_NUMERATORS
from source_hardness_v3 import HardnessInterpolator
from synthetic_recovery_v3 import synthetic_row


VARIANTS = [
    "burst_single", "constant_binary_10Myr", "constant_binary_30Myr",
    "constant_binary_100Myr", "constant_single_30Myr", "dust_F0", "dust_F1",
    "constant_gas_pressure", "constant_total_pressure", "closed_sphere",
    "lyman_tau_1", "S_over_O_minus0p15", "S_over_O_plus0p15",
    "Ne_over_O_minus0p15", "Ne_over_O_plus0p15",
]

ADVERSARIAL_VARIANTS = {"lyman_tau_1", "tauLy1_adversarial"}


def expected_case_count(config):
    mixture_path = Path(config["paths"]["run_root"]) / "validation/v31/supplemental_pilots/mixture_cases.csv"
    mixture_count = len(pd.read_csv(mixture_path)) if mixture_path.exists() else 0
    physical_path = Path(config["paths"]["run_root"]) / "validation/v31/supplemental_pilots/physical_alternative_cases.csv"
    physical_count = len(pd.read_csv(physical_path)) if physical_path.exists() else 0
    return len(VARIANTS) * len(config["out_of_family_recovery"]["reserved_anchor_ids"]) + mixture_count + physical_count


def source_hardness(row, config):
    burst_path = Path(config["paths"]["source_hardness_table"])
    variant = row.variant_id
    family = "single_burst" if variant == "burst_single" else "binary_burst"
    if variant.startswith("constant_") and "pressure" not in variant:
        table = pd.read_csv(Path(config["paths"]["run_root"]) / "validation/derived_source_hardness/bpass_burst_hardness.csv")
        family = "single_constant_sfr" if variant.startswith("constant_single") else "binary_constant_sfr"
        subset = table[(table.family == family) & np.isclose(table.age_yr, float(row.source_time_yr))].sort_values("stellar_logZ_absolute")
        return {
            name: float(
                np.interp(
                    row.stellar_logZ_absolute,
                    subset.stellar_logZ_absolute,
                    subset[name],
                )
            )
            for name in config["inference"]["derived_source_outputs"]
        }
    interpolator = HardnessInterpolator.from_csv(burst_path, family)
    value = interpolator.evaluate(np.asarray([np.log10(float(row.source_time_yr))]), np.asarray([float(row.stellar_logZ_absolute)]))
    return {
        name: float(value[name].iloc[0])
        for name in config["inference"]["derived_source_outputs"]
    }


def run(config, config_path, max_cases=None):
    artifacts = load_artifacts(config, config_path)
    root = Path(config["paths"]["recovery_root"]) / "out_of_family"
    cases_root = root / "cases"
    cases_root.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(config["paths"]["run_root"]) / "validation/cloudy_pilots/matched/manifest.csv"
    manifest = pd.read_csv(manifest_path)
    mixture_path = Path(config["paths"]["run_root"]) / "validation/v31/supplemental_pilots/mixture_cases.csv"
    if not mixture_path.exists():
        raise FileNotFoundError("Supplemental DIG/multi-HII mixture cases are absent.")
    mixture = pd.read_csv(mixture_path)
    physical_path = Path(config["paths"]["run_root"]) / "validation/v31/supplemental_pilots/physical_alternative_cases.csv"
    if not physical_path.exists():
        raise FileNotFoundError("Extended physical out-of-family cases are absent.")
    physical = pd.read_csv(physical_path)
    provenance = {
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": file_sha256(Path(config["paths"]["code_manifest"])),
        "emulator_metrics_sha256": sha256_file(Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"),
        "pilot_manifest_sha256": sha256_file(manifest_path),
        "structural_systematics_covariance_sha256": sha256_file(Path(config["paths"]["structural_systematics_covariance"])),
        "mixture_cases_sha256": sha256_file(mixture_path),
        "extended_physical_cases_sha256": sha256_file(physical_path),
    }
    for target, numerator in TARGET_NUMERATORS.items():
        manifest[target] = np.log10(manifest[numerator] / manifest.Hb_flux)
    anchors = list(config["out_of_family_recovery"]["reserved_anchor_ids"])
    selected = manifest[manifest.anchor_id.isin(anchors) & manifest.variant_id.isin(VARIANTS)].sort_values(["variant_id", "anchor_id"])
    pending = []
    for _, row in selected.iterrows():
        case_id = f"{row.anchor_id}_{row.variant_id}"
        path = cases_root / f"{case_id}.json"
        reusable = False
        if path.exists():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
                reusable = previous.get("status") == "success" and previous.get("provenance") == provenance
            except (json.JSONDecodeError, OSError):
                reusable = False
        if not reusable:
            pending.append((case_id, path, row, "pilot"))
    for _, row in mixture.sort_values("case_id").iterrows():
        case_id = str(row.case_id)
        path = cases_root / f"{case_id}.json"
        reusable = False
        if path.exists():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
                reusable = previous.get("status") == "success" and previous.get("provenance") == provenance
            except (json.JSONDecodeError, OSError):
                reusable = False
        if not reusable:
            pending.append((case_id, path, row, "mixture"))
    for _, row in physical.sort_values("case_id").iterrows():
        case_id = str(row.case_id)
        path = cases_root / f"{case_id}.json"
        reusable = False
        if path.exists():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
                reusable = previous.get("status") == "success" and previous.get("provenance") == provenance
            except (json.JSONDecodeError, OSError):
                reusable = False
        if not reusable:
            pending.append((case_id, path, row, "extended_physics"))
    if max_cases is not None:
        pending = pending[:max_cases]
    for case_id, path, row, case_kind in pending:
        case_seed = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:4], "big")
        rng = np.random.default_rng(int(config["recovery"]["seed"]) + case_seed)
        ebv, log_amplitude = 0.2, 2.0
        hardness = source_hardness(row, config) if case_kind == "pilot" else None
        prefix = "" if case_kind == "pilot" else "truth_"
        truth = {
            "oh12": float(row[f"{prefix}oh12"]),
            "logU": float(row[f"{prefix}logU"]),
            "logNO": float(row[f"{prefix}logNO"]),
            "lognH": float(row[f"{prefix}lognH"]),
            # These baseline-family generator values initialize the inverse
            # problem but are not treated as truth for an alternative family.
            "source_logAgeYr": float(row.logAgeYr if case_kind == "pilot" else row.truth_source_logAgeYr),
            "stellar_logZ_absolute": float(row.stellar_logZ_absolute if case_kind == "pilot" else row.truth_stellar_logZ_absolute),
            "ebv": ebv,
            "log_flux_scale": log_amplitude,
        }
        recovery_config = copy.deepcopy(config)
        recovery_config["recovery"]["missing_line_probability"] = 0.0
        observation = synthetic_row(row, artifacts.targets, ebv, log_amplitude, recovery_config, rng)
        try:
            result = infer_row(observation, artifacts, config, int(config["recovery"]["seed"]) + case_seed + 1, 1)
            result.pop("samples")
            record = {
                "case_id": case_id,
                "anchor_id": row.anchor_id,
                "variant_id": str(row.variant_id) if case_kind in {"pilot", "extended_physics"} else f"{row.family}_f{float(row.secondary_hbeta_fraction):.2f}",
                "case_kind": case_kind,
                "status": "success",
                "valid": bool(result["valid"]),
                "truth": truth,
                "alternative_source_hardness": hardness,
                "latent_source_coordinates_not_used_as_truth_gates": True,
                "result": result,
                "provenance": provenance,
            }
        except Exception as error:
            record = {"case_id": case_id, "anchor_id": row.anchor_id, "variant_id": str(row.variant_id) if case_kind in {"pilot", "extended_physics"} else f"{row.family}_f{float(row.secondary_hbeta_fraction):.2f}", "case_kind": case_kind, "status": "failed", "valid": False, "truth": truth, "failure_reason": f"{type(error).__name__}: {error}", "provenance": provenance}
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(temporary, path)
        print(f"{case_id}: {record['status']} valid={record['valid']}", flush=True)


def summarize(config, config_path):
    root = Path(config["paths"]["recovery_root"]) / "out_of_family"
    case_paths = sorted((root / "cases").glob("*.json"))
    expected = expected_case_count(config)
    if len(case_paths) != expected:
        raise RuntimeError(f"Out-of-family recovery incomplete: {len(case_paths)}/{expected}.")
    cases = [json.loads(path.read_text(encoding="utf-8")) for path in case_paths]
    pilot_manifest_path = Path(config["paths"]["run_root"]) / "validation/cloudy_pilots/matched/manifest.csv"
    expected_provenance = {
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": file_sha256(Path(config["paths"]["code_manifest"])),
        "emulator_metrics_sha256": sha256_file(Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"),
        "pilot_manifest_sha256": sha256_file(pilot_manifest_path),
        "structural_systematics_covariance_sha256": sha256_file(Path(config["paths"]["structural_systematics_covariance"])),
        "mixture_cases_sha256": sha256_file(Path(config["paths"]["run_root"]) / "validation/v31/supplemental_pilots/mixture_cases.csv"),
        "extended_physical_cases_sha256": sha256_file(Path(config["paths"]["run_root"]) / "validation/v31/supplemental_pilots/physical_alternative_cases.csv"),
    }
    stale = [case.get("case_id") for case in cases if case.get("provenance") != expected_provenance]
    if stale:
        raise RuntimeError(f"Out-of-family recovery contains stale case provenance: {stale[:10]}")
    successful = [case for case in cases if case["status"] == "success"]
    names = ["oh12", "logU", "logNO", "lognH", "ebv"]
    rows = []
    for case in successful:
        order = case["result"]["parameter_names"]
        medians = case["result"]["q50"]
        record = {"variant_id": case["variant_id"], "anchor_id": case["anchor_id"], "valid": case["valid"]}
        for name in names:
            record[f"bias_{name}"] = float(medians[order.index(name)] - case["truth"][name])
        rows.append(record)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "out_of_family_biases.csv", index=False)
    thresholds = config["out_of_family_recovery"]["maximum_absolute_median_bias"]
    parameter_gates = {}
    for name in names:
        medians = frame.groupby("variant_id")[f"bias_{name}"].median()
        required_medians = medians[~medians.index.isin(ADVERSARIAL_VARIANTS)]
        maximum = float(required_medians.abs().max()) if len(required_medians) else np.inf
        parameter_gates[name] = {"maximum_absolute_required_variant_median_bias": maximum, "maximum_allowed": float(thresholds[name]), "passed": maximum <= float(thresholds[name]), "median_bias_by_variant": {key: float(value) for key, value in medians.items()}, "adversarial_variants_excluded_from_nominal_gate": sorted(ADVERSARIAL_VARIANTS)}
    success_fraction = len(successful) / expected
    sampler_fraction = float(np.mean([case["valid"] for case in successful])) if successful else 0.0
    passed = success_fraction >= float(config["out_of_family_recovery"]["minimum_success_fraction"]) and sampler_fraction >= float(config["stage_gate"]["minimum_valid_fraction"]) and all(value["passed"] for value in parameter_gates.values())
    summary = {
        "out_of_family_recovery_gate_passed": passed, "cases_expected": expected,
        "cases_successful": len(successful), "success_fraction": success_fraction,
        "sampler_valid_fraction": sampler_fraction, "reserved_anchor_ids": config["out_of_family_recovery"]["reserved_anchor_ids"],
        "dig_and_multi_hii_mixture_cases_included": int(sum(case.get("case_kind") == "mixture" for case in cases)),
        "extended_physical_cases_included": int(sum(case.get("case_kind") == "extended_physics" for case in cases)),
        "parameter_gates": parameter_gates,
        "latent_source_coordinates_and_derived_hardness_not_used_as_out_of_family_truth_gates": True,
        "extreme_optical_depth_is_reported_but_not_a_nominal_population_gate": True,
        "config_sha256": sha256_file(config_path), "code_manifest_sha256": file_sha256(Path(config["paths"]["code_manifest"])),
        "structural_systematics_covariance_sha256": sha256_file(Path(config["paths"]["structural_systematics_covariance"])),
    }
    path = root / "systematic_recovery_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "summarize", "status"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ok, detail = verify_manifest(Path(config["paths"]["code_manifest"]))
    if not ok:
        raise RuntimeError(f"Code-freeze gate failed: {detail}")
    if args.action == "run":
        run(config, config_path, args.max_cases)
    elif args.action == "summarize":
        summarize(config, config_path)
    else:
        root = Path(config["paths"]["recovery_root"]) / "out_of_family/cases"
        completed = len(list(root.glob("*.json"))) if root.exists() else 0
        print(json.dumps({"expected": expected_case_count(config), "completed": completed}, indent=2))


if __name__ == "__main__":
    main()
