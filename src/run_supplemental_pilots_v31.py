"""Supplemental v3.1 abundance, DIG, and multi-HII Cloudy pilots."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from production_grid_v2 import TARGET_NUMERATORS, sha256_file
from run_scientific_pilots_v3 import (
    _write_model,
    execute_one,
    load_dust_compensation,
    model_input,
)


ANCHORS = [
    {"anchor_id": "s00", "oh12": 7.45, "logU": -3.70, "logNO": -1.80, "lognH": 1.20, "logAgeYr": 6.10, "stellar_logZ_absolute": -3.50},
    {"anchor_id": "s01", "oh12": 7.55, "logU": -1.40, "logNO": -1.60, "lognH": 2.80, "logAgeYr": 6.40, "stellar_logZ_absolute": -2.40},
    {"anchor_id": "s02", "oh12": 8.00, "logU": -3.50, "logNO": -1.40, "lognH": 2.50, "logAgeYr": 6.80, "stellar_logZ_absolute": -2.80},
    {"anchor_id": "s03", "oh12": 8.10, "logU": -1.50, "logNO": -1.20, "lognH": 1.30, "logAgeYr": 6.20, "stellar_logZ_absolute": -2.20},
    {"anchor_id": "s04", "oh12": 8.55, "logU": -3.60, "logNO": -0.90, "lognH": 1.50, "logAgeYr": 6.70, "stellar_logZ_absolute": -1.80},
    {"anchor_id": "s05", "oh12": 8.65, "logU": -1.40, "logNO": -0.70, "lognH": 2.70, "logAgeYr": 6.30, "stellar_logZ_absolute": -1.60},
    {"anchor_id": "s06", "oh12": 8.90, "logU": -3.30, "logNO": -0.45, "lognH": 2.20, "logAgeYr": 6.80, "stellar_logZ_absolute": -1.50},
    {"anchor_id": "s07", "oh12": 8.90, "logU": -1.60, "logNO": -0.35, "lognH": 1.80, "logAgeYr": 6.20, "stellar_logZ_absolute": -1.45},
]

ABUNDANCE_VARIANTS = {
    "C_minus": {"carbon_offset_dex": -0.30},
    "C_plus": {"carbon_offset_dex": 0.30},
    "He_minus": {"helium_offset_dex": -0.05},
    "He_plus": {"helium_offset_dex": 0.05},
    "Ar_minus": {"argon_offset_dex": -0.20},
    "Ar_plus": {"argon_offset_dex": 0.20},
}

PHYSICAL_VARIANTS = {
    "source_single": {"source": "burst_single"},
    "dust_F0_extended": {"source": "burst_binary", "dust_fstar": 0.0},
    "dust_F1_extended": {"source": "burst_binary", "dust_fstar": 1.0},
    "gas_pressure_extended": {"source": "burst_binary", "structure": "constant_gas_pressure"},
    "closed_sphere_extended": {"source": "burst_binary", "geometry": "sphere"},
    "tauLy1_adversarial": {"source": "burst_binary", "boundedness": "lyman_tau_1"},
}


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def component_design() -> list[tuple[dict, str, dict, dict]]:
    design = []
    for anchor in ANCHORS:
        base_variant = {"source": "burst_binary", "stellar_logZ_absolute": anchor["stellar_logZ_absolute"]}
        design.append((anchor, "baseline", anchor, base_variant))
        for variant_id, abundance in ABUNDANCE_VARIANTS.items():
            design.append((anchor, variant_id, anchor, {**base_variant, **abundance}))
        for variant_id, physical_variant in PHYSICAL_VARIANTS.items():
            design.append((anchor, variant_id, anchor, {**physical_variant, "stellar_logZ_absolute": anchor["stellar_logZ_absolute"]}))
        dig = {
            **anchor,
            "logU": max(-4.0, anchor["logU"] - 0.80),
            "lognH": 1.0,
            "logAgeYr": min(6.9, anchor["logAgeYr"] + 0.20),
        }
        design.append((anchor, "DIG_component", dig, {"source": "burst_binary", "stellar_logZ_absolute": anchor["stellar_logZ_absolute"]}))
        secondary = {
            **anchor,
            "oh12": anchor["oh12"] + (0.35 if anchor["oh12"] < 8.2 else -0.35),
            "logU": anchor["logU"] + (0.60 if anchor["logU"] < -2.5 else -0.60),
            "lognH": 3.0 if anchor["lognH"] < 2.0 else 1.0,
            "logAgeYr": min(6.9, anchor["logAgeYr"] + 0.30),
        }
        secondary["oh12"] = float(np.clip(secondary["oh12"], 7.3, 9.0))
        secondary["logU"] = float(np.clip(secondary["logU"], -4.0, -1.0))
        design.append((anchor, "HII_secondary", secondary, {"source": "burst_binary", "stellar_logZ_absolute": anchor["stellar_logZ_absolute"]}))
    return design


def prepare(config: dict, pilot: dict, pilot_path: Path) -> pd.DataFrame:
    root = Path(config["paths"]["run_root"]) / "validation/v31/supplemental_pilots"
    root.mkdir(parents=True, exist_ok=True)
    compensation = load_dust_compensation(pilot, pilot_path)
    old_by_id = {}
    old_path = root / "manifest.csv"
    if old_path.exists():
        old = pd.read_csv(old_path, keep_default_na=False)
        old_by_id = {row["model_id"]: row for row in old.to_dict(orient="records")}
    rows = []
    for anchor, variant_id, physical, variant in component_design():
        model_id = f"{anchor['anchor_id']}_{variant_id}"
        text, metadata = model_input(physical, variant, pilot, model_id, compensation)
        input_path, output_path, line_path = _write_model(root, model_id, text)
        record = {
            "model_id": model_id,
            "anchor_id": anchor["anchor_id"],
            "variant_id": variant_id,
            **physical,
            **metadata,
            "input_path": str(input_path),
            "input_sha256": sha256_file(input_path),
            "output_path": str(output_path),
            "line_path": str(line_path),
            "status": "prepared",
            "failure_reason": "",
        }
        previous = old_by_id.get(model_id)
        if previous and previous.get("input_sha256") == record["input_sha256"]:
            output_file, line_file = Path(previous.get("output_path", "")), Path(previous.get("line_path", ""))
            if previous.get("status") == "success" and output_file.is_file() and line_file.is_file() and previous.get("output_sha256") == sha256_file(output_file) and previous.get("line_sha256") == sha256_file(line_file):
                record = previous
        rows.append(record)
    manifest = pd.DataFrame(rows)
    atomic_csv(manifest, root / "manifest.csv")
    return manifest


def run(config: dict, pilot: dict) -> pd.DataFrame:
    root = Path(config["paths"]["run_root"]) / "validation/v31/supplemental_pilots"
    path = root / "manifest.csv"
    manifest = pd.read_csv(path, keep_default_na=False)
    pending = manifest[manifest.status != "success"].to_dict(orient="records")
    index = {model_id: idx for idx, model_id in manifest.model_id.items()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(pilot["cloudy"]["workers"])) as pool:
        futures = {pool.submit(execute_one, row, pilot): row["model_id"] for row in pending}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            row_index = index[result["model_id"]]
            for key, value in result.items():
                manifest.at[row_index, key] = value
            atomic_csv(manifest, path)
            print(f"{result['model_id']}: {result['status']} ({result['runtime_seconds']:.1f} s)", flush=True)
    return manifest


def mix_ratios(first: pd.Series, second: pd.Series, fraction: float, targets: list[str]) -> dict:
    # Fraction is explicitly the Hbeta contribution of the second component.
    return {
        name: float(np.log10((1.0 - fraction) * 10.0 ** first[name] + fraction * 10.0 ** second[name]))
        for name in targets
    }


def summarize(config: dict) -> dict:
    root = Path(config["paths"]["run_root"]) / "validation/v31/supplemental_pilots"
    manifest_path = root / "manifest.csv"
    manifest = pd.read_csv(manifest_path)
    expected = len(ANCHORS) * (1 + len(ABUNDANCE_VARIANTS) + len(PHYSICAL_VARIANTS) + 2)
    if len(manifest) != expected or (manifest.status != "success").any():
        raise RuntimeError(f"Supplemental pilots incomplete: {int((manifest.status == 'success').sum())}/{expected} successful.")
    targets = list(config["emulator"]["targets"])
    for target, numerator in TARGET_NUMERATORS.items():
        manifest[target] = np.log10(manifest[numerator] / manifest.Hb_flux)
    baseline = manifest[manifest.variant_id == "baseline"].set_index("anchor_id")
    abundance_rows, decisions = [], {}
    threshold = float(config["v31_validation"]["supplemental_global_sensitivities"]["conditional_blocker_maximum_line_shift_dex"])
    for variant_id in ABUNDANCE_VARIANTS:
        alternative = manifest[manifest.variant_id == variant_id].set_index("anchor_id")
        delta = alternative.loc[baseline.index, targets] - baseline[targets]
        maximum = float(delta.abs().to_numpy().max())
        decisions[variant_id] = {
            "maximum_absolute_line_shift_dex": maximum,
            "material_at_configured_threshold": maximum >= threshold,
            "maximum_absolute_shift_by_line_dex": {name: float(delta[name].abs().max()) for name in targets},
        }
        for anchor_id in baseline.index:
            abundance_rows.append({
                "anchor_id": anchor_id,
                "variant_id": variant_id,
                **{f"delta_{name}_dex": float(delta.loc[anchor_id, name]) for name in targets},
            })
    abundance_frame = pd.DataFrame(abundance_rows)
    family_variants = {
        "C/O": ["C_minus", "C_plus"],
        "He/H": ["He_minus", "He_plus"],
        "Ar/O": ["Ar_minus", "Ar_plus"],
    }
    family_decisions = {}
    material_variants = []
    for family, variants in family_variants.items():
        family_maximum = max(decisions[name]["maximum_absolute_line_shift_dex"] for name in variants)
        material = bool(family_maximum >= threshold)
        family_decisions[family] = {
            "variants": variants,
            "maximum_absolute_line_shift_dex": float(family_maximum),
            "material_at_configured_threshold": material,
        }
        for name in variants:
            decisions[name]["family"] = family
            decisions[name]["family_material_at_configured_threshold"] = material
        if material:
            material_variants.extend(variants)
    atomic_csv(abundance_frame, root / "abundance_line_shifts.csv")
    physical = manifest[manifest.variant_id.isin(PHYSICAL_VARIANTS)].copy()
    physical_cases = physical[["anchor_id", "variant_id", "oh12", "logU", "logNO", "lognH", "logAgeYr", "stellar_logZ_absolute", *targets]].copy()
    physical_cases.insert(0, "case_id", physical_cases.anchor_id.astype(str) + "_" + physical_cases.variant_id.astype(str))
    physical_cases.rename(columns={
        "oh12": "truth_oh12", "logU": "truth_logU", "logNO": "truth_logNO", "lognH": "truth_lognH",
        "logAgeYr": "truth_source_logAgeYr", "stellar_logZ_absolute": "truth_stellar_logZ_absolute",
    }, inplace=True)
    atomic_csv(physical_cases, root / "physical_alternative_cases.csv")
    mixtures = []
    dig_fractions = list(map(float, config["v31_validation"]["robustness"]["dig_hbeta_fractions"]))
    hii_fractions = list(map(float, config["v31_validation"]["robustness"]["multi_hii_secondary_hbeta_fractions"]))
    for anchor_id, base in baseline.iterrows():
        dig = manifest[(manifest.anchor_id == anchor_id) & (manifest.variant_id == "DIG_component")].iloc[0]
        secondary = manifest[(manifest.anchor_id == anchor_id) & (manifest.variant_id == "HII_secondary")].iloc[0]
        for family, component, fractions in (("DIG", dig, dig_fractions), ("multi_HII", secondary, hii_fractions)):
            for fraction in fractions:
                truth_values = {
                    name: float(base[name])
                    if family == "DIG"
                    else float((1.0 - fraction) * base[name] + fraction * component[name])
                    for name in ("oh12", "logU", "logNO", "lognH", "logAgeYr", "stellar_logZ_absolute")
                }
                mixtures.append({
                    "case_id": f"{anchor_id}_{family}_f{fraction:.2f}",
                    "anchor_id": anchor_id,
                    "family": family,
                    "secondary_hbeta_fraction": fraction,
                    "truth_convention": "underlying_HII_component" if family == "DIG" else "Hbeta_weighted_log_parameter_average",
                    "truth_oh12": truth_values["oh12"],
                    "truth_logU": truth_values["logU"],
                    "truth_logNO": truth_values["logNO"],
                    "truth_lognH": truth_values["lognH"],
                    "truth_source_logAgeYr": truth_values["logAgeYr"],
                    "truth_stellar_logZ_absolute": truth_values["stellar_logZ_absolute"],
                    "primary_oh12": float(base.oh12),
                    "secondary_oh12": float(component.oh12),
                    "primary_logU": float(base.logU),
                    "secondary_logU": float(component.logU),
                    **mix_ratios(base, component, fraction, targets),
                })
    mixture_frame = pd.DataFrame(mixtures)
    atomic_csv(mixture_frame, root / "mixture_cases.csv")
    summary = {
        "schema_version": 1,
        "scientific_role": "global abundance sensitivities and explicit DIG/multi-HII out-of-family spectra",
        "models": expected,
        "anchors": len(ANCHORS),
        "all_models_successful": True,
        "materiality_threshold_dex": threshold,
        "abundance_sensitivity_decisions": decisions,
        "abundance_family_decisions": family_decisions,
        "material_abundance_variants_to_include_in_envelope": material_variants,
        "mixture_cases": len(mixture_frame),
        "extended_physical_out_of_family_cases": len(physical_cases),
        "dig_cases": int((mixture_frame.family == "DIG").sum()),
        "multi_hii_cases": int((mixture_frame.family == "multi_HII").sum()),
        "robustness_cases_ready": bool(len(mixture_frame) and np.isfinite(mixture_frame[targets].to_numpy()).all()),
        "validation_gate_passed": True,
        "manifest_sha256": sha256_file(manifest_path),
        "abundance_line_shifts_sha256": sha256_file(root / "abundance_line_shifts.csv"),
        "mixture_cases_sha256": sha256_file(root / "mixture_cases.csv"),
        "physical_alternative_cases_sha256": sha256_file(root / "physical_alternative_cases.csv"),
    }
    output = Path(config["paths"]["supplemental_pilot_summary"])
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "summarize", "all", "status"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--pilot-config", default="config/scientific_validation_v3.yaml")
    args = parser.parse_args()
    config_path, pilot_path = Path(args.config), Path(args.pilot_config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    pilot = yaml.safe_load(pilot_path.read_text(encoding="utf-8"))
    root = Path(config["paths"]["run_root"]) / "validation/v31/supplemental_pilots"
    if args.action in {"prepare", "all"}:
        print(json.dumps({"prepared": len(prepare(config, pilot, pilot_path))}, indent=2), flush=True)
    if args.action in {"run", "all"}:
        run(config, pilot)
    if args.action in {"summarize", "all"}:
        print(json.dumps(summarize(config), indent=2), flush=True)
    if args.action == "status":
        path = root / "manifest.csv"
        manifest = pd.read_csv(path) if path.exists() else pd.DataFrame()
        print(json.dumps({"models": len(manifest), "states": manifest.status.value_counts().to_dict() if len(manifest) else {}}, indent=2))


if __name__ == "__main__":
    main()
