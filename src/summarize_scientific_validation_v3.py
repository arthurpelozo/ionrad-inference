"""Consolidate the completed pre-production scientific validation for v3."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import yaml

from production_grid_v2 import TARGET_NUMERATORS, sha256_file


COVARIANCE_SYSTEMATIC_GROUPS = {
    "ionizing_source": ["burst_single", "constant_binary_10Myr", "constant_binary_30Myr", "constant_binary_100Myr", "constant_single_30Myr"],
    "dust_depletion": ["dust_F0", "dust_F1"],
    "density_pressure_structure": ["constant_gas_pressure", "constant_total_pressure"],
    "geometry": ["closed_sphere"],
    "abundance_pattern": ["S_over_O_minus0p15", "S_over_O_plus0p15", "Ne_over_O_minus0p15", "Ne_over_O_plus0p15"],
}

# This deliberately extreme density-bounded model is a stress test, not a
# plausible draw from the target population.  Giving it nominal weight would
# let its 3.8-dex [O I] excursion erase useful information for ordinary H II
# dominated spectra.
ADVERSARIAL_SYSTEMATIC_GROUPS = {
    "extreme_boundedness": ["lyman_tau_1"],
}

# These runs move along a coordinate already represented by the production
# generator and its photon-hardness features.  They are scientifically useful
# diagnostics, but including their raw shifts in model discrepancy would count
# the same modeled freedom twice.
MODELED_SENSITIVITY_GROUPS = {
    "stellar_metallicity_generator": ["stellarZ_minus0p3", "stellarZ_minus0p6", "stellarZ_plus0p2"],
}

REPORTED_SYSTEMATIC_GROUPS = (
    COVARIANCE_SYSTEMATIC_GROUPS
    | MODELED_SENSITIVITY_GROUPS
    | ADVERSARIAL_SYSTEMATIC_GROUPS
)


def atomic_deterministic_npz(path: Path, **arrays) -> None:
    """Write a byte-stable compressed NumPy archive for checksum pinning."""

    temporary = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w") as archive:
        for name, value in arrays.items():
            payload = io.BytesIO()
            np.save(payload, np.asarray(value), allow_pickle=False)
            member = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = 0o600 << 16
            archive.writestr(member, payload.getvalue())
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--pilot-config", default="config/scientific_validation_v3.yaml")
    args = parser.parse_args()
    config_path, pilot_config_path = Path(args.config), Path(args.pilot_config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    pilot_config = yaml.safe_load(pilot_config_path.read_text(encoding="utf-8"))
    validation_root = Path(config["paths"]["run_root"]) / "validation"
    matched_root = Path(pilot_config["paths"]["root"]) / "matched"
    pilot_summary_path, manifest_path = matched_root / "pilot_summary.json", matched_root / "manifest.csv"
    if not pilot_summary_path.exists():
        raise FileNotFoundError("Summarize the matched Cloudy pilots first.")
    pilot_summary = json.loads(pilot_summary_path.read_text(encoding="utf-8"))
    manifest = pd.read_csv(manifest_path)
    current_pilot_config_hash = sha256_file(pilot_config_path)
    if pilot_summary.get("config_sha256") != current_pilot_config_hash:
        raise RuntimeError("Matched-pilot summary predates the current pilot configuration.")
    if pilot_summary.get("manifest_sha256") != sha256_file(manifest_path):
        raise RuntimeError("Matched-pilot manifest changed after its summary was created.")
    if not pilot_summary.get("all_models_successful") or (manifest.status != "success").any():
        raise RuntimeError("Matched Cloudy pilots are not complete and successful.")
    expected_variants = {value["id"] for value in pilot_config["variants"]}
    if set(manifest.variant_id) != expected_variants or manifest.model_id.duplicated().any():
        raise RuntimeError("Matched-pilot variants or identifiers differ from the configured design.")
    targets = list(config["emulator"]["targets"])
    for target, numerator in TARGET_NUMERATORS.items():
        manifest[target] = np.log10(manifest[numerator] / manifest.Hb_flux)
    baseline = manifest[manifest.variant_id == "baseline"].set_index("anchor_id")
    duplicate = manifest[manifest.variant_id == "dust_F0p5"].set_index("anchor_id")
    if len(baseline) != int(pilot_summary["anchors"]) or set(duplicate.index) != set(baseline.index):
        raise RuntimeError("Baseline and F*=0.5 duplicate do not span the same pilot anchors.")
    duplicate_max = float((duplicate[targets] - baseline[targets]).abs().to_numpy().max())
    reserved_anchor_ids = list(config["out_of_family_recovery"]["reserved_anchor_ids"])
    calibration_anchor_ids = [value for value in baseline.index if value not in reserved_anchor_ids]
    if not calibration_anchor_ids or not set(reserved_anchor_ids).issubset(set(baseline.index)):
        raise RuntimeError("Configured calibration/recovery pilot-anchor partition is invalid.")
    deviations, weights, direction_groups, direction_variants, direction_anchors, rows = [], [], [], [], [], []
    configured_groups = list(config["v31_validation"]["structural_discrepancy"]["nominal_groups"])
    if set(configured_groups) != set(COVARIANCE_SYSTEMATIC_GROUPS):
        raise RuntimeError("Configured nominal discrepancy groups differ from the implemented physical basis.")
    group_weights = config["v31_validation"]["structural_discrepancy"].get(
        "group_weights", {name: 1.0 / len(configured_groups) for name in configured_groups}
    )
    if set(group_weights) != set(configured_groups) or not np.isclose(sum(map(float, group_weights.values())), 1.0):
        raise RuntimeError("Structural-discrepancy group weights must cover the nominal groups and sum to one.")
    for group, variants in REPORTED_SYSTEMATIC_GROUPS.items():
        included_in_covariance = group in COVARIANCE_SYSTEMATIC_GROUPS
        group_weight = float(group_weights[group]) if included_in_covariance else 0.0
        for variant in variants:
            alternative = manifest[manifest.variant_id == variant].set_index("anchor_id")
            if set(alternative.index) != set(baseline.index):
                raise RuntimeError(f"Pilot variant {variant} does not span every baseline anchor.")
            delta_all = alternative.loc[baseline.index, targets] - baseline[targets]
            delta = delta_all.loc[calibration_anchor_ids].to_numpy(float)
            if included_in_covariance:
                per_row_weight = group_weight / (len(variants) * len(delta))
                deviations.extend(delta)
                weights.extend([per_row_weight] * len(delta))
                direction_groups.extend([group] * len(delta))
                direction_variants.extend([variant] * len(delta))
                direction_anchors.extend(calibration_anchor_ids)
            rows.append({
                "group": group,
                "variant_id": variant,
                "included_in_structural_covariance": included_in_covariance,
                "median_absolute_shift_dex": float(np.median(np.abs(delta))),
                "maximum_absolute_shift_dex": float(np.max(np.abs(delta))),
                "rms_shift_by_line_dex": {name: float(np.sqrt(np.mean(delta[:, index] ** 2))) for index, name in enumerate(targets)},
            })
    supplemental_summary_path = Path(config["paths"]["supplemental_pilot_summary"])
    collision_summary_path = Path(config["paths"]["sed_collision_summary"])
    if not supplemental_summary_path.exists() or not collision_summary_path.exists():
        raise FileNotFoundError("Complete the v3.1 collision and supplemental pilots before building the final discrepancy envelope.")
    supplemental = json.loads(supplemental_summary_path.read_text(encoding="utf-8"))
    collision = json.loads(collision_summary_path.read_text(encoding="utf-8"))
    flux_mapping_path = Path(config["paths"]["dex_to_flux_mapping_summary"])
    flux_mapping = json.loads(flux_mapping_path.read_text(encoding="utf-8")) if flux_mapping_path.exists() else {}
    shifts_path = supplemental_summary_path.parent / "abundance_line_shifts.csv"
    if supplemental.get("abundance_line_shifts_sha256") != sha256_file(shifts_path):
        raise RuntimeError("Supplemental abundance-shift table changed after summarization.")
    supplemental_shifts = pd.read_csv(shifts_path)
    for variant in supplemental.get("material_abundance_variants_to_include_in_envelope", []):
        block = supplemental_shifts[supplemental_shifts.variant_id == variant]
        delta = block[[f"delta_{name}_dex" for name in targets]].to_numpy(float)
        if len(delta) != int(supplemental["anchors"]):
            raise RuntimeError(f"Supplemental abundance variant {variant} does not span every anchor.")
        deviations.extend(delta)
        weights.extend([0.0] * len(delta))
        direction_groups.extend(["abundance_pattern"] * len(delta))
        direction_variants.extend([variant] * len(delta))
        direction_anchors.extend(block.anchor_id.astype(str).tolist())
        rows.append({
            "group": "abundance_pattern",
            "variant_id": variant,
            "included_in_structural_covariance": True,
            "median_absolute_shift_dex": float(np.median(np.abs(delta))),
            "maximum_absolute_shift_dex": float(np.max(np.abs(delta))),
            "rms_shift_by_line_dex": {name: float(np.sqrt(np.mean(delta[:, index] ** 2))) for index, name in enumerate(targets)},
            "source": "v3.1 supplemental global sensitivity",
        })
    deviations = np.asarray(deviations)
    # Preserve the declared total weight of each physical group even when the
    # number of simulated directions differs among groups.
    weights = np.asarray([
        float(group_weights[group]) / direction_groups.count(group)
        for group in direction_groups
    ])
    weights /= weights.sum()
    # B is the explicit low-rank collection of physically observed spectral
    # displacement directions.  Its product is the conservative envelope used
    # by the likelihood; it is not advertised as a population-estimated 14-D
    # covariance.
    raw_basis = (np.sqrt(weights)[:, None] * deviations).T
    raw_covariance = raw_basis @ raw_basis.T
    raw_covariance = (raw_covariance + raw_covariance.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(raw_covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = np.maximum(eigenvalues[order], 0.0), eigenvectors[:, order]
    fraction = np.cumsum(eigenvalues) / max(float(eigenvalues.sum()), np.finfo(float).tiny)
    minimum_fraction = float(config["v31_validation"]["structural_discrepancy"]["minimum_correlated_variance_explained"])
    maximum_rank = int(config["v31_validation"]["structural_discrepancy"]["maximum_correlated_rank"])
    rank = min(int(np.searchsorted(fraction, minimum_fraction) + 1), maximum_rank)
    explained = float(fraction[rank - 1])
    if explained < minimum_fraction:
        raise RuntimeError("The configured maximum discrepancy rank cannot preserve the required physical variance.")
    basis = eigenvectors[:, :rank] * np.sqrt(eigenvalues[:rank])[None, :]
    correlated = basis @ basis.T
    residual_variance = np.maximum(np.diag(raw_covariance - correlated), 0.0)
    ridge = max(float(np.trace(raw_covariance) / len(raw_covariance)), 1e-8) * 1e-6
    residual_variance += ridge
    covariance = correlated + np.diag(residual_variance)
    covariance_path = Path(config["paths"]["structural_systematics_covariance"])
    covariance_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_deterministic_npz(
        covariance_path,
        targets=np.asarray(targets),
        covariance_dex2=covariance,
        basis_dex=basis,
        direction_weights=weights,
        direction_groups=np.asarray(direction_groups),
        direction_variants=np.asarray(direction_variants),
        direction_anchors=np.asarray(direction_anchors),
        raw_direction_basis_dex=raw_basis,
        residual_variance_dex2=residual_variance,
        correlated_variance_explained=np.asarray(explained),
        ridge_dex2=np.asarray(ridge),
        construction=np.asarray("declared-weight rank-limited physical displacement basis plus diagonal residual and numerical ridge; extreme optical-depth and in-family generator shifts excluded"),
    )
    minimum_covariance_eigenvalue = float(np.linalg.eigvalsh(covariance).min())
    calibration_path = Path(pilot_config["paths"]["root"]) / "dust_calibration/dust_compensation.json"
    dust_calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if dust_calibration.get("config_sha256") != current_pilot_config_hash:
        raise RuntimeError("Dust calibration predates the current pilot configuration.")
    production_dust = config["grid"]["dust"]
    production_fstar_key = f"{float(production_dust['fstar']):.3f}"
    calibrated = dust_calibration["compensation"].get(production_fstar_key)
    production_dust_match = bool(
        calibrated
        and production_dust.get("parameter_convention") == "requested oh12 is realized post-depletion gas-phase O/H"
        and abs(float(production_dust["metal_scale_compensation_dex"]) - float(calibrated["metal_scale_compensation_dex"])) <= 5e-4
        and abs(float(production_dust["nitrogen_compensation_dex"]) - float(calibrated["nitrogen_compensation_dex"])) <= 5e-4
    )
    source_summary_path = validation_root / "source_hardness/hardness_summary.json"
    composite_summary_path = validation_root / "derived_source_hardness/hardness_summary.json"
    sample_context_path = validation_root / "sample_context/selection_dig_audit.json"
    observation_path = Path(config["paths"]["observation_metadata"])
    source, composite = (json.loads(path.read_text(encoding="utf-8")) for path in (source_summary_path, composite_summary_path))
    sample_context = json.loads(sample_context_path.read_text(encoding="utf-8")) if sample_context_path.exists() else {}
    observation = json.loads(observation_path.read_text(encoding="utf-8"))
    dimensionality = source["dimensionality"]
    ready = bool(
        pilot_summary["dust_fixed_gas_abundance_gate_passed"]
        and duplicate_max <= 1e-6
        and observation.get("selection_rebuilt_directly_from_raw_fits") is True
        and observation.get("external_identity_unique") is True
        and production_dust_match
        and minimum_covariance_eigenvalue > 0
        and collision.get("validation_gate_passed") is True
        and supplemental.get("validation_gate_passed") is True
        and supplemental.get("robustness_cases_ready") is True
        and flux_mapping.get("validation_gate_passed") is True
        and flux_mapping.get("structural_envelope_sha256") == sha256_file(covariance_path)
        and config["grid"].get("scientific_design_status") == "ACCEPTED_FOR_PRODUCTION"
    )
    summary = {
        "schema_version": 1,
        "ready_for_production": ready,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "production_baseline": {
            "source": "BPASS v2.3 binary instantaneous-burst manifold",
            "source_catalog_parameters": ["h_He", "h_Oplus", "h_Neplus", "h_Heplus"],
            "source_generator_only_coordinates": ["source_logAgeYr", "stellar_logZ_absolute"],
            "dust_depletion": "Jenkins2009 F*=0.5 plus ISM grains at fixed realized gas O/H and N/O",
            "density_law": config["grid"]["density_law"],
            "geometry": config["grid"]["geometry"],
            "boundedness": "ionization bounded",
        },
        "decisions": {
            "source_parameterization": "latent BPASS binary-burst generator coordinates select the full SED; integrated photon ratios are derived outputs only because raw h_He and h_Oplus have demonstrated high-energy spectral collisions",
            "literal_Teff_or_stellar_age": "not reported",
            "stellar_to_gas_metallicity_tie": "removed; stellar metallicity is an independent generator coordinate",
            "stellar_metallicity_pilot_shifts": "reported as in-family diagnostics but excluded from the structural envelope and out-of-family truth gates to avoid double counting modeled SED freedom",
            "raw_flux_likelihood": "accepted; Hbeta is modeled as a measured flux with a positive nuisance normalization",
            "intrinsic_balmer_ratios": "predicted by Cloudy",
            "negative_weak_fluxes": "retained",
            "posterior_predictive_checks": "integrated over 128 posterior draws per object, with replicated-discrepancy p-values and per-line median standardized residuals",
            "sample_scope": "primary four-line/BPT sample with EW(Halpha)>14 A; full selected sample is sensitivity only",
            "DIG": "not a per-galaxy axis; explicit DIG and multi-HII out-of-family mixture recovery is required",
            "discrete_physics": "propagated through a declared-weight low-rank physical discrepancy envelope and checked by post-emulator out-of-family recovery",
            "extreme_optical_depth": "excluded from the nominal envelope and retained as an adversarial stress test",
            "global_abundance_sensitivities": "C/O, He/H, and Ar/O are tested at eight anchors; both signed directions of every family exceeding 0.05 dex enter the abundance-pattern discrepancy group",
        },
        "hardness_dimensionality": dimensionality,
        "composite_source_dimensionality": composite["dimensionality"],
        "dust_calibration": {
            "gate_passed": pilot_summary["dust_fixed_gas_abundance_gate_passed"],
            "production_configuration_matches_calibration": production_dust_match,
            "maximum_logOH_error_dex": pilot_summary["maximum_dust_gas_logOH_error_dex"],
            "maximum_logNO_error_dex": pilot_summary["maximum_dust_gas_logNO_error_dex"],
        },
        "matched_pilots": {
            "models": len(manifest), "anchors": int(manifest.anchor_id.nunique()),
            "all_successful": True, "dust_F0p5_duplicate_maximum_difference_dex": duplicate_max,
            "systematic_variants": rows,
            "pilot_summary_sha256": sha256_file(pilot_summary_path),
            "manifest_sha256": sha256_file(manifest_path),
        },
        "sed_collision_validation": collision,
        "supplemental_validation": supplemental,
        "dex_to_flux_mapping_validation": flux_mapping,
        "structural_discrepancy_envelope": {
            "path": str(covariance_path), "sha256": sha256_file(covariance_path),
            "units": "dex^2 in intrinsic log10(line/Hbeta)",
            "construction": "declared-weight rank-limited physical displacement basis plus diagonal residual and numerical ridge; generator shifts and extreme optical depth excluded",
            "declared_group_weights": {name: float(value) for name, value in group_weights.items()},
            "basis_directions": int(basis.shape[1]),
            "basis_rank_before_independent_residual": int(np.linalg.matrix_rank(basis)),
            "correlated_variance_explained": explained,
            "independent_residual_variance_by_line_dex2": {name: float(value) for name, value in zip(targets, residual_variance)},
            "marginal_standard_deviation_by_line_dex": {
                name: float(value) for name, value in zip(targets, np.sqrt(np.diag(covariance)))
            },
            "minimum_eigenvalue_dex2": minimum_covariance_eigenvalue,
            "important_limit": "six calibration anchors define a conservative global envelope rather than an empirical population distribution; two disjoint anchors are reserved for out-of-family recovery",
            "extreme_optical_depth_is_adversarial_only": True,
            "calibration_anchor_ids": calibration_anchor_ids,
            "reserved_out_of_family_recovery_anchor_ids": reserved_anchor_ids,
        },
        "sample_context": sample_context,
        "observation_table_sha256": sha256_file(Path(config["paths"]["selected_catalog"])),
        "source_hardness_summary_sha256": sha256_file(source_summary_path),
        "composite_hardness_summary_sha256": sha256_file(composite_summary_path),
        "remaining_gates_before_user_launch": [] if ready else ["freeze accepted configuration and artifact checksums"],
        "remaining_gates_after_user_launch": ["complete production Cloudy grid", "observed-domain validation", "independent emulator validation including error versus training distance", "same-family synthetic recovery and SBC", "out-of-family physical and mixture recovery", "selection-forward recovery", "100 and 1000 object prior/calibration/[O I] sensitivity", "staged survey posterior-predictive gates"],
    }
    output = Path(config["paths"]["scientific_validation_summary"])
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    markdown = output.with_suffix(".md")
    markdown.write_text(
        "# IonRad v3 scientific validation\n\n"
        f"**Ready for production:** {'YES' if ready else 'NO'}\n\n"
        "The v3.1 pre-production validation selects the complete BPASS binary-burst SED through latent generator coordinates and reports photon-hardness measures only as derived quantities. It removes the stellar--gas metallicity tie, uses a raw-flux likelihood, fixes depleted grids to realized gas-phase O/H, and restricts the primary scope with EW(Halpha). Discrete physical assumptions enter through a low-rank conservative discrepancy envelope and explicit robustness tests.\n\n"
        f"Matched Cloudy pilots: {len(manifest)} models at {manifest.anchor_id.nunique()} anchors; all successful.\n\n"
        "The production grid and galaxy inference have not been started by this validation.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    if not ready:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
