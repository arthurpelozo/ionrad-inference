"""Post-grid, noise-aware support audit without changing the v3.1 code freeze.

This is a conservative *pre-emulator* reach test.  It is not a posterior
predictive goodness-of-fit test or a substitute for the staged survey gates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from astropy.io import fits
from scipy.stats import binom, norm

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import extinction_k
from provenance_v3 import atomic_replace, file_sha256, verify_manifest


AMENDMENT_FILES = (
    "config/observable_domain_v32.yaml",
    "config/emulator_calibration_v32.yaml",
    "src/validate_grid_domain_v32.py",
    "src/check_line_diagnostics_v32.py",
    "src/calibrate_emulator_uncertainty_v32.py",
    "src/train_calibrated_emulator_v32.py",
    "src/resume_pipeline_v32.py",
)


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def verify_amendment(path: Path) -> tuple[bool, dict]:
    if not path.is_file():
        return False, {"missing_amendment_manifest": str(path)}
    frozen = json.loads(path.read_text(encoding="utf-8"))
    actual = {name: file_sha256(Path(name)) for name in AMENDMENT_FILES}
    differences = {
        name: {"frozen": frozen.get("files", {}).get(name), "actual": digest}
        for name, digest in actual.items()
        if frozen.get("files", {}).get(name) != digest
    }
    extra = sorted(set(frozen.get("files", {})) - set(AMENDMENT_FILES))
    return not differences and not extra, {"differences": differences, "extra": extra}


def support_contrast(
    line_flux: np.ndarray,
    line_error: np.ndarray,
    hb_flux: np.ndarray,
    hb_error: np.ndarray,
    lower_ratio: float,
    upper_ratio: float,
) -> np.ndarray:
    """Maximal one-sided Gaussian contrast against a positive ratio interval.

    For a true ratio within [lo, hi], each signed contrast has mean <= 0
    and unit variance under independent Gaussian line/Hbeta flux noise before
    sample selection.  The union bound gives P(max contrast > z) <= 2 Phi(-z)
    in that reference model.  Unlike a log ratio, this remains defined for
    negative, low-S/N numerator fluxes.
    """

    lower = (lower_ratio * hb_flux - line_flux) / np.hypot(
        line_error, lower_ratio * hb_error
    )
    upper = (line_flux - upper_ratio * hb_flux) / np.hypot(
        line_error, upper_ratio * hb_error
    )
    return np.maximum(lower, upper)


def model_ratio_bounds(grid: pd.DataFrame, target: str, config: dict) -> tuple[float, float]:
    _, _, wavelength = TARGET_OBSERVATIONS[target]
    delta_k = float(extinction_k(np.asarray([wavelength]), config)[0]) - float(
        extinction_k(np.asarray([4861.32]), config)[0]
    )
    intrinsic = grid[target].to_numpy(float)
    ebv_low, ebv_high = map(float, config["inference"]["ebv_bounds"])
    extrema = np.concatenate(
        [intrinsic - 0.4 * ebv_low * delta_k, intrinsic - 0.4 * ebv_high * delta_k]
    )
    return float(10 ** np.min(extrema)), float(10 ** np.max(extrema))


def support_results(observed: pd.DataFrame, grid: pd.DataFrame, config: dict, settings: dict) -> dict:
    targets = list(config["emulator"]["targets"])
    scales = config["inference"]["formal_error_scale_by_line"]
    floor = float(config["inference"]["calibration_fractional_floor"])
    hb = observed.Hb_flux.to_numpy(float)
    hb_formal = observed.Hb_err.to_numpy(float) * float(scales["Hb"])
    hb_error = np.hypot(hb_formal, floor * np.maximum(np.abs(hb), hb_formal))
    sigma = float(settings["contrast_sigma"])
    familywise_alpha = float(settings["familywise_alpha"])
    if sigma <= 0 or not 0 < familywise_alpha < 1:
        raise ValueError("Invalid support-test significance settings.")
    probability_bound = float(2 * norm.sf(sigma))
    by_target = {}
    for target in targets:
        flux_column, error_column, _ = TARGET_OBSERVATIONS[target]
        line = observed[flux_column].to_numpy(float)
        formal = observed[error_column].to_numpy(float) * float(scales[target])
        error = np.hypot(formal, floor * np.maximum(np.abs(line), formal))
        usable = (
            np.isfinite(line) & np.isfinite(error) & np.isfinite(hb)
            & np.isfinite(hb_error) & (formal > 0) & (hb_formal > 0) & (hb > 0)
        )
        lower, upper = model_ratio_bounds(grid, target, config)
        contrast = support_contrast(
            line[usable], error[usable], hb[usable], hb_error[usable], lower, upper
        )
        n = len(contrast)
        threshold = int(binom.ppf(1 - familywise_alpha / len(targets), n, probability_bound))
        count = int(np.count_nonzero(contrast > sigma))
        passed = bool(n >= int(settings["minimum_usable_observations_per_target"]) and count <= threshold)
        by_target[target] = {
            "usable_observations": n,
            "model_ratio_bounds": [lower, upper],
            "count_beyond_3sigma": count if sigma == 3 else None,
            "count_beyond_configured_sigma": count,
            "count_beyond_4sigma": int(np.count_nonzero(contrast > 4)),
            "count_beyond_5sigma": int(np.count_nonzero(contrast > 5)),
            "maximum_contrast_sigma": float(np.max(contrast)),
            "binomial_upper_count_at_familywise_alpha": threshold,
            "unselected_gaussian_reference_pvalue_not_a_formal_selected_sample_pvalue": float(
                binom.sf(count - 1, n, probability_bound)
            ),
            "passed": passed,
        }
    return {
        "comparison_space": "linear_catalog_flux_with_inflated_line_errors_and_calibration_floor",
        "selection_conditioning": "same immutable primary sample; no additional numerator S/N cut",
        "selection_caveat": "The binomial bound is an operational gross-support reference, not a formal p-value after BPT/EW/line-detection selection. The frozen selection-forward simulation and posterior-predictive stage gates remain required.",
        "extinction_bounds": list(map(float, config["inference"]["ebv_bounds"])),
        "contrast_sigma": sigma,
        "per_observation_two_sided_probability_upper_bound_under_independent_gaussian_noise": probability_bound,
        "familywise_alpha": familywise_alpha,
        "by_target": by_target,
        "passed": all(row["passed"] for row in by_target.values()),
    }


def duplicate_pairs(index_path: Path, selected_rows: set[int], info, maximum_dv: float) -> np.ndarray:
    pairs = []
    with index_path.open(encoding="ascii") as stream:
        for line in stream:
            indices = list(map(int, line.split()))
            if indices[0] in selected_rows:
                pairs.extend((indices[0], other) for other in indices[1:] if other >= 0 and other != indices[0])
    if not pairs:
        return np.empty((0, 2), dtype=np.int64)
    unique = np.unique(np.sort(np.asarray(pairs, dtype=np.int64), axis=1), axis=0)
    first = np.asarray(info["Z"][unique[:, 0]], dtype=float)
    second = np.asarray(info["Z"][unique[:, 1]], dtype=float)
    delta_v = 299792.458 * np.abs(first - second) / (1 + 0.5 * (first + second))
    return unique[np.isfinite(delta_v) & (delta_v < maximum_dv)]


def duplicate_ratio_diagnostic(lines, pairs: np.ndarray, numerator: str, denominator: str,
                               numerator_scale: float, denominator_scale: float, snr: float) -> dict:
    a = np.asarray(lines[numerator + "_FLUX"][pairs], float)
    ae = np.asarray(lines[numerator + "_FLUX_ERR"][pairs], float)
    b = np.asarray(lines[denominator + "_FLUX"][pairs], float)
    be = np.asarray(lines[denominator + "_FLUX_ERR"][pairs], float)
    usable = (
        np.isfinite(a).all(axis=1) & np.isfinite(ae).all(axis=1)
        & np.isfinite(b).all(axis=1) & np.isfinite(be).all(axis=1)
        & (ae > 0).all(axis=1) & (be > 0).all(axis=1)
        & (a / ae >= snr).all(axis=1) & (b / be >= snr).all(axis=1)
    )
    if not np.any(usable):
        return {"pairs": 0, "normalized_mad": None, "fraction_above_3sigma": None}
    log_ratio = np.log(a[usable] / b[usable])
    log_error = np.hypot(
        numerator_scale * ae[usable] / a[usable],
        denominator_scale * be[usable] / b[usable],
    )
    residual = (log_ratio[:, 0] - log_ratio[:, 1]) / np.hypot(log_error[:, 0], log_error[:, 1])
    center = float(np.median(residual))
    return {
        "pairs": int(np.count_nonzero(usable)),
        "normalized_mad": float(1.4826 * np.median(np.abs(residual - center))),
        "fraction_above_3sigma": float(np.mean(np.abs(residual - center) > 3)),
        "fraction_above_4sigma": float(np.mean(np.abs(residual - center) > 4)),
    }


def balmer_diagnostics(observed: pd.DataFrame, grid: pd.DataFrame, config: dict,
                       amendment: dict) -> dict:
    settings = amendment["balmer_diagnostics"]
    snr = float(settings["high_snr_threshold"])
    valid = np.ones(len(observed), dtype=bool)
    for name in ("Ha", "Hb", "Hg", "Hd"):
        flux = observed[f"{name}_flux"].to_numpy(float)
        error = observed[f"{name}_err"].to_numpy(float)
        valid &= np.isfinite(flux) & np.isfinite(error) & (error > 0) & (flux / error >= snr)
    high = observed.loc[valid].copy()
    model_max = float(np.max(10 ** (grid.Hd_Hb.to_numpy(float) - grid.Hg_Hb.to_numpy(float))))
    ratio = high.Hd_flux.to_numpy(float) / high.Hg_flux.to_numpy(float)
    formal_sigma = ratio * np.hypot(
        high.Hd_err.to_numpy(float) / high.Hd_flux.to_numpy(float),
        high.Hg_err.to_numpy(float) / high.Hg_flux.to_numpy(float),
    )
    significance = (ratio - model_max) / formal_sigma
    outlier_mask = significance > 3
    outlier_rows = high.loc[outlier_mask, "source_row"].to_numpy(int)
    reference = amendment["official_duplicate_index"]
    with fits.open(config["paths"]["raw_info_catalog"], memmap=True) as info_hdu, fits.open(
        config["paths"]["raw_line_catalog"], memmap=True
    ) as line_hdu:
        info, lines = info_hdu[1].data, line_hdu[1].data
        pairs = duplicate_pairs(
            Path(reference["path"]), set(observed.source_row.astype(int)), info,
            float(reference["maximum_velocity_separation_km_s"]),
        )
        indices = high.source_row.to_numpy(int)
        hd_chisq = np.asarray(lines["H_DELTA_CHISQ"][indices], float)
        hg_chisq = np.asarray(lines["H_GAMMA_CHISQ"][indices], float)
        scales = config["inference"]["formal_error_scale_by_line"]
        repeat = {
            "Hd_Hg": {
                str(level): duplicate_ratio_diagnostic(
                    lines, pairs, "H_DELTA", "H_GAMMA", 1.0, 1.0, level
                ) for level in (5, 10, 20)
            },
            "ArIII_Hb": {
                str(level): duplicate_ratio_diagnostic(
                    lines, pairs, "ARIII7135", "H_BETA",
                    float(scales["ArIII7135_Hb"]), float(scales["Hb"]), level
                ) for level in (5, 10, 20)
            },
        }
        repeat_confirmations = []
        for source in outlier_rows:
            matching = pairs[(pairs[:, 0] == source) | (pairs[:, 1] == source)]
            for first, second in matching:
                other = int(second if first == source else first)
                hd, hg = float(lines["H_DELTA_FLUX"][other]), float(lines["H_GAMMA_FLUX"][other])
                if hd > 0 and hg > 0:
                    repeat_confirmations.append({
                        "source_row": int(source), "repeat_source_row": other,
                        "repeat_Hd_Hg": hd / hg,
                        "repeat_above_model_max": bool(hd / hg > model_max),
                    })
    return {
        "high_snr_threshold_formal": snr,
        "high_snr_spectra": len(high),
        "model_intrinsic_Hd_Hg_maximum": model_max,
        "observed_Hd_Hg_median": float(np.median(ratio)),
        "observed_above_model_maximum": int(np.count_nonzero(ratio > model_max)),
        "observed_above_model_maximum_by_3_formal_sigma": int(np.count_nonzero(outlier_mask)),
        "high_ratio_outlier_source_rows": outlier_rows.tolist(),
        "median_Hd_fit_chisq_outlier": float(np.median(hd_chisq[outlier_mask])),
        "median_Hd_fit_chisq_other": float(np.median(hd_chisq[~outlier_mask])),
        "median_Hg_fit_chisq_outlier": float(np.median(hg_chisq[outlier_mask])),
        "median_Hg_fit_chisq_other": float(np.median(hg_chisq[~outlier_mask])),
        "unique_repeat_pairs_after_velocity_cut": len(pairs),
        "repeat_error_diagnostics": repeat,
        "outlier_repeat_comparisons": repeat_confirmations,
        "diagnostic_complete": bool(
            len(high) >= int(settings["minimum_high_snr_spectra"])
            and repeat["Hd_Hg"]["20"]["pairs"] >= int(settings["minimum_repeat_pairs_hd_hg_snr20"])
            and repeat["ArIII_Hb"]["10"]["pairs"] >= int(settings["minimum_repeat_pairs_ar_hb_snr10"])
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amendment", default="config/observable_domain_v32.yaml")
    parser.add_argument("--authorize-emulator", action="store_true")
    args = parser.parse_args()
    amendment_path = Path(args.amendment)
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    if amendment.get("schema_version") != 1:
        raise ValueError("Unsupported domain-amendment schema.")
    config_path = Path(amendment["base_config"])
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_manifest = Path(config["paths"]["code_manifest"])
    base_ok, base_detail = verify_manifest(base_manifest)
    amendment_manifest = Path(amendment["amendment_manifest"])
    amendment_ok, amendment_detail = verify_amendment(amendment_manifest)
    if not base_ok or not amendment_ok:
        raise RuntimeError(f"Frozen-code provenance failed: base={base_detail}; amendment={amendment_detail}")
    reference = amendment["official_duplicate_index"]
    if file_sha256(Path(reference["path"])) != reference["sha256"]:
        raise RuntimeError("The official duplicate index differs from its pinned checksum.")
    root = Path(config["paths"]["grid_root"])
    grid_path, summary_path = root / "production_grid.csv.gz", root / "production_grid_summary.json"
    old_path, output = root / "observable_domain_validation.json", root / "observable_domain_validation_v32.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    old = json.loads(old_path.read_text(encoding="utf-8"))
    grid_hash, config_hash = file_sha256(grid_path), file_sha256(config_path)
    selected_path = Path(config["paths"]["selected_catalog"])
    selected_hash = file_sha256(selected_path)
    old_hash = file_sha256(old_path)
    if not (summary.get("full_design_complete") and summary.get("all_models_successful")):
        raise RuntimeError("The physical CLOUDY grid is incomplete.")
    if (
        summary.get("grid_sha256") != grid_hash
        or summary.get("config_sha256") != config_hash
        or summary.get("code_manifest_sha256") != file_sha256(base_manifest)
        or selected_hash != config["checksums"]["selected_catalog_sha256"]
        or old.get("grid_sha256") != grid_hash
        or old.get("selected_catalog_sha256") != selected_hash
    ):
        raise RuntimeError("Original grid, sample, or failed-gate provenance differs from its freeze.")
    accepted_report_hashes = {old_hash}
    if output.exists():
        accepted_report_hashes.add(file_sha256(output))
    if summary.get("observable_domain_validation_sha256") not in accepted_report_hashes:
        raise RuntimeError("The current grid summary points to an unknown domain report.")
    targets = list(config["emulator"]["targets"])
    needed = {"source_row", "primary_HII_EW", "Hb_flux", "Hb_err", "Ha_flux", "Ha_err", "Hg_flux", "Hg_err", "Hd_flux", "Hd_err"}
    for target in targets:
        flux, error, _ = TARGET_OBSERVATIONS[target]
        needed.update((flux, error))
    observed = pd.read_csv(selected_path, usecols=sorted(needed))
    primary = observed.primary_HII_EW.astype(str).str.lower().isin(("true", "1", "yes"))
    observed = observed.loc[primary].reset_index(drop=True)
    if len(observed) != int(config["sample"]["expected_primary_rows"]):
        raise RuntimeError("Primary sample row count differs from the frozen design.")
    grid = pd.read_csv(grid_path, usecols=targets)
    support = support_results(observed, grid, config, amendment["support_test"])
    balmer = balmer_diagnostics(observed, grid, config, amendment)
    multivariate_passed = old["multivariate_gate"]["passed"] is True
    passed = bool(support["passed"] and balmer["diagnostic_complete"] and multivariate_passed)
    report = {
        "schema_version": 2,
        "scientific_role": "post-grid noise-aware pre-emulator support amendment",
        "emulator_training_gate_passed": passed,
        "full_survey_authorized": False,
        "original_noiseless_range_gate_passed": old["range_gate_passed"],
        "inherited_core_multivariate_gate_passed": multivariate_passed,
        "support": support,
        "balmer_and_repeat_diagnostics": balmer,
        "required_followup": {
            "high_sigma_tail_lines": [
                target for target, result in support["by_target"].items()
                if result["count_beyond_4sigma"] > int(binom.ppf(
                    1 - float(amendment["support_test"]["familywise_alpha"]) / len(targets),
                    result["usable_observations"], 2 * norm.sf(4),
                ))
            ],
            "stage_100_and_1000_specific_line_gate": amendment["balmer_diagnostics"]["unresolved_lines_required_to_pass_stage_100_and_1000"],
            "note": "The 3-sigma support gate allows emulator training only; posterior-predictive, recovery, selection, and line-specific stage gates remain mandatory before the large survey.",
        },
        "provenance": {
            "grid_sha256": grid_hash,
            "selected_catalog_sha256": selected_hash,
            "base_config_sha256": config_hash,
            "base_code_manifest_sha256": file_sha256(base_manifest),
            "amendment_manifest_sha256": file_sha256(amendment_manifest),
            "amendment_config_sha256": file_sha256(amendment_path),
            "official_duplicate_index_sha256": file_sha256(Path(reference["path"])),
            "original_domain_report_sha256": old_hash,
        },
    }
    atomic_json(report, output)
    if args.authorize_emulator:
        summary["legacy_observable_domain_validation_sha256"] = old_hash
        summary["observable_domain_validation_path"] = str(output)
        summary["observable_domain_validation_sha256"] = file_sha256(output)
        summary["observable_domain_amendment_manifest_sha256"] = file_sha256(amendment_manifest)
        summary["observable_domain_gate_passed"] = passed
        summary["production_grid_authorized_for_emulator_training"] = passed
        summary["full_survey_authorized_by_domain_amendment"] = False
        atomic_json(summary, summary_path)
        ready_path = root / "POST_GRID_V32_READY.json"
        if passed:
            atomic_json({
                "schema_version": 1,
                "ready_for_emulator_training": True,
                "full_survey_authorized": False,
                "observable_domain_validation_v32_sha256": file_sha256(output),
                "grid_sha256": grid_hash,
                "base_code_manifest_sha256": file_sha256(base_manifest),
                "amendment_manifest_sha256": file_sha256(amendment_manifest),
            }, ready_path)
        elif ready_path.exists():
            ready_path.unlink()
    print(json.dumps({
        "emulator_training_gate_passed": passed,
        "authorized_in_grid_summary": bool(args.authorize_emulator and passed),
        "report": str(output),
        "required_followup": report["required_followup"],
    }, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
