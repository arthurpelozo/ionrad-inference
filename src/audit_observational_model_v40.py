"""Repeat-observation audit for the IonRad v4 observation model.

This module is intentionally diagnostic.  It does not change the frozen
selection, flux table, likelihood, emulator, or any posterior.  Its purpose is
to measure what the DR7 repeat observations can identify before a v4
observation-model amendment is written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import yaml

from audit_prebatch_v39 import repeat_groups
from inference_v2 import TARGET_OBSERVATIONS
from production_grid_v2 import sha256_file
from provenance_v3 import atomic_replace, file_sha256
from validate_grid_domain_v32 import duplicate_pairs


RAW_NAMES = {
    "Ha_Hb": "H_ALPHA",
    "Hg_Hb": "H_GAMMA",
    "Hd_Hb": "H_DELTA",
    "OIII5007_Hb": "OIII_5007",
    "OIII4363_Hb": "OIII_4363",
    "NII6584_Hb": "NII_6584",
    "OII3726_Hb": "OII_3726",
    "OII3729_Hb": "OII_3729",
    "SII6717_Hb": "SII_6717",
    "SII6731_Hb": "SII_6731",
    "OI6300_Hb": "OI_6300",
    "HeI5876_Hb": "HEI_5876",
    "ArIII7135_Hb": "ARIII7135",
    "NeIII3869_Hb": "NEIII_3869",
}


def atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def normalized_mad(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan")
    center = np.median(values)
    return float(1.4826 * np.median(np.abs(values - center)))


def cluster_bootstrap_interval(
    values: np.ndarray,
    cluster_labels: np.ndarray,
    statistic,
    resamples: int,
    seed: int,
) -> list[float] | None:
    """Return a percentile interval while keeping repeat systems intact."""
    values = np.asarray(values)
    cluster_labels = np.asarray(cluster_labels)
    usable = np.isfinite(values) if values.ndim == 1 else np.isfinite(values).all(
        axis=tuple(range(1, values.ndim))
    )
    values, cluster_labels = values[usable], cluster_labels[usable]
    unique, inverse = np.unique(cluster_labels, return_inverse=True)
    if not len(values) or len(unique) < 2 or resamples <= 0:
        return None
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(resamples):
        chosen = rng.integers(0, len(unique), size=len(unique))
        multiplicity = np.bincount(chosen, minlength=len(unique))
        index = np.repeat(np.arange(len(values)), multiplicity[inverse])
        raw_estimate = statistic(values[index])
        if raw_estimate is None:
            continue
        estimate = float(raw_estimate)
        if np.isfinite(estimate):
            estimates.append(estimate)
    if len(estimates) < max(20, resamples // 2):
        return None
    return np.quantile(estimates, [0.025, 0.975]).astype(float).tolist()


def pair_cluster_labels(
    pairs: np.ndarray, group_by_source: dict[int, int]
) -> np.ndarray:
    pairs = np.asarray(pairs)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(f"Expected an N by 2 repeat-pair array, received {pairs.shape}.")
    labels = []
    for first, second in pairs:
        first_label = group_by_source[int(first)]
        second_label = group_by_source[int(second)]
        if first_label != second_label:
            raise RuntimeError("A repeat pair spans two connected-system labels.")
        labels.append(first_label)
    return np.asarray(labels, dtype=np.int64)


def pair_sigma(
    flux: np.ndarray,
    error: np.ndarray,
    scale: float,
    floor: float,
) -> np.ndarray:
    per_spectrum = (scale * error) ** 2 + (
        floor * np.maximum(np.abs(flux), scale * error)
    ) ** 2
    return np.sqrt(per_spectrum[:, 0] + per_spectrum[:, 1])


def solve_flux_error_scale(
    flux: np.ndarray,
    error: np.ndarray,
    floor: float,
) -> float:
    delta = flux[:, 0] - flux[:, 1]

    def width(scale: float) -> float:
        return normalized_mad(delta / pair_sigma(flux, error, scale, floor))

    low, high = 0.05, 30.0
    if width(low) <= 1.0:
        return low
    if width(high) >= 1.0:
        return float("nan")
    return float(brentq(lambda value: width(value) - 1.0, low, high))


def usable_flux_pairs(flux: np.ndarray, error: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(flux).all(axis=1)
        & np.isfinite(error).all(axis=1)
        & (error > 0).all(axis=1)
    )


def flux_repeat_summary(
    flux: np.ndarray,
    error: np.ndarray,
    floor: float,
    thresholds: list[float],
    minimum_pairs: int,
    cluster_labels: np.ndarray | None = None,
    bootstrap_resamples: int = 0,
    bootstrap_seed: int = 0,
) -> dict:
    usable = usable_flux_pairs(flux, error)
    flux, error = flux[usable], error[usable]
    labels = None if cluster_labels is None else np.asarray(cluster_labels)[usable]
    scale = solve_flux_error_scale(flux, error, floor)
    standardized = (flux[:, 0] - flux[:, 1]) / pair_sigma(
        flux, error, scale, floor
    )
    by_snr = {}
    minimum_snr = np.min(np.abs(flux / error), axis=1)
    for threshold in thresholds:
        chosen = minimum_snr >= threshold
        by_snr[str(threshold)] = {
            "pairs": int(np.count_nonzero(chosen)),
            "fitted_scale": (
                solve_flux_error_scale(flux[chosen], error[chosen], floor)
                if np.count_nonzero(chosen) >= minimum_pairs
                else None
            ),
        }
    center = float(np.median(standardized))
    result = {
        "pairs": len(flux),
        "fitted_formal_error_scale_with_fractional_floor": scale,
        "standardized_core_mad": normalized_mad(standardized),
        "fraction_beyond_3_core_sigma": float(
            np.mean(np.abs(standardized - center) > 3.0)
        ),
        "by_minimum_raw_snr": by_snr,
    }
    if labels is not None:
        packed = np.stack((flux, error), axis=1)
        result["fitted_scale_cluster_bootstrap_95pct_interval"] = (
            cluster_bootstrap_interval(
                packed,
                labels,
                lambda draw: solve_flux_error_scale(
                    draw[:, 0], draw[:, 1], floor
                ),
                bootstrap_resamples,
                bootstrap_seed,
            )
        )
    return result


def ratio_repeat_values(
    numerator_flux: np.ndarray,
    numerator_error: np.ndarray,
    denominator_flux: np.ndarray,
    denominator_error: np.ndarray,
    numerator_scale: float,
    denominator_scale: float,
    floor: float,
    snr: float,
) -> tuple[np.ndarray, np.ndarray]:
    usable = (
        usable_flux_pairs(numerator_flux, numerator_error)
        & usable_flux_pairs(denominator_flux, denominator_error)
        & (numerator_flux > 0).all(axis=1)
        & (denominator_flux > 0).all(axis=1)
        & (numerator_flux / numerator_error >= snr).all(axis=1)
        & (denominator_flux / denominator_error >= snr).all(axis=1)
    )
    a, ae = numerator_flux[usable], numerator_error[usable]
    b, be = denominator_flux[usable], denominator_error[usable]
    difference = np.log(a[:, 0] / b[:, 0]) - np.log(a[:, 1] / b[:, 1])
    variance = (
        (numerator_scale * ae / a) ** 2
        + (denominator_scale * be / b) ** 2
        + 2.0 * floor**2
    )
    standardized = difference / np.sqrt(variance[:, 0] + variance[:, 1])
    return usable, standardized


def fitted_ratio_numerator_scale(
    numerator_flux: np.ndarray,
    numerator_error: np.ndarray,
    denominator_flux: np.ndarray,
    denominator_error: np.ndarray,
    denominator_scale: float,
    floor: float,
    snr: float,
) -> tuple[int, float | None]:
    def width(scale: float) -> tuple[int, float]:
        usable, standardized = ratio_repeat_values(
            numerator_flux,
            numerator_error,
            denominator_flux,
            denominator_error,
            scale,
            denominator_scale,
            floor,
            snr,
        )
        return int(np.count_nonzero(usable)), normalized_mad(standardized)

    count, low_width = width(0.01)
    _, high_width = width(30.0)
    if count == 0 or low_width <= 1.0 or high_width >= 1.0:
        return count, None
    return count, float(brentq(lambda value: width(value)[1] - 1.0, 0.01, 30.0))


def doublet_summary(
    first_flux: np.ndarray,
    first_error: np.ndarray,
    second_flux: np.ndarray,
    second_error: np.ndarray,
    scale: float,
    snr: float,
    cluster_labels: np.ndarray | None = None,
    bootstrap_resamples: int = 0,
    bootstrap_seed: int = 0,
) -> dict:
    usable = (
        usable_flux_pairs(first_flux, first_error)
        & usable_flux_pairs(second_flux, second_error)
        & (first_flux > 0).all(axis=1)
        & (second_flux > 0).all(axis=1)
        & (first_flux / first_error >= snr).all(axis=1)
        & (second_flux / second_error >= snr).all(axis=1)
    )
    first, first_e = first_flux[usable], first_error[usable]
    second, second_e = second_flux[usable], second_error[usable]
    log_ratio = np.log(first / second)
    ratio_sigma = np.sqrt(
        (scale * first_e / first) ** 2 + (scale * second_e / second) ** 2
    )
    ratio_z = (log_ratio[:, 0] - log_ratio[:, 1]) / np.sqrt(
        ratio_sigma[:, 0] ** 2 + ratio_sigma[:, 1] ** 2
    )
    summed = first + second
    summed_e = np.sqrt((scale * first_e) ** 2 + (scale * second_e) ** 2)
    sum_z = (np.log(summed[:, 0]) - np.log(summed[:, 1])) / np.sqrt(
        (summed_e[:, 0] / summed[:, 0]) ** 2
        + (summed_e[:, 1] / summed[:, 1]) ** 2
    )
    result = {
        "pairs": int(np.count_nonzero(usable)),
        "configured_component_scale": scale,
        "component_ratio_normalized_mad_assuming_independence": normalized_mad(
            ratio_z
        ),
        "summed_flux_normalized_mad_assuming_independence": normalized_mad(sum_z),
        "summed_flux_effective_formal_error_scale": float(
            scale * normalized_mad(sum_z)
        ),
        "component_ratio_fraction_beyond_3sigma": float(
            np.mean(np.abs(ratio_z - np.median(ratio_z)) > 3.0)
        ),
        "summed_flux_fraction_beyond_3sigma": float(
            np.mean(np.abs(sum_z - np.median(sum_z)) > 3.0)
        ),
    }
    if cluster_labels is not None:
        labels = np.asarray(cluster_labels)[usable]
        result["summed_flux_effective_scale_cluster_bootstrap_95pct_interval"] = (
            cluster_bootstrap_interval(
                sum_z,
                labels,
                lambda draw: scale * normalized_mad(draw),
                bootstrap_resamples,
                bootstrap_seed,
            )
        )
    return result


def wavelength_tilt_summary(
    flux: np.ndarray,
    error: np.ndarray,
    wavelengths: np.ndarray,
    scales: np.ndarray,
    cluster_labels: np.ndarray,
    floor: float,
    snr: float,
    minimum_lines: int,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict:
    """Estimate a per-spectrum log-flux tilt from repeat differences.

    Each repeat pair is fitted with a free grey offset and a slope in
    log(lambda/lambda_Hbeta).  The formal slope variance is removed from the
    robust observed pair variance, then the remainder is divided by two to
    obtain the variance of one spectrum.
    """
    x = np.log(np.asarray(wavelengths, float) / 4861.33)
    flux, error, scales = map(np.asarray, (flux, error, scales))
    slopes, formal_variances, labels = [], [], []
    for index in range(len(flux)):
        usable = (
            np.isfinite(flux[index]).all(axis=0)
            & np.isfinite(error[index]).all(axis=0)
            & (error[index] > 0).all(axis=0)
            & (flux[index] > 0).all(axis=0)
            & (flux[index] / error[index] >= snr).all(axis=0)
        )
        if np.count_nonzero(usable) < minimum_lines:
            continue
        chosen_x = x[usable]
        difference = np.log(flux[index, 0, usable]) - np.log(
            flux[index, 1, usable]
        )
        variance = np.sum(
            (
                scales[None, usable]
                * error[index][:, usable]
                / flux[index][:, usable]
            )
            ** 2
            + floor**2,
            axis=0,
        )
        design = np.column_stack((np.ones(len(chosen_x)), chosen_x))
        normal = design.T @ ((1.0 / variance)[:, None] * design)
        try:
            covariance = np.linalg.inv(normal)
        except np.linalg.LinAlgError:
            continue
        coefficients = covariance @ (
            design.T @ ((1.0 / variance) * difference)
        )
        slopes.append(float(coefficients[1]))
        formal_variances.append(float(covariance[1, 1]))
        labels.append(cluster_labels[index])
    slopes = np.asarray(slopes)
    formal_variances = np.asarray(formal_variances)
    labels = np.asarray(labels)

    def intrinsic(draw: np.ndarray) -> float:
        observed_width = normalized_mad(draw[:, 0])
        formal_variance = float(np.median(draw[:, 1]))
        return float(np.sqrt(max(observed_width**2 - formal_variance, 0.0) / 2.0))

    packed = np.column_stack((slopes, formal_variances))
    observed_width = normalized_mad(slopes)
    median_formal_sigma = float(np.sqrt(np.median(formal_variances)))
    return {
        "method": "repeat-pair WLS slope with free grey offset in natural-log flux",
        "raw_snr_threshold_per_line": snr,
        "minimum_lines_per_pair": minimum_lines,
        "usable_repeat_pairs": len(slopes),
        "observed_pair_slope_normalized_mad": observed_width,
        "median_formal_pair_slope_sigma": median_formal_sigma,
        "inferred_per_spectrum_log_wavelength_tilt_sigma": intrinsic(packed),
        "cluster_bootstrap_95pct_interval": cluster_bootstrap_interval(
            packed,
            labels,
            intrinsic,
            bootstrap_resamples,
            bootstrap_seed,
        ),
        "wavelength_coordinate": "natural_log(lambda_A/4861.33_A)",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amendment", default="config/observational_model_v40.yaml")
    args = parser.parse_args()
    amendment_path = Path(args.amendment)
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    config_path = Path(amendment["base_config"])
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    domain_path = Path(amendment["domain_amendment"])
    domain = yaml.safe_load(domain_path.read_text(encoding="utf-8"))

    required_hashes = {
        Path(config["paths"]["raw_line_catalog"]): config["checksums"][
            "raw_line_catalog_sha256"
        ],
        Path(config["paths"]["selected_catalog"]): config["checksums"][
            "selected_catalog_sha256"
        ],
        Path(domain["official_duplicate_index"]["path"]): domain[
            "official_duplicate_index"
        ]["sha256"],
    }
    for path, expected in required_hashes.items():
        if file_sha256(path) != expected:
            raise RuntimeError(f"Frozen input checksum failed: {path}")

    selected = pd.read_csv(
        config["paths"]["selected_catalog"],
        usecols=["source_row", "primary_HII_EW"],
    )
    primary_mask = selected.primary_HII_EW.astype(str).str.lower().isin(
        ("true", "1", "yes")
    )
    primary_rows = selected.loc[primary_mask, "source_row"].to_numpy(np.int64)
    selected_set = set(map(int, primary_rows))
    info_path = Path(config["paths"]["raw_info_catalog"])
    with fits.open(info_path, memmap=True) as handle:
        pairs = duplicate_pairs(
            Path(domain["official_duplicate_index"]["path"]),
            selected_set,
            handle[1].data,
            float(amendment["population"]["maximum_velocity_separation_km_s"]),
        )
    if amendment["population"]["require_both_spectra_in_primary_high_ew_selection"]:
        pairs = pairs[
            np.asarray(
                [
                    int(first) in selected_set and int(second) in selected_set
                    for first, second in pairs
                ],
                dtype=bool,
            )
        ]

    group_by_source, repeat_group_diagnostics = repeat_groups(
        primary_rows,
        Path(domain["official_duplicate_index"]["path"]),
        info_path,
        float(amendment["population"]["maximum_velocity_separation_km_s"]),
    )
    pair_clusters = pair_cluster_labels(pairs, group_by_source)

    floor = float(amendment["calibration"]["fractional_floor"])
    thresholds = list(map(float, amendment["calibration"]["repeat_snr_thresholds"]))
    minimum_pairs = int(amendment["calibration"]["minimum_pairs_per_estimate"])
    bootstrap_resamples = int(
        amendment["calibration"][
            "bootstrap_resamples_for_adopted_v40_quantities"
        ]
    )
    bootstrap_seed = int(amendment["calibration"]["bootstrap_seed"])
    scales = config["inference"]["formal_error_scale_by_line"]
    flux_summaries, ratio_summaries = {}, {}
    ratio_vectors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with fits.open(config["paths"]["raw_line_catalog"], memmap=True) as handle:
        lines = handle[1].data
        hb_flux = np.asarray(lines["H_BETA_FLUX"][pairs], dtype=float)
        hb_error = np.asarray(lines["H_BETA_FLUX_ERR"][pairs], dtype=float)
        tilt_fluxes = [hb_flux]
        tilt_errors = [hb_error]
        tilt_wavelengths = [4861.33]
        tilt_scales = [float(scales["Hb"])]
        for target, raw_name in RAW_NAMES.items():
            flux = np.asarray(lines[f"{raw_name}_FLUX"][pairs], dtype=float)
            error = np.asarray(lines[f"{raw_name}_FLUX_ERR"][pairs], dtype=float)
            tilt_fluxes.append(flux)
            tilt_errors.append(error)
            tilt_wavelengths.append(float(TARGET_OBSERVATIONS[target][2]))
            tilt_scales.append(float(scales[target]))
            flux_summaries[target] = flux_repeat_summary(
                flux,
                error,
                floor,
                thresholds,
                minimum_pairs,
            )
            count, fitted = fitted_ratio_numerator_scale(
                flux,
                error,
                hb_flux,
                hb_error,
                float(scales["Hb"]),
                floor,
                10.0,
            )
            usable, standardized = ratio_repeat_values(
                flux,
                error,
                hb_flux,
                hb_error,
                float(scales[target]),
                float(scales["Hb"]),
                floor,
                10.0,
            )
            center = float(np.median(standardized)) if len(standardized) else None
            ratio_summaries[target] = {
                "pairs_at_raw_snr10": count,
                "configured_numerator_scale": float(scales[target]),
                "normalized_mad_with_configured_scales": normalized_mad(standardized),
                "fitted_numerator_scale_with_Hbeta_fixed": fitted,
                "fraction_beyond_3_core_sigma": (
                    float(np.mean(np.abs(standardized - center) > 3.0))
                    if len(standardized)
                    else None
                ),
            }
            if target == "ArIII7135_Hb":
                packed = np.stack((flux, error, hb_flux, hb_error), axis=1)
                ratio_summaries[target][
                    "fitted_scale_cluster_bootstrap_95pct_interval"
                ] = cluster_bootstrap_interval(
                    packed,
                    pair_clusters,
                    lambda draw: fitted_ratio_numerator_scale(
                        draw[:, 0],
                        draw[:, 1],
                        draw[:, 2],
                        draw[:, 3],
                        float(scales["Hb"]),
                        floor,
                        10.0,
                    )[1],
                    bootstrap_resamples,
                    bootstrap_seed + 100,
                )
            full = np.full(len(pairs), np.nan)
            full[np.flatnonzero(usable)] = standardized
            ratio_vectors[target] = usable, full

        oii = doublet_summary(
            np.asarray(lines["OII_3726_FLUX"][pairs], float),
            np.asarray(lines["OII_3726_FLUX_ERR"][pairs], float),
            np.asarray(lines["OII_3729_FLUX"][pairs], float),
            np.asarray(lines["OII_3729_FLUX_ERR"][pairs], float),
            float(scales["OII3726_Hb"]),
            10.0,
            pair_clusters,
            bootstrap_resamples,
            bootstrap_seed + 200,
        )
        sii = doublet_summary(
            np.asarray(lines["SII_6717_FLUX"][pairs], float),
            np.asarray(lines["SII_6717_FLUX_ERR"][pairs], float),
            np.asarray(lines["SII_6731_FLUX"][pairs], float),
            np.asarray(lines["SII_6731_FLUX_ERR"][pairs], float),
            float(scales["SII6717_Hb"]),
            10.0,
            pair_clusters,
            bootstrap_resamples,
            bootstrap_seed + 201,
        )
        correction = float(
            amendment["hbeta_systematic"][
                "published_equivalent_width_correction_angstrom"
            ]
        )
        hb_continuum = np.asarray(lines["H_BETA_CONT"][pairs], dtype=float)
        corrected_hb = hb_flux + correction * hb_continuum
        positive_hbeta = hb_flux > 0
        fractional_hbeta_change = (
            corrected_hb[positive_hbeta] - hb_flux[positive_hbeta]
        ) / hb_flux[positive_hbeta]
        hbeta_correction = {
            "coefficient_angstrom": correction,
            "finite_fraction": float(np.mean(np.isfinite(corrected_hb))),
            "positive_fraction_before": float(np.mean(hb_flux > 0)),
            "positive_fraction_after": float(np.mean(corrected_hb > 0)),
            "median_fractional_flux_change_where_positive": float(
                np.median(fractional_hbeta_change)
            ),
            "median_fractional_change_cluster_bootstrap_95pct_interval": (
                cluster_bootstrap_interval(
                    fractional_hbeta_change,
                    np.repeat(pair_clusters, 2)[positive_hbeta.ravel()],
                    np.median,
                    bootstrap_resamples,
                    bootstrap_seed + 300,
                )
            ),
        }
        wavelength_tilt = wavelength_tilt_summary(
            np.stack(tilt_fluxes, axis=2),
            np.stack(tilt_errors, axis=2),
            np.asarray(tilt_wavelengths),
            np.asarray(tilt_scales),
            pair_clusters,
            floor,
            float(amendment["calibration"]["wavelength_tilt_raw_snr"]),
            int(
                amendment["calibration"][
                    "wavelength_tilt_minimum_lines_per_pair"
                ]
            ),
            bootstrap_resamples,
            bootstrap_seed + 400,
        )

    correlation_targets = list(RAW_NAMES)
    matrix = np.full((len(correlation_targets), len(correlation_targets)), np.nan)
    for i, first in enumerate(correlation_targets):
        for j, second in enumerate(correlation_targets):
            both = np.isfinite(ratio_vectors[first][1]) & np.isfinite(
                ratio_vectors[second][1]
            )
            if np.count_nonzero(both) >= minimum_pairs:
                matrix[i, j] = float(
                    np.corrcoef(
                        ratio_vectors[first][1][both],
                        ratio_vectors[second][1][both],
                    )[0, 1]
                )

    stage_report_path = Path(amendment["stage_100_validation"])
    stage_report = json.loads(stage_report_path.read_text(encoding="utf-8"))
    output = {
        "schema_version": 1,
        "diagnostic_only_no_likelihood_change": True,
        "primary_repeat_pairs_below_velocity_cut": len(pairs),
        "flux_repeat_error_scales": flux_summaries,
        "line_over_Hbeta_repeat_diagnostics": ratio_summaries,
        "ratio_repeat_residual_correlation": {
            "targets": correlation_targets,
            "pearson_matrix": matrix.tolist(),
            "interpretation": "Correlations include shared Hbeta and must not be inserted directly as a flux-space covariance.",
        },
        "doublets": {"OII": oii, "SII": sii},
        "published_Hbeta_correction_on_repeat_pairs": hbeta_correction,
        "wavelength_correlated_calibration_tilt": wavelength_tilt,
        "repeat_group_diagnostics": repeat_group_diagnostics,
        "bootstrap": {
            "resamples": bootstrap_resamples,
            "seed": bootstrap_seed,
            "unit": "connected repeat-observation system",
            "interval": "percentile 95 percent",
            "scope": amendment["calibration"]["bootstrap_scope"],
        },
        "stage_100_failure_snapshot": {
            "valid_fraction": stage_report["metrics"]["valid_fraction"],
            "extreme_ppc_fraction": stage_report["metrics"][
                "extreme_posterior_predictive_p_value_fraction"
            ],
            "line_failure_fraction": stage_report["line_residual_diagnostics"][
                "failure_fraction"
            ],
            "failed_lines": stage_report["line_residual_diagnostics"][
                "failed_lines"
            ],
        },
        "provenance": {
            "amendment": str(amendment_path),
            "amendment_sha256": file_sha256(amendment_path),
            "base_config_sha256": file_sha256(config_path),
            "domain_amendment_sha256": file_sha256(domain_path),
            "raw_line_catalog_sha256": file_sha256(
                Path(config["paths"]["raw_line_catalog"])
            ),
            "raw_info_catalog_sha256": file_sha256(info_path),
            "selected_catalog_sha256": file_sha256(
                Path(config["paths"]["selected_catalog"])
            ),
            "official_duplicate_index_sha256": file_sha256(
                Path(domain["official_duplicate_index"]["path"])
            ),
            "stage_100_validation_sha256": file_sha256(stage_report_path),
        },
    }
    output_path = Path(amendment["output"])
    atomic_json(output, output_path)
    print(output_path)
    print(json.dumps({
        "repeat_pairs": len(pairs),
        "Hgamma_flux_scale": flux_summaries["Hg_Hb"]["fitted_formal_error_scale_with_fractional_floor"],
        "Hdelta_flux_scale": flux_summaries["Hd_Hb"]["fitted_formal_error_scale_with_fractional_floor"],
        "ArIII_ratio_scale": ratio_summaries["ArIII7135_Hb"]["fitted_numerator_scale_with_Hbeta_fixed"],
        "OII_doublet": oii,
        "Hbeta_median_fractional_correction": hbeta_correction["median_fractional_flux_change_where_positive"],
        "wavelength_tilt": wavelength_tilt,
    }, indent=2))


if __name__ == "__main__":
    main()
