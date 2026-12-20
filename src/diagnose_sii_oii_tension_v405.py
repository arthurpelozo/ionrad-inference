"""Quantify the [S II]--[O II] tension exposed by the v4.0.5 ablation screen."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import yaml

from inference_v3 import load_artifacts
from inference_v40 import FluxPosteriorV40, build_flux_observation_v40, load_v40_amendment
from inference_v405 import candidate_config_v405
from provenance_v3 import atomic_replace, file_sha256
from screen_observation_model_v40 import required_columns


ROOT = Path("runs/ionrad_v3_20260910/observation_model_v405")
SCREEN = ROOT / "map_screen/map_screen_v405.json"
OUTPUT_JSON = ROOT / "sii_oii_tension_diagnosis_v405.json"
OUTPUT_CSV = ROOT / "sii_oii_tension_cases_v405.csv"


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def q(values, probabilities=(0.1, 0.5, 0.9)) -> dict:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"n": 0, **{f"q{int(p * 100):02d}": None for p in probabilities}}
    return {
        "n": int(len(array)),
        **{
            f"q{int(probability * 100):02d}": float(np.quantile(array, probability))
            for probability in probabilities
        },
    }


def safe_log_excess(observed: float, predicted: float) -> float:
    if observed <= 0 or predicted <= 0:
        return np.nan
    return float(np.log10(observed / predicted))


def main() -> None:
    screen = json.loads(SCREEN.read_text(encoding="utf-8"))
    amendment_path = Path("config/likelihood_v405.yaml")
    amendment = load_v40_amendment(amendment_path)
    base_path = Path(amendment["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    artifacts = load_artifacts(base, base_path)
    selected_records = [
        record
        for record in screen["records"]
        if record.get("status") == "success"
        and record["candidate"] in {"baseline_all_fitted", "sii_diagnostic"}
    ]
    row_indices = sorted({int(record["row_index"]) for record in selected_records})
    columns = sorted(
        set(
            required_columns(list(base["emulator"]["targets"]))
            + [
                "Ha_emission_EW_A",
                "primary_HII_EW",
                "log_NII_Ha",
                "log_OIII_Hb",
            ]
        )
    )
    frame = pd.read_csv(Path(amendment["observation_table"]["output"]), usecols=columns)
    line_names = [
        "OII3726_Hb",
        "OII3729_Hb",
        "SII6717_Hb",
        "SII6731_Hb",
    ]
    line_columns = {
        "OII3726_Hb": "OII3726_flux",
        "OII3729_Hb": "OII3729_flux",
        "SII6717_Hb": "SII6717_flux",
        "SII6731_Hb": "SII6731_flux",
    }
    line_indices = np.asarray([artifacts.targets.index(name) for name in line_names])
    case_rows = []
    predictor = None
    for record in selected_records:
        row_index = int(record["row_index"])
        source = frame.iloc[row_index]
        candidate = record["candidate"]
        config = candidate_config_v405(base, amendment, candidate)
        observation = build_flux_observation_v40(
            source,
            artifacts,
            int(config["inference"]["minimum_usable_lines"]),
            config,
        )
        posterior = FluxPosteriorV40(observation, artifacts, config)
        if predictor is None:
            predictor = posterior
        theta = np.asarray(record["map"], dtype=float)
        predictions = posterior._individual_model_fluxes(theta, line_indices)
        observed = np.asarray([float(source[line_columns[name]]) for name in line_names])
        item = {
            "candidate": candidate,
            "panel": record["panel"],
            "stress_reason": record["stress_reason"],
            "row_index": row_index,
            "source_row": int(source["source_row"]),
            "Ha_emission_EW_A": float(source["Ha_emission_EW_A"]),
            "log_NII_Ha": float(source["log_NII_Ha"]),
            "log_OIII_Hb": float(source["log_OIII_Hb"]),
        }
        item.update(dict(zip(record["parameter_names"], map(float, record["map"]))))
        for index, name in enumerate(line_names):
            item[f"observed_{name}"] = observed[index]
            item[f"predicted_{name}"] = float(predictions[index])
            item[f"log10_observed_over_predicted_{name}"] = safe_log_excess(
                observed[index], predictions[index]
            )
        observed_sii = float(observed[2] + observed[3])
        predicted_sii = float(predictions[2] + predictions[3])
        observed_oii = float(observed[0] + observed[1])
        predicted_oii = float(predictions[0] + predictions[1])
        item["log10_observed_over_predicted_SII_sum"] = safe_log_excess(
            observed_sii, predicted_sii
        )
        item["log10_observed_over_predicted_OII_sum"] = safe_log_excess(
            observed_oii, predicted_oii
        )
        item["observed_SII6717_over_6731"] = (
            float(observed[2] / observed[3]) if observed[2] > 0 and observed[3] > 0 else np.nan
        )
        item["predicted_SII6717_over_6731"] = float(predictions[2] / predictions[3])
        case_rows.append(item)
    cases = pd.DataFrame(case_rows)
    cases.to_csv(OUTPUT_CSV, index=False)

    grid_path = Path("runs/ionrad_v3_20260910/gate_b/production_grid/production_grid.csv.gz")
    grid = pd.read_csv(
        grid_path,
        usecols=["status", "role", "lognH", "SII6717_Hb", "SII6731_Hb"],
    )
    grid = grid[
        (grid.status == "success")
        & np.isfinite(grid.SII6717_Hb)
        & np.isfinite(grid.SII6731_Hb)
    ].copy()
    grid["SII_ratio"] = 10.0 ** (grid.SII6717_Hb - grid.SII6731_Hb)

    positive = (
        (frame.SII6717_flux > 0)
        & (frame.SII6731_flux > 0)
        & (frame.SII6717_err > 0)
        & (frame.SII6731_err > 0)
    )
    high_sn = positive & (frame.SII6717_flux / frame.SII6717_err > 5) & (
        frame.SII6731_flux / frame.SII6731_err > 5
    )
    primary = frame.primary_HII_EW.astype(bool)
    catalog_ratio = (
        frame.loc[primary & high_sn, "SII6717_flux"]
        / frame.loc[primary & high_sn, "SII6731_flux"]
    )
    grid_min, grid_max = float(grid.SII_ratio.min()), float(grid.SII_ratio.max())
    sii_scale = float(base["inference"]["formal_error_scale_by_line"]["SII6717_Hb"])
    calibration_floor = float(base["inference"]["calibration_fractional_floor"])
    ratio_frame = frame.loc[primary & high_sn].copy()
    numerator_variance = (sii_scale * ratio_frame.SII6717_err) ** 2 + (
        calibration_floor * ratio_frame.SII6717_flux.abs()
    ) ** 2
    denominator_variance = (sii_scale * ratio_frame.SII6731_err) ** 2 + (
        calibration_floor * ratio_frame.SII6731_flux.abs()
    ) ** 2
    ratio_frame["z_above_grid_max"] = (
        ratio_frame.SII6717_flux - grid_max * ratio_frame.SII6731_flux
    ) / np.sqrt(numerator_variance + grid_max**2 * denominator_variance)

    probability = cases[cases.panel == "probability"].copy()
    correlations = {}
    diagnostic_probability = probability[probability.candidate == "sii_diagnostic"]
    for context in ["Ha_emission_EW_A", "log_NII_Ha", "log_OIII_Hb"]:
        x = diagnostic_probability[context].to_numpy(float)
        y = diagnostic_probability["log10_observed_over_predicted_SII_sum"].to_numpy(float)
        valid = np.isfinite(x) & np.isfinite(y)
        statistic, pvalue = spearmanr(x[valid], y[valid]) if valid.sum() >= 3 else (np.nan, np.nan)
        correlations[context] = {
            "n": int(valid.sum()),
            "spearman_rho": float(statistic),
            "two_sided_pvalue_exploratory": float(pvalue),
        }

    matched_path = Path(
        "runs/ionrad_v3_20260910/validation/cloudy_pilots/matched/matched_line_shifts.csv"
    )
    matched = pd.read_csv(matched_path)
    physical_sii_directions = {}
    for variant in [
        "S_over_O_minus0p15",
        "S_over_O_plus0p15",
        "constant_gas_pressure",
        "constant_total_pressure",
        "closed_sphere",
    ]:
        subset = matched[matched.variant_id == variant]
        physical_sii_directions[variant] = {
            "anchors": int(len(subset)),
            "median_delta_SII6717_dex": float(subset.delta_SII6717_Hb_dex.median()),
            "median_delta_SII6731_dex": float(subset.delta_SII6731_Hb_dex.median()),
            "median_delta_OII3726_dex": float(subset.delta_OII3726_Hb_dex.median()),
            "median_delta_OII3729_dex": float(subset.delta_OII3729_Hb_dex.median()),
        }

    mixture_path = Path(
        "runs/ionrad_v3_20260910/validation/v31/supplemental_pilots/mixture_cases.csv"
    )
    mixtures = pd.read_csv(mixture_path)
    mixture_rows = []
    if predictor is None:
        raise RuntimeError("No successful screen record was available for prediction.")
    for _, row in mixtures.iterrows():
        physical = np.asarray(
            [float(row[f"truth_{name}"]) for name in artifacts.features], dtype=float
        )
        baseline_log = predictor.predict_log_ratios(physical)
        index = {name: artifacts.targets.index(name) for name in line_names}
        observed_sii_logsum = float(
            np.log10(10.0 ** row.SII6717_Hb + 10.0 ** row.SII6731_Hb)
        )
        baseline_sii_logsum = float(
            np.log10(
                10.0 ** baseline_log[index["SII6717_Hb"]]
                + 10.0 ** baseline_log[index["SII6731_Hb"]]
            )
        )
        observed_oii_logsum = float(
            np.log10(10.0 ** row.OII3726_Hb + 10.0 ** row.OII3729_Hb)
        )
        baseline_oii_logsum = float(
            np.log10(
                10.0 ** baseline_log[index["OII3726_Hb"]]
                + 10.0 ** baseline_log[index["OII3729_Hb"]]
            )
        )
        mixture_rows.append(
            {
                "family": row.family,
                "fraction": float(row.secondary_hbeta_fraction),
                "delta_SII_sum_dex": observed_sii_logsum - baseline_sii_logsum,
                "delta_OII_sum_dex": observed_oii_logsum - baseline_oii_logsum,
            }
        )
    mixture_deltas = pd.DataFrame(mixture_rows)
    physical_mixture_directions = {}
    for (family, fraction), subset in mixture_deltas.groupby(["family", "fraction"]):
        physical_mixture_directions[f"{family}_f{fraction:.2f}"] = {
            "anchors": int(len(subset)),
            "delta_SII_sum_dex": q(subset.delta_SII_sum_dex),
            "delta_OII_sum_dex": q(subset.delta_OII_sum_dex),
        }

    by_candidate_panel = {}
    for (candidate, panel), subset in cases.groupby(["candidate", "panel"]):
        by_candidate_panel[f"{candidate}:{panel}"] = {
            "cases": int(len(subset)),
            "SII_sum_log10_observed_over_predicted": q(
                subset.log10_observed_over_predicted_SII_sum
            ),
            "OII_sum_log10_observed_over_predicted": q(
                subset.log10_observed_over_predicted_OII_sum
            ),
            "observed_SII6717_over_6731": q(subset.observed_SII6717_over_6731),
            "predicted_SII6717_over_6731": q(subset.predicted_SII6717_over_6731),
            "lognH_map": q(subset.lognH),
        }

    output = {
        "schema_version": 1,
        "scientific_role": "diagnosis, not a validation gate",
        "screen_result": {
            "records": int(screen["candidate_case_records"]),
            "failed": int(sum(r.get("status") != "success" for r in screen["records"])),
            "ablation_conclusion": (
                "Removing SII or OII is not supported: each omitted family becomes poorly "
                "predicted and primary MAP estimates shift materially."
            ),
        },
        "by_candidate_panel": by_candidate_panel,
        "sii_ratio_support": {
            "cloudy_grid": {
                "range": [grid_min, grid_max],
                "quantiles": q(grid.SII_ratio, (0.01, 0.1, 0.5, 0.9, 0.99)),
                "low_density_lognH_below_1p25": q(
                    grid.loc[grid.lognH < 1.25, "SII_ratio"],
                    (0.01, 0.1, 0.5, 0.9, 0.99),
                ),
            },
            "primary_catalog_both_components_SN_above_5": {
                "quantiles": q(catalog_ratio, (0.01, 0.1, 0.5, 0.9, 0.99)),
                "fraction_above_cloudy_grid_maximum": float(np.mean(catalog_ratio > grid_max)),
                "fraction_below_cloudy_grid_minimum": float(np.mean(catalog_ratio < grid_min)),
                "z_above_grid_maximum_with_calibrated_component_errors": {
                    "quantiles": q(
                        ratio_frame.z_above_grid_max, (0.01, 0.1, 0.5, 0.9, 0.99)
                    ),
                    "fraction_above_1sigma": float(
                        np.mean(ratio_frame.z_above_grid_max > 1.0)
                    ),
                    "fraction_above_2sigma": float(
                        np.mean(ratio_frame.z_above_grid_max > 2.0)
                    ),
                    "fraction_above_3sigma": float(
                        np.mean(ratio_frame.z_above_grid_max > 3.0)
                    ),
                },
            },
        },
        "probability_panel_SII_excess_context_correlations_exploratory": correlations,
        "matched_cloudy_physical_directions": physical_sii_directions,
        "cloudy_mixture_directions_relative_to_emulator_baseline": physical_mixture_directions,
        "interpretation": {
            "low_density_bound_relevant": bool(
                probability[
                    probability.candidate == "baseline_all_fitted"
                ].lognH.lt(1.02).mean()
                > 0.2
            ),
            "SII_common_amplitude_needed_before_line_deletion": True,
            "candidate_mechanisms": [
                "S/O dispersion or population mean offset",
                "DIG or multi-zone low-ionization emission",
                "density/pressure structure beyond a one-zone constant-density model",
            ],
            "next_test": (
                "Fit a physically anchored common SII-amplitude nuisance while preserving "
                "the 6717/6731 ratio; evaluate on held-out probability cases and exact posteriors."
            ),
        },
        "provenance": {
            "screen_sha256": file_sha256(SCREEN),
            "amendment_sha256": file_sha256(amendment_path),
            "grid_sha256": file_sha256(grid_path),
            "matched_line_shifts_sha256": file_sha256(matched_path),
            "mixture_cases_sha256": file_sha256(mixture_path),
            "case_table": str(OUTPUT_CSV),
            "case_table_sha256": file_sha256(OUTPUT_CSV),
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(output, OUTPUT_JSON)
    print(OUTPUT_JSON)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
