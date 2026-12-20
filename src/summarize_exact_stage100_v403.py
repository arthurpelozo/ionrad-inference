"""Summarize the frozen v4.0.3 exact stage-100 run without rescuing its gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import yaml

from provenance_v3 import atomic_replace, file_sha256


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def load_records(root: Path, fingerprint: str) -> list[dict]:
    records = []
    for path in sorted((root / "cases").glob("case_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("run_fingerprint") == fingerprint:
            records.append(record)
    return records


def parameter_dictionary(result: dict, field: str) -> dict[str, float]:
    return dict(zip(result["parameter_names"], map(float, result[field])))


def line_residual_checks(
    records: list[dict], observation_table: Path, thresholds: dict
) -> dict:
    """Apply the preregistered fitted-line residual gate to sampler-valid cases.

    Hdelta and [O I] are retained as posterior-predictive diagnostics in v4.0.3,
    but they are deliberately excluded from this fitted-line gate because they do
    not enter the likelihood.
    """

    columns = [
        "log_NII_Ha",
        "log_OIII_Hb",
        "Ha_emission_EW_A",
        "Ha_flux",
        "Ha_err",
        "Hb_flux",
        "Hb_err",
        "OIII5007_flux",
        "OIII5007_err",
        "NII6584_flux",
        "NII6584_err",
    ]
    context_frame = pd.read_csv(observation_table, usecols=columns)
    values_by_line: dict[str, dict[str, list[float]]] = {}
    expected_lines: set[str] = set()
    parse_errors = 0
    for record in records:
        try:
            result = record["result"]
            predictive = result["posterior_predictive"]
            names = list(predictive["residual_names"])
            residuals = np.asarray(
                predictive["median_standardized_residuals"], dtype=float
            )
            if len(names) != len(residuals) or not np.isfinite(residuals).all():
                raise ValueError("invalid residual vector")
            fitted = set(result["targets_used"])
            expected_lines.update(fitted)
            context = context_frame.iloc[int(record["row_index"])]
            primary_sn = min(
                float(context[f"{name}_flux"]) / float(context[f"{name}_err"])
                for name in ("Ha", "Hb", "OIII5007", "NII6584")
            )
            context_values = {
                "log_NII_Ha": float(context.log_NII_Ha),
                "log_OIII_Hb": float(context.log_OIII_Hb),
                "log_Ha_EW": float(
                    np.log10(max(float(context.Ha_emission_EW_A), 1e-6))
                ),
                "log_min_primary_SN": float(np.log10(max(primary_sn, 1e-6))),
            }
            for name, residual in zip(names, residuals):
                if name not in fitted:
                    continue
                line = values_by_line.setdefault(
                    name,
                    {"residual": [], **{key: [] for key in context_values}},
                )
                line["residual"].append(float(residual))
                for key, value in context_values.items():
                    line[key].append(value)
        except (ValueError, TypeError, KeyError, IndexError):
            parse_errors += 1

    minimum = int(thresholds["minimum_line_residual_pairs"])
    maximum_median = float(
        thresholds["maximum_absolute_median_standardized_line_residual"]
    )
    maximum_correlation = float(
        thresholds["maximum_absolute_spearman_line_residual_context"]
    )
    detail = {}
    for name, line_values in sorted(values_by_line.items()):
        residual = np.asarray(line_values["residual"], dtype=float)
        correlations = {}
        for context_name, context_values in line_values.items():
            if context_name == "residual":
                continue
            context_array = np.asarray(context_values, dtype=float)
            finite = np.isfinite(residual) & np.isfinite(context_array)
            correlation = (
                float(spearmanr(residual[finite], context_array[finite]).statistic)
                if finite.sum() >= minimum
                else np.nan
            )
            correlations[context_name] = (
                correlation if np.isfinite(correlation) else None
            )
        median = float(np.median(residual)) if len(residual) else np.nan
        correlation_passed = all(
            value is not None and abs(value) <= maximum_correlation
            for value in correlations.values()
        )
        passed = bool(
            len(residual) >= minimum
            and abs(median) <= maximum_median
            and correlation_passed
        )
        detail[name] = {
            "pairs": len(residual),
            "median_standardized_residual": median,
            "absolute_standardized_residual_q95": float(
                np.quantile(np.abs(residual), 0.95)
            ),
            "spearman_by_context": correlations,
            "passed": passed,
        }
    failed_lines = sorted(
        name for name in expected_lines if not detail.get(name, {}).get("passed", False)
    )
    failure_fraction = len(failed_lines) / len(expected_lines)
    passed = bool(
        parse_errors == 0
        and failure_fraction
        <= float(thresholds["maximum_line_residual_failure_fraction"])
    )
    return {
        "passed": passed,
        "diagnostic_only_lines_excluded": ["Hd_Hb", "OI6300_Hb"],
        "parse_errors": parse_errors,
        "expected_fitted_lines": sorted(expected_lines),
        "failed_lines": failed_lines,
        "failure_fraction": failure_fraction,
        "thresholds": {
            "minimum_pairs": minimum,
            "maximum_absolute_median_standardized_residual": maximum_median,
            "maximum_absolute_spearman_with_context": maximum_correlation,
            "maximum_line_failure_fraction": float(
                thresholds["maximum_line_residual_failure_fraction"]
            ),
        },
        "by_line": detail,
    }


def make_figure(frame: pd.DataFrame, category: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)
    parameters = [
        ("oh12", r"$12+\log(\mathrm{O/H})$"),
        ("logU", r"$\log U$"),
        ("logNO", r"$\log(\mathrm{N/O})$"),
        ("ebv", r"$E(B-V)$"),
    ]
    for axis, (name, label) in zip(axes.flat, parameters):
        chosen = frame[frame.valid]
        axis.scatter(
            chosen[f"map_{name}"], chosen[f"median_{name}"], s=20, alpha=0.65
        )
        low = float(
            min(chosen[f"map_{name}"].min(), chosen[f"median_{name}"].min())
        )
        high = float(
            max(chosen[f"map_{name}"].max(), chosen[f"median_{name}"].max())
        )
        axis.plot([low, high], [low, high], "k--", linewidth=1)
        axis.set_xlabel(f"MAP {label}")
        axis.set_ylabel(f"posterior median {label}")
    fig.suptitle(
        "IonRad v4.0.3 exact stage-100: MAP versus posterior median\n"
        "Only sampler-valid stress cases are shown",
        fontsize=13,
    )
    fig.savefig(output, dpi=220)
    plt.close(fig)

    category = category.sort_values("valid_fraction")
    fig, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    colors = np.where(category.valid_fraction >= 0.9, "#4C78A8", "#E45756")
    axis.barh(category.stress_reason, category.valid_fraction, color=colors)
    axis.axvline(0.9, color="black", linestyle="--", linewidth=1, label="stage gate")
    axis.set_xlim(0, 1.02)
    axis.set_xlabel("sampler-valid fraction")
    axis.set_title("Validity by deliberately stressed observable regime")
    axis.legend()
    fig.savefig(output.with_name("exact_stage100_validity_by_stratum_v403.png"), dpi=220)
    plt.close(fig)


def run(config_path: Path) -> dict:
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_settings = yaml.safe_load(
        Path(settings["base_config"]).read_text(encoding="utf-8")
    )
    root = Path(settings["output_root"])
    manifest_path = root / "run_manifest_v403.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fingerprint = manifest["provenance"]["run_fingerprint"]
    records = load_records(root, fingerprint)
    expected = int(settings["expected_cases"])
    successful = [record for record in records if record.get("status") == "success"]
    valid = [record for record in successful if record.get("valid") is True]
    invalid = [record for record in successful if record.get("valid") is not True]
    valid_fraction = len(valid) / expected
    gate_passed = bool(
        len(records) == expected
        and len(successful) == expected
        and valid_fraction >= float(settings["validity"]["minimum_stage_valid_fraction"])
    )

    map_root = Path(
        "runs/ionrad_v3_20260910/gate_f/exploratory_map_v403/cases"
    )
    exploratory_by_row = {}
    for path in map_root.glob("case_*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("status") == "success":
            exploratory_by_row[int(value["row_index"])] = value

    rows = []
    line_residuals: dict[str, list[float]] = {}
    hardness_counts = {name: 0 for name in ("h_He", "h_Oplus", "h_Neplus", "h_Heplus")}
    for record in successful:
        result = record["result"]
        medians = parameter_dictionary(result, "q50")
        exploratory = exploratory_by_row[int(record["row_index"])]
        maps = dict(zip(exploratory["parameter_names"], map(float, exploratory["map"])))
        calibrated = record["calibrated_reported_intervals"]["outputs"]
        predictive = result["posterior_predictive"]
        for name, residual in zip(
            predictive["residual_names"], predictive["median_standardized_residuals"]
        ):
            line_residuals.setdefault(name, []).append(float(residual))
        if record["valid"]:
            for name, reportable in record["hardness_reportability"].items():
                hardness_counts[name] += int(bool(reportable))
        invalid_core = not all(result["ensemble_core_valid"])
        rows.append(
            {
                "analysis_order": record["analysis_order"],
                "row_index": record["row_index"],
                "stress_reason": record["stress_reason"],
                "valid": bool(record["valid"]),
                "core_failure": invalid_core,
                "restart_failure": not result["restart_consistency_passed"],
                "restart_sigma": result["restart_max_median_difference_sigma"],
                "ppc_p": predictive["bayesian_p_value"],
                "ppc_reduced_quadratic": predictive["median_quadratic"]
                / predictive["dof"],
                "ppc_draws": predictive["draws"],
                "maximum_boundary_fraction": float(
                    np.max(result["boundary_fraction"])
                ),
                "elapsed_seconds": record["elapsed_seconds"],
                **{f"map_{name}": maps[name] for name in ("oh12", "logU", "logNO", "lognH", "ebv")},
                **{f"median_{name}": medians[name] for name in ("oh12", "logU", "logNO", "lognH", "ebv")},
                **{
                    f"width68_{name}": float(
                        calibrated[name][
                            "cross_validated_conformal_marginal_coverage_interval"
                        ]["coverage68"][1]
                        - calibrated[name][
                            "cross_validated_conformal_marginal_coverage_interval"
                        ]["coverage68"][0]
                    )
                    for name in ("oh12", "logU", "logNO", "lognH", "ebv")
                },
            }
        )
    frame = pd.DataFrame(rows).sort_values("analysis_order")
    frame.to_csv(root / "exact_stage100_summary_rows_v403.csv", index=False)
    category = (
        frame.groupby("stress_reason", sort=False)
        .agg(cases=("valid", "size"), valid=("valid", "sum"))
        .reset_index()
    )
    category["invalid"] = category.cases - category.valid
    category["valid_fraction"] = category.valid / category.cases
    category.to_csv(root / "exact_stage100_validity_by_stratum_v403.csv", index=False)

    primary = ["oh12", "logU", "logNO", "ebv"]
    valid_frame = frame[frame.valid]
    stage_thresholds = base_settings["stage_gate"]
    ppc_low, ppc_high = map(
        float, stage_thresholds["posterior_predictive_p_value_bounds"]
    )
    extreme_ppc_fraction = float(
        np.mean((valid_frame.ppc_p < ppc_low) | (valid_frame.ppc_p > ppc_high))
    )
    high_boundary_fraction = float(
        np.mean(valid_frame.maximum_boundary_fraction > 0.5)
    )
    median_reduced_ppc = float(np.median(valid_frame.ppc_reduced_quadratic))
    predictive_complete = bool(
        len(valid_frame) == len(valid)
        and np.isfinite(valid_frame.ppc_p).all()
        and valid_frame.ppc_p.between(0.0, 1.0).all()
        and (
            valid_frame.ppc_draws
            == int(base_settings["inference"]["posterior_predictive_draws"])
        ).all()
    )
    residual_gate = line_residual_checks(
        valid,
        Path("data/processed/galaxies_selected_observation_v40.csv.gz"),
        stage_thresholds,
    )
    stability = {
        name: {
            "median_posterior_minus_MAP": float(
                np.median(valid_frame[f"median_{name}"] - valid_frame[f"map_{name}"])
            ),
            "median_absolute_posterior_minus_MAP": float(
                np.median(
                    np.abs(valid_frame[f"median_{name}"] - valid_frame[f"map_{name}"])
                )
            ),
            "maximum_absolute_posterior_minus_MAP": float(
                np.max(
                    np.abs(valid_frame[f"median_{name}"] - valid_frame[f"map_{name}"])
                )
            ),
            "median_calibrated_68_width": float(
                np.median(valid_frame[f"width68_{name}"])
            ),
        }
        for name in primary
    }
    line_summary = {
        name: {
            "median_standardized_residual": float(np.median(values)),
            "fraction_absolute_residual_above_3": float(
                np.mean(np.abs(values) > 3.0)
            ),
        }
        for name, values in line_residuals.items()
    }
    invalid_details = []
    for record in invalid:
        result = record["result"]
        invalid_details.append(
            {
                "analysis_order": record["analysis_order"],
                "row_index": record["row_index"],
                "stress_reason": record["stress_reason"],
                "ensemble_core_valid": result["ensemble_core_valid"],
                "restart_consistency_passed": result["restart_consistency_passed"],
                "restart_max_median_difference_sigma": result[
                    "restart_max_median_difference_sigma"
                ],
                "steps": [item["steps"] for item in result["diagnostics"]],
                "maximum_tau": [
                    float(np.max(item["tau"])) for item in result["diagnostics"]
                ],
                "minimum_ess": [
                    float(np.min(item["ess"])) for item in result["diagnostics"]
                ],
                "elapsed_seconds": record["elapsed_seconds"],
            }
        )

    figure_path = root / "exact_stage100_MAP_vs_posterior_v403.png"
    make_figure(frame, category, figure_path)
    result = {
        "schema_version": 1,
        "exact_stage100_gate_passed": gate_passed,
        "cases_expected": expected,
        "cases_completed": len(records),
        "cases_successful": len(successful),
        "cases_sampler_valid": len(valid),
        "sampler_valid_fraction": valid_fraction,
        "minimum_required_valid_fraction": float(
            settings["validity"]["minimum_stage_valid_fraction"]
        ),
        "gate_margin_cases": len(valid)
        - int(np.ceil(float(settings["validity"]["minimum_stage_valid_fraction"]) * expected)),
        "invalid_mechanisms": {
            "any_core_failure": int(frame.core_failure.sum()),
            "restart_failure": int(frame.restart_failure.sum()),
            "restart_only": int((~frame.core_failure & frame.restart_failure).sum()),
            "both": int((frame.core_failure & frame.restart_failure).sum()),
        },
        "validity_by_stress_reason": category.to_dict(orient="records"),
        "primary_MAP_to_posterior_stability_on_valid_cases": stability,
        "stress_panel_posterior_median_association_not_population_representative": {
            "oh12_logU_spearman": float(
                spearmanr(valid_frame.median_oh12, valid_frame.median_logU).statistic
            )
        },
        "hardness_reportability_on_sampler_valid_cases": {
            name: {
                "count": count,
                "fraction": count / len(valid) if valid else 0.0,
            }
            for name, count in hardness_counts.items()
        },
        "posterior_predictive": {
            "median_reduced_quadratic": median_reduced_ppc,
            "extreme_p_value_fraction": extreme_ppc_fraction,
            "fraction_p_below_0p01": float(np.mean(valid_frame.ppc_p < 0.01)),
            "fraction_p_above_0p99": float(np.mean(valid_frame.ppc_p > 0.99)),
            "line_residuals_all_successful_cases": line_summary,
        },
        "frozen_scientific_gate_evaluation": {
            "passed": False,
            "criteria": {
                "complete_and_integral": len(records) == expected,
                "failed_fraction": len(successful) == expected,
                "sampler_valid_fraction": gate_passed,
                "median_reduced_ppc": median_reduced_ppc
                <= float(stage_thresholds["maximum_median_reduced_ppc_chi2"]),
                "posterior_predictive_complete": predictive_complete,
                "posterior_predictive_p_value_extremes": extreme_ppc_fraction
                <= float(
                    stage_thresholds[
                        "maximum_extreme_posterior_predictive_p_value_fraction"
                    ]
                ),
                "per_fitted_line_residuals_and_context_trends": residual_gate[
                    "passed"
                ],
                "high_boundary_fraction": high_boundary_fraction
                <= float(stage_thresholds["maximum_high_boundary_fraction"]),
                "parameter_stability_against_line_ablation": False,
            },
            "metrics": {
                "median_reduced_ppc_chi2": median_reduced_ppc,
                "extreme_posterior_predictive_p_value_fraction": extreme_ppc_fraction,
                "high_boundary_fraction": high_boundary_fraction,
            },
            "line_residual_diagnostics": residual_gate,
            "line_ablation_status": (
                "not run; the stage already fails frozen sampler and posterior-"
                "predictive criteria, so an ablation run cannot authorize it"
            ),
            "note": (
                "The stage-100 panel deliberately over-samples adverse observable "
                "regimes and is not a population estimator. The frozen gates are "
                "nevertheless evaluated unchanged and are not relaxed post hoc."
            ),
        },
        "runtime": {
            "median_case_seconds": float(frame.elapsed_seconds.median()),
            "maximum_case_seconds": float(frame.elapsed_seconds.max()),
            "total_CPU_hours": float(frame.elapsed_seconds.sum() / 3600),
        },
        "invalid_cases": invalid_details,
        "decision": {
            "threshold_relaxed": False,
            "invalid_cases_reclassified": False,
            "automatic_retry_authorized": False,
            "population_posterior_stage_authorized": False,
            "exploratory_MAP_results_remain_available_with_their_existing_caveats": True,
        },
        "outputs": {
            "summary_rows": str(root / "exact_stage100_summary_rows_v403.csv"),
            "validity_by_stratum": str(
                root / "exact_stage100_validity_by_stratum_v403.csv"
            ),
            "MAP_vs_posterior_figure": str(figure_path),
            "validity_figure": str(
                root / "exact_stage100_validity_by_stratum_v403.png"
            ),
        },
        "provenance": {
            "config_sha256": file_sha256(config_path),
            "run_manifest_sha256": file_sha256(manifest_path),
            "run_fingerprint": fingerprint,
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    output_path = root / "exact_stage100_summary_v403.json"
    atomic_json(result, output_path)
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/exact_stage100_v403.yaml")
    args = parser.parse_args()
    run(Path(args.config))


if __name__ == "__main__":
    main()
