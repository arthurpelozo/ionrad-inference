"""Population summaries from exact posteriors with sampling uncertainty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import yaml

from provenance_v3 import file_sha256
from run_reference_stage1000_v410 import collect
from screen_observation_model_v405 import atomic_json


def weighted_quantile(values: np.ndarray, weights: np.ndarray, probabilities) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights) - 0.5 * sorted_weights
    cumulative /= np.sum(sorted_weights)
    return np.interp(np.asarray(probabilities, dtype=float), cumulative, sorted_values)


def weighted_pearson(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    weights = weights / np.sum(weights)
    x_centered = x - np.sum(weights * x)
    y_centered = y - np.sum(weights * y)
    denominator = np.sqrt(
        np.sum(weights * x_centered**2) * np.sum(weights * y_centered**2)
    )
    return float(np.sum(weights * x_centered * y_centered) / denominator)


def weighted_spearman(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    return weighted_pearson(rankdata(x), rankdata(y), weights)


def interval(values: np.ndarray) -> dict:
    q025, q16, q50, q84, q975 = np.quantile(
        np.asarray(values, dtype=float), [0.025, 0.16, 0.50, 0.84, 0.975]
    )
    return {
        "q025": float(q025),
        "q16": float(q16),
        "q50": float(q50),
        "q84": float(q84),
        "q975": float(q975),
    }


def load_samples(records: list[dict], parameters: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    blocks, metadata = [], []
    for record in sorted(records, key=lambda item: int(item["analysis_order"])):
        sample_path = Path(record["sample_file"])
        if not sample_path.is_file() or file_sha256(sample_path) != record["sample_file_sha256"]:
            raise RuntimeError(f"Posterior sample checksum failed: {sample_path}")
        samples = np.asarray(np.load(sample_path)["samples"], dtype=float)
        names = list(record["posterior"]["parameter_names"])
        blocks.append(samples[:, [names.index(name) for name in parameters]])
        metadata.append(
            {
                "analysis_order": int(record["analysis_order"]),
                "row_index": int(record["row_index"]),
                "object_group_id": int(record["object_group_id"]),
                "panel": str(record["panel"]),
                "population_weight": float(record["population_weight"]),
            }
        )
    return np.stack(blocks), pd.DataFrame(metadata)


def replicate_statistics(
    samples: np.ndarray,
    metadata: pd.DataFrame,
    settings: dict,
    rng: np.random.Generator,
    replicates: int,
) -> tuple[dict, dict, dict, dict]:
    parameters = list(settings["reported_parameters"])
    count, draws, _ = samples.shape
    weights_all = metadata.population_weight.to_numpy(float)
    distribution = {
        name: {
            "mean": np.empty(replicates),
            "q16": np.empty(replicates),
            "q50": np.empty(replicates),
            "q84": np.empty(replicates),
        }
        for name in parameters
    }
    histograms = {
        name: np.empty((replicates, len(settings["histogram_edges"][name]) - 1))
        for name in parameters
    }
    pairs = [("oh12", "logNO"), ("oh12", "ebv"), ("logNO", "ebv")]
    correlations = {
        f"{first}__{second}": {
            "pearson": np.empty(replicates),
            "spearman": np.empty(replicates),
        }
        for first, second in pairs
    }
    trend_edges = np.asarray(settings["oh12_trend_bins"], dtype=float)
    trend = np.full((replicates, len(trend_edges) - 1), np.nan)
    for replicate in range(replicates):
        selected = rng.integers(0, count, size=count)
        posterior_draw = rng.integers(0, draws, size=count)
        values = samples[selected, posterior_draw]
        weights = weights_all[selected]
        for column, name in enumerate(parameters):
            current = values[:, column]
            q16, q50, q84 = weighted_quantile(current, weights, [0.16, 0.50, 0.84])
            distribution[name]["mean"][replicate] = np.average(current, weights=weights)
            distribution[name]["q16"][replicate] = q16
            distribution[name]["q50"][replicate] = q50
            distribution[name]["q84"][replicate] = q84
            edges = np.asarray(settings["histogram_edges"][name], dtype=float)
            counts, _ = np.histogram(current, bins=edges, weights=weights)
            histograms[name][replicate] = counts / (
                np.sum(counts) * np.diff(edges)
            )
        for first, second in pairs:
            x = values[:, parameters.index(first)]
            y = values[:, parameters.index(second)]
            key = f"{first}__{second}"
            correlations[key]["pearson"][replicate] = weighted_pearson(x, y, weights)
            correlations[key]["spearman"][replicate] = weighted_spearman(x, y, weights)
        oh = values[:, parameters.index("oh12")]
        no = values[:, parameters.index("logNO")]
        for bin_index in range(len(trend_edges) - 1):
            use = (oh >= trend_edges[bin_index]) & (oh < trend_edges[bin_index + 1])
            if np.sum(use) >= 10:
                trend[replicate, bin_index] = weighted_quantile(
                    no[use], weights[use], [0.50]
                )[0]
    return distribution, histograms, correlations, {
        "edges": trend_edges, "logNO_median": trend
    }


def plot_population(settings: dict, histograms: dict, trend: dict, output: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), constrained_layout=True)
    colors = {"oh12": "#2b6cb0", "logNO": "#c05621", "ebv": "#2f855a"}
    labels = settings["parameter_labels"]
    for axis, name in zip(axes.ravel()[:3], settings["reported_parameters"]):
        edges = np.asarray(settings["histogram_edges"][name], dtype=float)
        centers = 0.5 * (edges[:-1] + edges[1:])
        values = histograms[name]
        q025, q16, q50, q84, q975 = np.nanquantile(
            values, [0.025, 0.16, 0.50, 0.84, 0.975], axis=0
        )
        axis.fill_between(centers, q025, q975, color=colors[name], alpha=0.14, label="95%")
        axis.fill_between(centers, q16, q84, color=colors[name], alpha=0.28, label="68%")
        axis.plot(centers, q50, color=colors[name], linewidth=2.0)
        axis.set_xlabel(labels[name])
        axis.set_ylabel("Densidade populacional")
        axis.legend(frameon=False, fontsize=9)
    axis = axes.ravel()[3]
    edges = np.asarray(trend["edges"], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    values = np.asarray(trend["logNO_median"], dtype=float)
    q025, q16, q50, q84, q975 = np.nanquantile(
        values, [0.025, 0.16, 0.50, 0.84, 0.975], axis=0
    )
    axis.fill_between(centers, q025, q975, color="#6b46c1", alpha=0.14, label="95%")
    axis.fill_between(centers, q16, q84, color="#6b46c1", alpha=0.28, label="68%")
    axis.plot(centers, q50, marker="o", color="#6b46c1", linewidth=2.0)
    axis.set_xlabel(settings["parameter_labels"]["oh12"])
    axis.set_ylabel("Mediana populacional de log10(N/O)")
    axis.legend(frameon=False, fontsize=9)
    figure.suptitle(
        "IonRad v4.1.9 — amostra probabilística com incerteza posterior e amostral",
        fontsize=13,
    )
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def analyze(config_path: Path) -> dict:
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    reference_path = Path(settings["reference_settings"])
    reference, rows, provenance, records = collect(reference_path)
    if len(records) != 1000 or not all(
        item.get("status") == "success" and item.get("valid") is True
        for item in records
    ):
        raise RuntimeError("The exact reference stage is not complete and valid.")
    scope_path = Path(settings["scientific_scope"])
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    if list(scope["reporting_scope"]["robust_primary_parameters"]) != list(
        settings["reported_parameters"]
    ):
        raise RuntimeError("Population parameters differ from the frozen scope.")
    metadata_path = Path(settings["stage_metadata"])
    design = json.loads(metadata_path.read_text(encoding="utf-8"))
    if design.get("population_reporting_allowed_by_design") is not True:
        raise RuntimeError("The frozen survey design does not allow population reporting.")
    samples, metadata = load_samples(records, list(settings["reported_parameters"]))
    primary = metadata.panel.eq(settings["primary_panel"]).to_numpy()
    if int(np.sum(primary)) != 900:
        raise RuntimeError("The primary probability panel is not 900 objects.")
    rng = np.random.default_rng(int(settings["seed"]))
    replicates = int(settings["bootstrap_posterior_replicates"])
    distribution, histograms, correlations, trend = replicate_statistics(
        samples[primary], metadata.loc[primary].reset_index(drop=True), settings, rng, replicates
    )
    distribution_summary = {
        name: {statistic: interval(values) for statistic, values in current.items()}
        for name, current in distribution.items()
    }
    correlation_summary = {
        name: {statistic: interval(values) for statistic, values in current.items()}
        for name, current in correlations.items()
    }
    trend_summary = []
    for index in range(len(trend["edges"]) - 1):
        values = trend["logNO_median"][:, index]
        values = values[np.isfinite(values)]
        trend_summary.append(
            {
                "oh12_low": float(trend["edges"][index]),
                "oh12_high": float(trend["edges"][index + 1]),
                "valid_replicates": len(values),
                "logNO_population_median": interval(values),
            }
        )

    # Design-complete sensitivity uses the certainty stratum with its weight 1.
    sensitivity_rng = np.random.default_rng(int(settings["seed"]) + 100003)
    complete_distribution, _, complete_correlations, _ = replicate_statistics(
        samples, metadata, settings, sensitivity_rng, replicates
    )
    sensitivity = {
        "distribution_q50_shift": {
            name: float(
                np.median(complete_distribution[name]["q50"])
                - np.median(distribution[name]["q50"])
            )
            for name in settings["reported_parameters"]
        },
        "spearman_shift": {
            name: float(
                np.median(complete_correlations[name]["spearman"])
                - np.median(correlations[name]["spearman"])
            )
            for name in correlations
        },
        "interpretation": "diagnostic only; primary science excludes the certainty stress panel",
    }
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    figure_path = root / "exact_population_distributions_v419.png"
    plot_population(settings, histograms, trend, figure_path)
    rows_path = root / "exact_probability_sample_posterior_summaries_v419.csv.gz"
    reference_rows = pd.read_csv(
        Path(reference["output_root"]) / "reference_stage1000_rows_v410.csv"
    )
    reference_rows[reference_rows.panel == settings["primary_panel"]].to_csv(
        rows_path, index=False, compression="gzip"
    )
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "exact_population_analysis_complete",
        "primary_cases": int(np.sum(primary)),
        "represented_nonstress_population_weight": float(
            metadata.loc[primary, "population_weight"].sum()
        ),
        "selected_unique_target_population": 168211,
        "bootstrap_posterior_replicates": replicates,
        "distribution_summary": distribution_summary,
        "correlation_summary": correlation_summary,
        "logNO_vs_oh12_trend": trend_summary,
        "certainty_stratum_sensitivity": sensitivity,
        "interpretation_constraints": {
            "target_population": settings["primary_population_interpretation"],
            "selected_HII_population_only": True,
            "parent_galaxy_population_claim": False,
            "posterior_and_sampling_uncertainty_propagated": True,
            "stress_panel_used_for_primary_science": False,
            "correlations_are_descriptive_not_causal": True,
        },
        "artifacts": {
            "figure": str(figure_path),
            "probability_rows": str(rows_path),
        },
        "provenance": {
            "settings_sha256": file_sha256(config_path),
            "reference_settings_sha256": file_sha256(reference_path),
            "reference_summary_sha256": file_sha256(
                Path(reference["output_root"]) / "reference_stage1000_summary_v410.json"
            ),
            "stage_metadata_sha256": file_sha256(metadata_path),
            "scientific_scope_sha256": file_sha256(scope_path),
            "figure_sha256": file_sha256(figure_path),
            "rows_sha256": file_sha256(rows_path),
            "runner_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(result, root / "exact_population_analysis_v419.json")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/exact_population_analysis_v419.yaml")
    args = parser.parse_args()
    analyze(Path(args.config))


if __name__ == "__main__":
    main()
