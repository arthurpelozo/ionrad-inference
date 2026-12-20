"""Diagnose whether the exact-sample O/H--N/O trend is physical or induced.

The diagnostic keeps three logically distinct layers separate:

1. same-family recovery over a broad, nearly independent synthetic design;
2. the already completed selection-forward experiment, in which N/O was drawn
   independently but the survey waterfall was applied before inference; and
3. the exact v4.1.0 posteriors for the 900-object probability sample.

It does not fit a population relation.  Its purpose is to decide whether an
objectwise posterior-summary correlation is safe to interpret physically.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import yaml

from provenance_v3 import file_sha256
from run_reference_stage1000_v410 import collect
from screen_observation_model_v405 import atomic_json


SCENARIO_LABELS = {
    "rho_m0p6": r"parent $\rho_{\mathrm{O/H},U}=-0.6$",
    "rho_p0p0": r"parent $\rho_{\mathrm{O/H},U}=0.0$",
    "rho_p0p6": r"parent $\rho_{\mathrm{O/H},U}=+0.6$",
}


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


def weighted_pearson(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    weights = weights / np.sum(weights)
    x_centered = np.asarray(x, dtype=float) - np.sum(weights * x)
    y_centered = np.asarray(y, dtype=float) - np.sum(weights * y)
    denominator = np.sqrt(
        np.sum(weights * x_centered**2) * np.sum(weights * y_centered**2)
    )
    return float(np.sum(weights * x_centered * y_centered) / denominator)


def weighted_spearman(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    return weighted_pearson(rankdata(x), rankdata(y), weights)


def bootstrap_spearman(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    replicates: int,
    weights: np.ndarray | None = None,
) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
    estimates = np.empty(replicates, dtype=float)
    for index in range(replicates):
        chosen = rng.integers(0, len(x), len(x))
        if weights is None:
            estimates[index] = spearmanr(x[chosen], y[chosen]).statistic
        else:
            estimates[index] = weighted_spearman(
                x[chosen], y[chosen], weights[chosen]
            )
    point = (
        float(spearmanr(x, y).statistic)
        if weights is None
        else weighted_spearman(x, y, weights)
    )
    return {"point": point, "bootstrap": interval(estimates)}


def load_same_family(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    connection = sqlite3.connect(path)
    try:
        rows = connection.execute(
            "SELECT model_id, replicate, truth_json, q50_json "
            "FROM cases WHERE valid = 1 ORDER BY model_id, replicate"
        ).fetchall()
    finally:
        connection.close()
    records = []
    for model_id, replicate, truth_json, q50_json in rows:
        truth = np.asarray(json.loads(truth_json), dtype=float)
        q50 = np.asarray(json.loads(q50_json), dtype=float)
        records.append(
            {
                "model_id": model_id,
                "replicate": int(replicate),
                "truth_oh12": truth[0],
                "truth_logNO": truth[2],
                "q50_oh12": q50[0],
                "q50_logNO": q50[2],
            }
        )
    cases = pd.DataFrame(records)
    models = (
        cases.groupby("model_id", as_index=False)
        .agg(
            truth_oh12=("truth_oh12", "first"),
            truth_logNO=("truth_logNO", "first"),
            q50_oh12=("q50_oh12", "median"),
            q50_logNO=("q50_logNO", "median"),
            valid_replicates=("replicate", "count"),
        )
        .sort_values("model_id")
        .reset_index(drop=True)
    )
    return cases, models


def load_selection(root: Path) -> pd.DataFrame:
    blocks = []
    for csv_path in sorted(root.glob("*_inference_cases.csv")):
        scenario = csv_path.name.replace("_inference_cases.csv", "")
        inputs = pd.read_csv(csv_path)
        posterior = []
        for case_id in inputs.case_id.astype(str):
            case_path = root / "posterior_cases" / f"{case_id}.json"
            case = json.loads(case_path.read_text(encoding="utf-8"))
            if case.get("status") != "success" or case.get("valid") is not True:
                continue
            names = list(case["result"]["parameter_names"])
            q50 = np.asarray(case["result"]["q50"], dtype=float)
            posterior.append(
                {
                    "case_id": case_id,
                    "q50_oh12": q50[names.index("oh12")],
                    "q50_logNO": q50[names.index("logNO")],
                }
            )
        merged = inputs.merge(pd.DataFrame(posterior), on="case_id", how="inner")
        merged.insert(0, "scenario", scenario)
        blocks.append(merged)
    return pd.concat(blocks, ignore_index=True)


def load_exact_probability_sample(
    reference_settings: Path, primary_panel: str
) -> tuple[np.ndarray, pd.DataFrame]:
    _, _, _, records = collect(reference_settings)
    blocks, metadata = [], []
    for record in sorted(records, key=lambda item: int(item["analysis_order"])):
        if record.get("status") != "success" or record.get("valid") is not True:
            raise RuntimeError("The exact reference stage contains an invalid case.")
        if record["panel"] != primary_panel:
            continue
        sample_path = Path(record["sample_file"])
        if file_sha256(sample_path) != record["sample_file_sha256"]:
            raise RuntimeError(f"Posterior checksum failed: {sample_path}")
        samples = np.asarray(np.load(sample_path)["samples"], dtype=float)
        names = list(record["posterior"]["parameter_names"])
        blocks.append(samples[:, [names.index("oh12"), names.index("logNO"), names.index("ebv")]])
        metadata.append(
            {
                "analysis_order": int(record["analysis_order"]),
                "row_index": int(record["row_index"]),
                "population_weight": float(record["population_weight"]),
            }
        )
    return np.stack(blocks), pd.DataFrame(metadata)


def covariance_decomposition(samples: np.ndarray, weights: np.ndarray) -> dict:
    values = samples[:, :, :2]
    means = np.mean(values, axis=1)
    within = np.asarray([np.cov(block, rowvar=False, ddof=1) for block in values])
    normalized = weights / np.sum(weights)
    centered = means - np.sum(normalized[:, None] * means, axis=0)
    between = np.einsum("i,ij,ik->jk", normalized, centered, centered)
    average_within = np.einsum("i,ijk->jk", normalized, within)
    total = between + average_within

    def correlation(matrix: np.ndarray) -> float:
        return float(matrix[0, 1] / np.sqrt(matrix[0, 0] * matrix[1, 1]))

    individual = np.asarray(
        [np.corrcoef(block[:, 0], block[:, 1])[0, 1] for block in values]
    )
    return {
        "between_object_posterior_mean_covariance": between.tolist(),
        "mean_within_object_posterior_covariance": average_within.tolist(),
        "posterior_mixture_total_covariance": total.tolist(),
        "between_object_correlation": correlation(between),
        "within_object_correlation_equivalent": correlation(average_within),
        "posterior_mixture_total_correlation": correlation(total),
        "within_fraction_of_absolute_total_oh12_logNO_covariance": float(
            abs(average_within[0, 1]) / abs(total[0, 1])
        ),
        "individual_posterior_correlation": interval(individual),
    }


def plot_diagnostic(
    models: pd.DataFrame,
    selection: pd.DataFrame,
    exact_q50: np.ndarray,
    exact_weights: np.ndarray,
    correlations: list[dict],
    output: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(12.0, 9.2), constrained_layout=True)

    axis = axes[0, 0]
    axis.scatter(models.truth_oh12, models.truth_logNO, s=20, alpha=0.55, color="#718096", label="Truth")
    axis.scatter(models.q50_oh12, models.q50_logNO, s=20, alpha=0.55, color="#2b6cb0", label="Recovered median")
    axis.set_title("A. Broad same-family recovery")
    axis.set_xlabel("12+log(O/H)")
    axis.set_ylabel("log(N/O)")
    axis.legend(frameon=False)

    axis = axes[0, 1]
    colors = {"rho_m0p6": "#805ad5", "rho_p0p0": "#dd6b20", "rho_p0p6": "#319795"}
    for scenario, block in selection.groupby("scenario"):
        axis.scatter(
            block.truth_oh12,
            block.truth_logNO,
            s=18,
            alpha=0.42,
            color=colors.get(scenario, "#718096"),
            label=SCENARIO_LABELS.get(scenario, scenario),
        )
    axis.set_title("B. Selection creates an O/H--N/O boundary")
    axis.set_xlabel("True 12+log(O/H)")
    axis.set_ylabel("True log(N/O)")
    axis.legend(frameon=False, fontsize=8)

    axis = axes[1, 0]
    sizes = 10.0 + 30.0 * np.sqrt(exact_weights / np.max(exact_weights))
    points = axis.scatter(
        exact_q50[:, 0],
        exact_q50[:, 1],
        c=exact_q50[:, 2],
        s=sizes,
        alpha=0.55,
        cmap="viridis",
        edgecolors="none",
    )
    figure.colorbar(points, ax=axis, label="Posterior median E(B-V)")
    axis.set_title("C. Exact 900-object sample (diagnostic only)")
    axis.set_xlabel("Posterior median 12+log(O/H)")
    axis.set_ylabel("Posterior median log(N/O)")

    axis = axes[1, 1]
    labels = [item["label"] for item in correlations]
    points = np.asarray([item["point"] for item in correlations], dtype=float)
    lower = np.asarray([item["q025"] for item in correlations], dtype=float)
    upper = np.asarray([item["q975"] for item in correlations], dtype=float)
    positions = np.arange(len(labels))
    axis.errorbar(
        points,
        positions,
        xerr=np.vstack((points - lower, upper - points)),
        fmt="o",
        color="#2d3748",
        ecolor="#718096",
        capsize=3,
    )
    axis.axvline(0.0, color="black", linewidth=1)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlim(-1.02, 0.35)
    axis.set_xlabel("Spearman correlation (95% bootstrap interval)")
    axis.set_title("D. Correlation mapping through the pipeline")

    figure.suptitle(
        "O/H--N/O association audit: selection, inference, and exact SDSS posteriors",
        fontsize=13,
    )
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def analyze(config_path: Path) -> dict:
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(int(settings["seed"]))
    replicates = int(settings["bootstrap_replicates"])

    same_cases, same_models = load_same_family(Path(settings["same_family_database"]))
    same_truth = bootstrap_spearman(
        same_models.truth_oh12.to_numpy(),
        same_models.truth_logNO.to_numpy(),
        rng,
        replicates,
    )
    same_inferred = bootstrap_spearman(
        same_models.q50_oh12.to_numpy(),
        same_models.q50_logNO.to_numpy(),
        rng,
        replicates,
    )
    same_error = bootstrap_spearman(
        (same_models.q50_oh12 - same_models.truth_oh12).to_numpy(),
        (same_models.q50_logNO - same_models.truth_logNO).to_numpy(),
        rng,
        replicates,
    )

    selection_root = Path(settings["selection_root"])
    selection = load_selection(selection_root)
    selection_summary = {}
    plot_correlations = [
        {"label": "Same-family truth", **same_truth["bootstrap"], "point": same_truth["point"]},
        {"label": "Same-family recovered", **same_inferred["bootstrap"], "point": same_inferred["point"]},
    ]
    for scenario, block in selection.groupby("scenario", sort=True):
        true_value = bootstrap_spearman(
            block.truth_oh12.to_numpy(),
            block.truth_logNO.to_numpy(),
            rng,
            replicates,
        )
        inferred_value = bootstrap_spearman(
            block.q50_oh12.to_numpy(),
            block.q50_logNO.to_numpy(),
            rng,
            replicates,
        )
        error_value = bootstrap_spearman(
            (block.q50_oh12 - block.truth_oh12).to_numpy(),
            (block.q50_logNO - block.truth_logNO).to_numpy(),
            rng,
            replicates,
        )
        selection_summary[scenario] = {
            "valid_exact_inference_cases": len(block),
            "selected_truth_oh12_logNO_spearman": true_value,
            "inferred_q50_oh12_logNO_spearman": inferred_value,
            "inference_error_spearman": error_value,
        }
        plot_correlations.extend(
            [
                {"label": f"{SCENARIO_LABELS.get(scenario, scenario)}: selected", **true_value["bootstrap"], "point": true_value["point"]},
                {"label": f"{SCENARIO_LABELS.get(scenario, scenario)}: inferred", **inferred_value["bootstrap"], "point": inferred_value["point"]},
            ]
        )

    samples, metadata = load_exact_probability_sample(
        Path(settings["reference_settings"]), settings["primary_panel"]
    )
    if len(samples) != 900:
        raise RuntimeError(f"Expected 900 probability cases, found {len(samples)}.")
    weights = metadata.population_weight.to_numpy(float)
    exact_q50 = np.median(samples, axis=1)
    exact_q50_spearman = bootstrap_spearman(
        exact_q50[:, 0], exact_q50[:, 1], rng, replicates, weights
    )
    decomposition = covariance_decomposition(samples, weights)

    population_result_path = Path(settings["population_result"])
    population_result = json.loads(population_result_path.read_text(encoding="utf-8"))
    posterior_draw_spearman = population_result["correlation_summary"]["oh12__logNO"]["spearman"]
    plot_correlations.extend(
        [
            {"label": "Real sample q50", **exact_q50_spearman["bootstrap"], "point": exact_q50_spearman["point"]},
            {
                "label": "Real posterior draws",
                **posterior_draw_spearman,
                "point": posterior_draw_spearman["q50"],
            },
        ]
    )

    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    figure_path = root / "oh12_logNO_association_diagnostic_v4191.png"
    plot_diagnostic(same_models, selection, exact_q50, weights, plot_correlations, figure_path)

    cases_path = root / "association_diagnostic_cases_v4191.csv.gz"
    same_export = same_models.assign(source="same_family", scenario="independent_design")
    selection_export = selection[
        ["scenario", "case_id", "truth_oh12", "truth_logNO", "q50_oh12", "q50_logNO"]
    ].assign(source="selection_forward")
    pd.concat([same_export, selection_export], ignore_index=True, sort=False).to_csv(
        cases_path, index=False, compression="gzip"
    )

    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "association_diagnostic_complete",
        "same_family_independent_design": {
            "valid_cases": len(same_cases),
            "unique_models": len(same_models),
            "truth_oh12_logNO_spearman": same_truth,
            "recovered_q50_oh12_logNO_spearman": same_inferred,
            "recovery_error_spearman": same_error,
            "interpretation": "The broad same-family experiment does not automatically manufacture a strong population anti-correlation.",
        },
        "selection_forward_reanalysis": {
            "design_fact": "logNO was drawn independently of oh12 and logU in every parent scenario",
            "scenarios": selection_summary,
            "interpretation": "The exact survey waterfall creates a strong O/H--N/O anti-correlation among selected truths and inference generally strengthens it.",
        },
        "exact_probability_sample": {
            "cases": len(samples),
            "represented_nonstress_population_weight": float(np.sum(weights)),
            "posterior_q50_spearman": exact_q50_spearman,
            "posterior_draw_and_design_spearman_from_v419": posterior_draw_spearman,
            "covariance_decomposition": decomposition,
        },
        "scientific_verdict": {
            "marginal_distributions_status": "retain as model-conditional descriptions of the selected HII sample",
            "oh12_logNO_association_status": "not publishable as a physical chemical-evolution relation",
            "reason": "The same BPT/SN/EW selection can transform independent parent O/H and N/O into an anti-correlation close to that observed, while individual posteriors also have aligned negative covariance.",
            "required_before_physical_association_claim": [
                "selection-forward validation using the final v4.0.6 observation model",
                "an explicitly declared astrophysical population model rather than uniform cube marginals",
                "hierarchical inference or an equivalent method that propagates each joint posterior and the selection function",
            ],
            "v419_joint_trend_superseded": True,
        },
        "limitations": [
            "The selection-forward exact inferences use the v3.9 observation model and predate the v4.0.6 SII nuisance parameter.",
            "The controlled parent populations use uniform physical marginals and are stress tests, not an astrophysical population prior.",
            "The same-family independent design is broad; behavior on a narrow astrophysical locus can differ.",
        ],
        "artifacts": {"figure": str(figure_path), "case_table": str(cases_path)},
        "provenance": {
            "settings_sha256": file_sha256(config_path),
            "runner_sha256": file_sha256(Path(__file__)),
            "same_family_database_sha256": file_sha256(Path(settings["same_family_database"])),
            "same_family_summary_sha256": file_sha256(Path(settings["same_family_summary"])),
            "selection_prepare_summary_sha256": file_sha256(Path(settings["selection_prepare_summary"])),
            "selection_inference_summary_sha256": file_sha256(Path(settings["selection_inference_summary"])),
            "population_result_sha256": file_sha256(population_result_path),
            "figure_sha256": file_sha256(figure_path),
            "case_table_sha256": file_sha256(cases_path),
        },
    }
    output = root / "population_association_diagnostic_v4191.json"
    atomic_json(result, output)
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="config/population_association_diagnostic_v4191.yaml"
    )
    args = parser.parse_args()
    analyze(Path(args.config))


if __name__ == "__main__":
    main()
