"""Cross-fitted exploratory search for a recoverable BPASS hardness mode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh
from scipy.stats import pearsonr, spearmanr
import yaml

from provenance_v3 import atomic_replace, file_sha256


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def collect(root: Path, names: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    truth, estimated, model_ids = [], [], []
    for path in sorted(root.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "success" or record.get("valid") is not True:
            continue
        derived_names = list(record["derived_names"])
        q_names = list(record["result"]["derived_source"]["names"])
        truth.append([record["derived_truth"][derived_names.index(name)] for name in names])
        estimated.append(
            [record["result"]["derived_source"]["q50"][q_names.index(name)] for name in names]
        )
        model_ids.append(str(record["model_id"]))
    return np.asarray(truth, dtype=float), np.asarray(estimated, dtype=float), model_ids


def learn_mode(
    truth: np.ndarray, estimated: np.ndarray, ridge_fraction: float, orient_index: int
) -> np.ndarray:
    centered_truth = truth - truth.mean(axis=0)
    error = estimated - truth
    truth_covariance = np.cov(centered_truth, rowvar=False, ddof=1)
    error_second_moment = error.T @ error / len(error)
    ridge = ridge_fraction * np.trace(truth_covariance) / truth.shape[1]
    values, vectors = eigh(
        error_second_moment,
        truth_covariance + ridge * np.eye(truth.shape[1]),
    )
    weights = vectors[:, int(np.argmin(values))]
    scale = np.std(centered_truth @ weights, ddof=1)
    weights = weights / scale
    if weights[orient_index] < 0:
        weights = -weights
    return weights


def evaluate(truth: np.ndarray, estimated: np.ndarray, weights: np.ndarray) -> dict:
    true_mode = truth @ weights
    estimated_mode = estimated @ weights
    error = estimated_mode - true_mode
    return {
        "cases": len(truth),
        "median_bias": float(np.median(error)),
        "mean_bias": float(np.mean(error)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "truth_standard_deviation": float(np.std(true_mode, ddof=1)),
        "normalized_rmse": float(
            np.sqrt(np.mean(error**2)) / np.std(true_mode, ddof=1)
        ),
        "pearson_r": float(pearsonr(true_mode, estimated_mode).statistic),
        "spearman_rho": float(spearmanr(true_mode, estimated_mode).statistic),
        "true_mode": true_mode,
        "estimated_mode": estimated_mode,
    }


def individual_metrics(truth: np.ndarray, estimated: np.ndarray, names: list[str]) -> dict:
    output = {}
    for index, name in enumerate(names):
        error = estimated[:, index] - truth[:, index]
        truth_sd = np.std(truth[:, index], ddof=1)
        output[name] = {
            "median_bias": float(np.median(error)),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "truth_standard_deviation": float(truth_sd),
            "normalized_rmse": float(np.sqrt(np.mean(error**2)) / truth_sd),
            "pearson_r": float(
                pearsonr(truth[:, index], estimated[:, index]).statistic
            ),
            "spearman_rho": float(
                spearmanr(truth[:, index], estimated[:, index]).statistic
            ),
        }
    return output


def serializable_evaluation(value: dict) -> dict:
    return {key: item for key, item in value.items() if key not in ("true_mode", "estimated_mode")}


def run(settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    names = list(settings["hardness_names"])
    truth_a, estimated_a, ids_a = collect(Path(settings["fold_a_root"]), names)
    truth_b, estimated_b, ids_b = collect(Path(settings["fold_b_root"]), names)
    overlap = sorted(set(ids_a).intersection(ids_b))
    if overlap:
        raise RuntimeError(f"Hardness-mode folds overlap: {overlap[:5]}")
    if min(len(truth_a), len(truth_b)) < 100:
        raise RuntimeError("Too few valid independent models for hardness-mode exploration.")
    method = settings["method"]
    orient_index = names.index(method["orient_positive_coefficient_for"])
    weights_a = learn_mode(
        truth_a,
        estimated_a,
        float(method["covariance_ridge_fraction"]),
        orient_index,
    )
    weights_b = learn_mode(
        truth_b,
        estimated_b,
        float(method["covariance_ridge_fraction"]),
        orient_index,
    )
    evaluation_b = evaluate(truth_b, estimated_b, weights_a)
    evaluation_a = evaluate(truth_a, estimated_a, weights_b)
    unit_a = weights_a / np.linalg.norm(weights_a)
    unit_b = weights_b / np.linalg.norm(weights_b)
    cosine = float(unit_a @ unit_b)

    pooled_truth = np.vstack((truth_a, truth_b))
    pooled_estimated = np.vstack((estimated_a, estimated_b))
    mode_a_on_pooled_truth = pooled_truth @ weights_a
    mode_b_on_pooled_truth = pooled_truth @ weights_b
    mode_value_pearson = float(
        pearsonr(mode_a_on_pooled_truth, mode_b_on_pooled_truth).statistic
    )
    mode_value_spearman = float(
        spearmanr(mode_a_on_pooled_truth, mode_b_on_pooled_truth).statistic
    )
    individual = individual_metrics(pooled_truth, pooled_estimated, names)
    crossfit_true = np.concatenate(
        (evaluation_a["true_mode"], evaluation_b["true_mode"])
    )
    crossfit_estimated = np.concatenate(
        (evaluation_a["estimated_mode"], evaluation_b["estimated_mode"])
    )
    # Fold-specific modes have unit truth variance but arbitrary offsets.
    split = len(evaluation_a["true_mode"])
    for start, stop in ((0, split), (split, len(crossfit_true))):
        mean = np.mean(crossfit_true[start:stop])
        crossfit_true[start:stop] -= mean
        crossfit_estimated[start:stop] -= mean

    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    figure_path = root / "hardness_mode_crossfit_v403.png"
    fig, axis = plt.subplots(figsize=(6.3, 5.5), constrained_layout=True)
    axis.scatter(crossfit_true, crossfit_estimated, s=12, alpha=0.55)
    limits = [
        float(min(crossfit_true.min(), crossfit_estimated.min())),
        float(max(crossfit_true.max(), crossfit_estimated.max())),
    ]
    axis.plot(limits, limits, color="black", linewidth=1, linestyle="--")
    axis.set_xlabel("True cross-fitted hardness mode [standardized]")
    axis.set_ylabel("Posterior-median mode estimate [standardized]")
    axis.set_title("Exploratory only: no calibrated interval for the learned mode")
    fig.savefig(figure_path, dpi=220)
    plt.close(fig)

    result = {
        "schema_version": 1,
        "exploratory_only": True,
        "observed_galaxy_reporting_authorized": False,
        "fold_integrity": {
            "fold_a_valid": len(truth_a),
            "fold_b_valid": len(truth_b),
            "model_overlap": overlap,
        },
        "learn_on_a_weights": dict(zip(names, weights_a.astype(float).tolist())),
        "learn_on_b_weights": dict(zip(names, weights_b.astype(float).tolist())),
        "weight_direction_cosine_similarity": cosine,
        "mode_value_stability_on_pooled_true_spectra": {
            "pearson_r": mode_value_pearson,
            "spearman_rho": mode_value_spearman,
            "note": "This is more physically relevant than coefficient cosine because the four hardness coordinates are strongly correlated on the BPASS manifold.",
        },
        "evaluate_on_a_after_learning_on_b": serializable_evaluation(evaluation_a),
        "evaluate_on_b_after_learning_on_a": serializable_evaluation(evaluation_b),
        "individual_hardness_pooled_metrics": individual,
        "interpretation": settings["interpretation"],
        "required_before_scientific_use": [
            "freeze one common weight vector without using its final test set",
            "validate same-family recovery and SBC for that scalar",
            "calibrate its reported interval on independent models",
            "repeat out-of-family recovery for that scalar",
            "require per-galaxy information gain, shrinkage, and prior stability",
        ],
        "figure": str(figure_path),
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "fold_a_root": settings["fold_a_root"],
            "fold_b_root": settings["fold_b_root"],
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(result, root / "hardness_mode_summary_v403.json")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/hardness_mode_exploration_v403.yaml")
    args = parser.parse_args()
    run(Path(args.config))


if __name__ == "__main__":
    main()
