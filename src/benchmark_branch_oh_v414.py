"""Development-only branch-aware O/H posterior-summary benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
import yaml

from accelerated_posterior_v411 import (
    load_settings,
    load_targets,
    quantile_metrics,
    split_path,
    validate_frozen_split,
)
from accelerated_posterior_v412 import (
    decode_targets,
    encode_targets,
    physical_features,
)
from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


def balanced_weights(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=bool)
    count_high = int(np.sum(labels))
    count_low = int(len(labels) - count_high)
    if min(count_high, count_low) == 0:
        raise RuntimeError("A branch is absent from a training fold.")
    return np.where(
        labels,
        len(labels) / (2.0 * count_high),
        len(labels) / (2.0 * count_low),
    )


def load_base_predictions(path: Path, development: pd.DataFrame) -> pd.DataFrame:
    table = pd.read_csv(path)
    identity = ["analysis_order", "row_index", "object_group_id", "panel", "fold"]
    expected = development[identity].reset_index(drop=True)
    observed = table[identity].reset_index(drop=True)
    if not expected.equals(observed):
        raise RuntimeError("The v4.1.2 OOF table does not match the frozen development set.")
    return table


def benchmark(config_path: Path) -> dict:
    experiment = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_path = Path(experiment["base_settings"])
    settings = load_settings(base_path)
    split = validate_frozen_split(base_path, settings)
    development = (
        split[split.split == "development"]
        .sort_values("analysis_order")
        .reset_index(drop=True)
    )
    x, feature_names = physical_features(settings, development)
    raw, output_names = load_targets(settings, development)
    base_table = load_base_predictions(
        Path(experiment["base_oof_predictions"]), development
    )
    base_prediction = np.column_stack(
        [base_table[f"accelerated_{name}"].to_numpy(float) for name in output_names]
    )
    parameters = list(settings["parameters"])
    quantiles = list(settings["posterior_quantiles"])
    oh_slice = slice(0, len(quantiles))
    oh_raw = raw[:, oh_slice]
    oh_encoded = encode_targets(oh_raw, parameters=1)
    median_index = quantiles.index("q50")
    candidates: list[dict] = []
    candidate_predictions: dict[str, np.ndarray] = {}
    classifier_spec = experiment["classifier"]
    regressor_spec = experiment["within_branch_regressor"]

    for threshold_index, threshold in enumerate(experiment["branch_thresholds"]):
        branch_probability = np.full(len(development), np.nan)
        low_prediction = np.full_like(oh_raw, np.nan)
        high_prediction = np.full_like(oh_raw, np.nan)
        prediction_elapsed = 0.0
        labels = oh_raw[:, median_index] > float(threshold)
        for fold in range(int(settings["split"]["development_folds"])):
            train = development.fold.to_numpy() != fold
            test = ~train
            seed = int(experiment["seed"]) + threshold_index * 1009 + fold
            classifier = ExtraTreesClassifier(
                n_estimators=int(classifier_spec["n_estimators"]),
                min_samples_leaf=int(classifier_spec["min_samples_leaf"]),
                max_features=float(classifier_spec["max_features"]),
                random_state=seed,
                n_jobs=int(experiment["workers"]),
            )
            classifier.fit(x[train], labels[train], sample_weight=balanced_weights(labels[train]))
            regressors = []
            for high in (False, True):
                use = train & (labels == high)
                model = ExtraTreesRegressor(
                    n_estimators=int(regressor_spec["n_estimators"]),
                    min_samples_leaf=int(regressor_spec["min_samples_leaf"]),
                    max_features=float(regressor_spec["max_features"]),
                    random_state=seed + (7919 if high else 0),
                    n_jobs=int(experiment["workers"]),
                )
                model.fit(x[use], oh_encoded[use])
                regressors.append(model)
            started = time.perf_counter()
            branch_probability[test] = classifier.predict_proba(x[test])[:, 1]
            low_prediction[test] = decode_targets(regressors[0].predict(x[test]), parameters=1)
            high_prediction[test] = decode_targets(regressors[1].predict(x[test]), parameters=1)
            prediction_elapsed += time.perf_counter() - started

        for probability_cut in experiment["classification_probability_cuts"]:
            choose_high = branch_probability >= float(probability_cut)
            oh_prediction = np.where(
                choose_high[:, None], high_prediction, low_prediction
            )
            prediction = base_prediction.copy()
            prediction[:, oh_slice] = oh_prediction
            metrics = quantile_metrics(raw, prediction, development, settings)
            name = f"threshold_{float(threshold):.2f}_pcut_{float(probability_cut):.2f}"
            true_positive = int(np.sum(choose_high & labels))
            false_positive = int(np.sum(choose_high & ~labels))
            false_negative = int(np.sum(~choose_high & labels))
            true_negative = int(np.sum(~choose_high & ~labels))
            candidates.append(
                {
                    "name": name,
                    "branch_threshold": float(threshold),
                    "classification_probability_cut": float(probability_cut),
                    "metrics": metrics,
                    "classification": {
                        "true_high_cases": int(np.sum(labels)),
                        "predicted_high_cases": int(np.sum(choose_high)),
                        "true_positive": true_positive,
                        "false_positive": false_positive,
                        "false_negative": false_negative,
                        "true_negative": true_negative,
                        "high_branch_recall": true_positive / max(1, true_positive + false_negative),
                        "high_branch_precision": true_positive / max(1, true_positive + false_positive),
                    },
                    "prediction_seconds_per_galaxy": prediction_elapsed / len(development),
                    "passed": bool(metrics["passed"]),
                }
            )
            candidate_predictions[name] = prediction

    selected = min(candidates, key=lambda item: item["metrics"]["normalized_error_score"])
    selected_prediction = candidate_predictions[selected["name"]]
    table = development[
        ["analysis_order", "row_index", "object_group_id", "panel", "fold"]
    ].copy()
    for index, name in enumerate(output_names):
        table[f"reference_{name}"] = raw[:, index]
        table[f"accelerated_{name}"] = selected_prediction[:, index]
    root = Path(experiment["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    prediction_path = root / "development_oof_predictions_v414.csv.gz"
    table.to_csv(prediction_path, index=False, compression="gzip")
    result = {
        "schema_version": 1,
        "scientific_role": experiment["scientific_role"],
        "status": "development_branch_benchmark_complete_final_holdout_untouched",
        "development_cases": len(development),
        "features": len(feature_names),
        "candidates": candidates,
        "selected_candidate": selected["name"],
        "development_gate_passed": bool(selected["passed"]),
        "final_holdout_targets_read": False,
        "full_catalog_authorized": False,
        "provenance": {
            "experiment_settings_sha256": file_sha256(config_path),
            "base_settings_sha256": file_sha256(base_path),
            "split_sha256": file_sha256(split_path(settings)),
            "base_oof_predictions_sha256": file_sha256(Path(experiment["base_oof_predictions"])),
            "reference_summary_sha256": file_sha256(Path(settings["reference_summary"])),
            "runner_sha256": file_sha256(Path(__file__)),
            "oof_predictions_sha256": file_sha256(prediction_path),
        },
    }
    atomic_json(result, root / "development_benchmark_v414.json")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/accelerated_branch_v414.yaml")
    args = parser.parse_args()
    benchmark(Path(args.config))


if __name__ == "__main__":
    main()
