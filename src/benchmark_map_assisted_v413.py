"""Development-only ceiling test for a MAP-assisted accelerated posterior.

This module intentionally has no holdout-validation action.  It combines the
already computed physical MAP diagnostics with the v4.1.2 spectral features and
evaluates five-fold out-of-fold performance on the frozen 800-object
development set.  A positive result motivates a faster MAP engine; it does not
itself authorize the final holdout or the survey catalog.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from accelerated_posterior_v411 import (
    load_settings,
    load_targets,
    quantile_metrics,
    split_path,
    validate_frozen_split,
)
from accelerated_posterior_v412 import (
    EncodedRegressor,
    decode_targets,
    encode_targets,
    physical_features,
    tail_weights,
)
from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


def load_map_features(
    path: Path, rows: pd.DataFrame, columns: list[str]
) -> np.ndarray:
    table = pd.read_csv(path)
    if len(table) != 1000 or not table.status.eq("success").all():
        raise RuntimeError("The frozen v4.0.6 MAP table is not 1000/1000 successful.")
    identity = ["analysis_order", "row_index"]
    if table.duplicated(identity).any():
        raise RuntimeError("Duplicate identities in the MAP table.")
    selected = rows[identity].merge(
        table[identity + columns], on=identity, how="left", validate="one_to_one"
    )
    values = selected[columns].copy()
    for name in columns:
        if values[name].dtype == bool:
            values[name] = values[name].astype(float)
    matrix = values.to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        raise RuntimeError("Non-finite MAP-assisted features.")
    return matrix.astype(np.float32)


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
    if len(development) != 800:
        raise RuntimeError("Expected the frozen 800-object development set.")

    spectrum, spectrum_names = physical_features(settings, development)
    raw, output_names = load_targets(settings, development)
    encoded = encode_targets(raw, len(settings["parameters"]))
    feature_sets: dict[str, tuple[np.ndarray, list[str]]] = {}
    for name, columns in experiment["map_feature_sets"].items():
        map_matrix = load_map_features(Path(experiment["map_table"]), development, columns)
        feature_sets[name] = (
            np.column_stack((spectrum, map_matrix)),
            [*spectrum_names, *[f"physical_MAP:{column}" for column in columns]],
        )

    results: list[dict] = []
    predictions: dict[str, np.ndarray] = {}
    for candidate_index, specification in enumerate(experiment["candidate_models"]):
        x, names = feature_sets[specification["feature_set"]]
        prediction = np.full_like(raw, np.nan)
        elapsed = 0.0
        for fold in range(int(settings["split"]["development_folds"])):
            train = development.fold.to_numpy() != fold
            test = ~train
            model = EncodedRegressor(
                specification,
                int(experiment["seed"]) + candidate_index * 1009 + fold,
                int(experiment["workers"]),
            )
            model.fit(
                x[train],
                encoded[train],
                tail_weights(raw[train], bool(specification.get("tail_weighted", False))),
            )
            started = time.perf_counter()
            prediction[test] = decode_targets(
                model.predict(x[test]), len(settings["parameters"])
            )
            elapsed += time.perf_counter() - started
        metrics = quantile_metrics(raw, prediction, development, settings)
        seconds = elapsed / len(development)
        results.append(
            {
                "candidate": specification,
                "features": len(names),
                "metrics": metrics,
                "prediction_seconds_per_galaxy_excluding_MAP": seconds,
                "posterior_accuracy_passed": bool(metrics["passed"]),
            }
        )
        predictions[specification["name"]] = prediction

    selected = min(results, key=lambda value: value["metrics"]["normalized_error_score"])
    selected_name = selected["candidate"]["name"]
    table = development[
        ["analysis_order", "row_index", "object_group_id", "panel", "fold"]
    ].copy()
    for index, name in enumerate(output_names):
        table[f"reference_{name}"] = raw[:, index]
        table[f"accelerated_{name}"] = predictions[selected_name][:, index]
    root = Path(experiment["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    prediction_path = root / "development_oof_predictions_v413.csv.gz"
    table.to_csv(prediction_path, index=False, compression="gzip")
    result = {
        "schema_version": 1,
        "scientific_role": experiment["scientific_role"],
        "status": "development_ceiling_complete_final_holdout_untouched",
        "development_cases": len(development),
        "candidates": results,
        "selected_candidate": selected_name,
        "development_posterior_accuracy_passed": bool(
            selected["posterior_accuracy_passed"]
        ),
        "interpretation": (
            "Passing motivates engineering a fast MAP computation; it does not "
            "authorize final-holdout access or full-catalog inference."
        ),
        "final_holdout_targets_read": False,
        "full_catalog_authorized": False,
        "provenance": {
            "experiment_settings_sha256": file_sha256(config_path),
            "base_settings_sha256": file_sha256(base_path),
            "split_sha256": file_sha256(split_path(settings)),
            "map_table_sha256": file_sha256(Path(experiment["map_table"])),
            "reference_summary_sha256": file_sha256(Path(settings["reference_summary"])),
            "runner_sha256": file_sha256(Path(__file__)),
            "oof_predictions_sha256": file_sha256(prediction_path),
        },
    }
    output_path = root / "development_benchmark_v413.json"
    atomic_json(result, output_path)
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="config/accelerated_map_assisted_v413.yaml"
    )
    args = parser.parse_args()
    benchmark(Path(args.config))


if __name__ == "__main__":
    main()
