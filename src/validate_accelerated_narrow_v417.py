"""One-time final holdout validation for accelerated N/O and E(B-V) only."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import yaml

from accelerated_posterior_v411 import (
    case_path,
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


def load_target_subset(settings: dict, rows: pd.DataFrame, parameters: list[str]):
    quantiles = list(settings["posterior_quantiles"])
    names_out = [f"{name}_{quantile}" for name in parameters for quantile in quantiles]
    values = []
    for row in rows.itertuples(index=False):
        record = json.loads(
            case_path(settings, int(row.analysis_order), int(row.row_index)).read_text(
                encoding="utf-8"
            )
        )
        if record.get("status") != "success" or record.get("valid") is not True:
            raise RuntimeError(f"Invalid final reference case {row.analysis_order}.")
        posterior = record["posterior"]
        posterior_names = list(posterior["parameter_names"])
        current = []
        for name in parameters:
            index = posterior_names.index(name)
            for quantile in quantiles:
                current.append(float(posterior[quantile][index]))
        values.append(current)
    return np.asarray(values, dtype=float), names_out


def validate(config_path: Path) -> dict:
    frozen = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_path = Path(frozen["base_settings"])
    settings = load_settings(base_path)
    benchmark_path = Path(frozen["development_benchmark"])
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    if benchmark.get("final_holdout_targets_read") is not False:
        raise RuntimeError("The predecessor no longer certifies a sealed holdout.")
    if benchmark.get("selected_candidate") != frozen["selected_candidate"]:
        raise RuntimeError("The frozen narrowed candidate differs from development selection.")
    candidate_record = next(
        item
        for item in benchmark["candidates"]
        if item["candidate"]["name"] == frozen["selected_candidate"]
    )
    parameters = list(frozen["validated_parameters"])
    for name in parameters:
        if candidate_record["metrics"]["per_parameter"][name]["passed"] is not True:
            raise RuntimeError(f"{name} did not pass the prospective development gates.")
    if frozen["explicitly_excluded_parameter"] in parameters:
        raise RuntimeError("O/H cannot enter the narrowed final validation.")
    provenance = benchmark["provenance"]
    if provenance["settings_sha256"] != file_sha256(base_path):
        raise RuntimeError("Base settings changed after the development benchmark.")
    if provenance["split_sha256"] != file_sha256(split_path(settings)):
        raise RuntimeError("The frozen split changed after development.")
    if provenance["runner_sha256"] != file_sha256(Path("src/accelerated_posterior_v412.py")):
        raise RuntimeError("The v4.1.2 development runner changed.")

    split = validate_frozen_split(base_path, settings)
    development = split[split.split == "development"].copy().reset_index(drop=True)
    holdout = split[split.split == "final_holdout"].copy().reset_index(drop=True)
    x_development, feature_names = physical_features(settings, development)
    y_development, all_output_names = load_targets(settings, development)
    x_holdout, holdout_feature_names = physical_features(settings, holdout)
    if feature_names != holdout_feature_names:
        raise RuntimeError("Development/final feature schema mismatch.")

    specifications = {
        item["name"]: item for item in settings["candidate_models"]
    }
    specification = dict(specifications[frozen["selected_candidate"]])
    if "n_estimators" in specification:
        specification["n_estimators"] = max(
            int(specification["n_estimators"]),
            int(frozen["final_validation"]["final_model_estimators"]),
        )
    model = EncodedRegressor(
        specification, int(frozen["seed"]) + 900001, int(settings["benchmark"]["workers"])
    )
    model.fit(
        x_development,
        encode_targets(y_development, len(settings["parameters"])),
        tail_weights(y_development, bool(specification.get("tail_weighted", False))),
    )
    started = time.perf_counter()
    full_prediction = decode_targets(
        model.predict(x_holdout), len(settings["parameters"])
    )
    prediction_seconds = (time.perf_counter() - started) / len(holdout)
    quantiles = list(settings["posterior_quantiles"])
    prediction_columns = []
    for name in parameters:
        start = list(settings["parameters"]).index(name) * len(quantiles)
        prediction_columns.extend(range(start, start + len(quantiles)))
    prediction = full_prediction[:, prediction_columns]

    # First and only access to final-holdout targets, restricted in memory and
    # output to N/O and E(B-V). O/H values are never indexed, extracted,
    # evaluated, or serialized (the JSON container itself holds all fields).
    truth, output_names = load_target_subset(settings, holdout, parameters)
    metric_settings = deepcopy(settings)
    metric_settings["parameters"] = parameters
    metrics = quantile_metrics(truth, prediction, holdout, metric_settings)

    scaler = StandardScaler().fit(x_development)
    pca = PCA(n_components=0.99, svd_solver="full").fit(
        scaler.transform(x_development)
    )
    embedded_development = pca.transform(scaler.transform(x_development))
    development_distances = NearestNeighbors(n_neighbors=2).fit(
        embedded_development
    ).kneighbors(embedded_development)[0][:, 1]
    threshold = float(
        np.quantile(
            development_distances,
            float(frozen["final_validation"]["ood_development_nearest_neighbor_quantile"]),
        )
    )
    embedded_holdout = pca.transform(scaler.transform(x_holdout))
    distances = NearestNeighbors(n_neighbors=1).fit(
        embedded_development
    ).kneighbors(embedded_holdout)[0][:, 0]
    ood = distances > threshold
    probability = holdout.panel.to_numpy() == "probability_sample"
    ood_fraction = float(np.mean(ood[probability]))
    gates = {
        "posterior_summary_accuracy": bool(metrics["passed"]),
        "probability_ood_fraction": ood_fraction
        <= float(frozen["final_validation"]["maximum_probability_ood_fraction"]),
        "runtime": prediction_seconds
        <= float(frozen["final_validation"]["maximum_prediction_seconds_per_galaxy"]),
    }
    passed = bool(all(gates.values()))
    root = Path(frozen["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    table = holdout[
        ["analysis_order", "row_index", "object_group_id", "panel"]
    ].copy()
    table["ood_distance"] = distances
    table["ood_flag"] = ood
    for index, name in enumerate(output_names):
        table[f"reference_{name}"] = truth[:, index]
        table[f"accelerated_{name}"] = prediction[:, index]
    prediction_path = root / "final_holdout_predictions_v417.csv.gz"
    table.to_csv(prediction_path, index=False, compression="gzip")
    model_path = root / "accelerated_narrow_v417.joblib"
    joblib.dump(
        {
            "model": model,
            "authorized_output_parameters": parameters,
            "full_model_output_names": all_output_names,
            "feature_names": feature_names,
            "scaler": scaler,
            "pca": pca,
            "ood_training_embedding": embedded_development,
            "ood_threshold": threshold,
            "settings_sha256": file_sha256(config_path),
            "split_sha256": file_sha256(split_path(settings)),
        },
        model_path,
        compress=3,
    )
    result = {
        "schema_version": 1,
        "scientific_role": frozen["scientific_role"],
        "status": "narrowed_final_holdout_evaluated_once",
        "validated_parameters": parameters,
        "excluded_parameter_never_extracted_or_evaluated_from_final_targets": "oh12",
        "final_holdout_cases": len(holdout),
        "metrics": metrics,
        "ood": {
            "pca_components": int(pca.n_components_),
            "threshold": threshold,
            "probability_ood_fraction": ood_fraction,
            "all_holdout_ood_cases": int(np.sum(ood)),
        },
        "prediction_seconds_per_galaxy": prediction_seconds,
        "gates": gates,
        "accelerated_narrow_validation_passed": passed,
        "full_catalog_authorized_parameters": parameters if passed else [],
        "full_catalog_oh12_authorized": False,
        "model_sha256": file_sha256(model_path),
        "holdout_predictions_sha256": file_sha256(prediction_path),
        "provenance": {
            "frozen_settings_sha256": file_sha256(config_path),
            "base_settings_sha256": file_sha256(base_path),
            "split_sha256": file_sha256(split_path(settings)),
            "development_benchmark_sha256": file_sha256(benchmark_path),
            "development_runner_sha256": file_sha256(Path("src/accelerated_posterior_v412.py")),
            "validator_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(result, root / "final_validation_v417.json")
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/accelerated_narrow_validation_v417.yaml")
    args = parser.parse_args()
    validate(Path(args.config))


if __name__ == "__main__":
    main()
