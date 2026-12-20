"""Second-generation accelerated posterior surrogate, with the v4.1.1 holdout sealed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from accelerated_posterior_v411 import (
    build_features,
    build_split,
    load_settings,
    load_targets,
    manifest_path,
    quantile_metrics,
    split_path,
    validate_frozen_split,
)
from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


def physical_features(settings: dict, rows: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    inherited, names = build_features(settings, rows)
    lines = [
        "Ha", "Hb", "Hg", "Hd", "OIII5007", "OIII4363", "NII6584",
        "OII3726", "OII3729", "SII6717", "SII6731", "OI6300",
        "HeI5876", "ArIII7135", "NeIII3869",
    ]
    columns = ["source_row"] + [item for line in lines for item in (f"{line}_flux", f"{line}_err")]
    observations = pd.read_csv(Path(settings["observation_table"]), usecols=columns)
    selected = observations.iloc[rows.row_index.astype(int).to_numpy()].reset_index(drop=True)
    flux = {name: selected[f"{name}_flux"].to_numpy(float) for name in lines}

    def signed_log(numerator, denominator):
        ratio = numerator / np.maximum(np.abs(denominator), 1e-8)
        return np.sign(ratio) * np.log10(1.0 + np.abs(ratio))

    o2 = flux["OII3726"] + flux["OII3729"]
    s2 = flux["SII6717"] + flux["SII6731"]
    r23 = o2 + 1.33 * flux["OIII5007"]
    derived = {
        "phys_log_HaHb": signed_log(flux["Ha"], flux["Hb"]),
        "phys_balmer_ebv_proxy": np.clip(
            2.5 / 1.27 * np.log10(np.clip(flux["Ha"] / np.maximum(flux["Hb"], 1e-8) / 2.86, 1e-4, 1e4)),
            -0.5,
            2.0,
        ),
        "phys_log_N2Ha": signed_log(flux["NII6584"], flux["Ha"]),
        "phys_log_O3Hb": signed_log(flux["OIII5007"], flux["Hb"]),
        "phys_O3N2": signed_log(flux["OIII5007"], flux["Hb"])
        - signed_log(flux["NII6584"], flux["Ha"]),
        "phys_log_R23": signed_log(r23, flux["Hb"]),
        "phys_log_O32": signed_log(flux["OIII5007"], o2),
        "phys_log_N2O2": signed_log(flux["NII6584"], o2),
        "phys_log_N2S2": signed_log(flux["NII6584"], s2),
        "phys_log_S2Ha": signed_log(s2, flux["Ha"]),
        "phys_log_S2doublet": signed_log(flux["SII6717"], flux["SII6731"]),
        "phys_log_O3auroral": signed_log(flux["OIII4363"], flux["OIII5007"]),
        "phys_log_Ne3O2": signed_log(flux["NeIII3869"], o2),
        "phys_log_He1Hb": signed_log(flux["HeI5876"], flux["Hb"]),
        "phys_log_Ar3Hb": signed_log(flux["ArIII7135"], flux["Hb"]),
    }
    added = np.column_stack([derived[name] for name in derived]).astype(np.float32)
    added = np.nan_to_num(added, nan=0.0, posinf=10.0, neginf=-10.0)
    return np.column_stack((inherited, added)), [*names, *derived.keys()]


def encode_targets(values: np.ndarray, parameters: int = 3) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(len(values), parameters, 5)
    floor = 1e-5
    encoded = np.empty_like(values)
    encoded[:, :, 0] = values[:, :, 2]
    encoded[:, :, 1] = np.log(np.maximum(values[:, :, 2] - values[:, :, 1], floor))
    encoded[:, :, 2] = np.log(np.maximum(values[:, :, 3] - values[:, :, 2], floor))
    encoded[:, :, 3] = np.log(np.maximum(values[:, :, 1] - values[:, :, 0], floor))
    encoded[:, :, 4] = np.log(np.maximum(values[:, :, 4] - values[:, :, 3], floor))
    return encoded.reshape(len(values), -1)


def decode_targets(values: np.ndarray, parameters: int = 3) -> np.ndarray:
    values = np.asarray(values, dtype=float).reshape(len(values), parameters, 5)
    decoded = np.empty_like(values)
    median = values[:, :, 0]
    q16 = median - np.exp(np.clip(values[:, :, 1], -20.0, 5.0))
    q84 = median + np.exp(np.clip(values[:, :, 2], -20.0, 5.0))
    decoded[:, :, 0] = q16 - np.exp(np.clip(values[:, :, 3], -20.0, 5.0))
    decoded[:, :, 1] = q16
    decoded[:, :, 2] = median
    decoded[:, :, 3] = q84
    decoded[:, :, 4] = q84 + np.exp(np.clip(values[:, :, 4], -20.0, 5.0))
    return decoded.reshape(len(values), -1)


def tail_weights(raw_targets: np.ndarray, enabled: bool) -> np.ndarray | None:
    if not enabled:
        return None
    medians = raw_targets.reshape(len(raw_targets), 3, 5)[:, :, 2]
    weights = np.ones(len(raw_targets), dtype=float)
    for column in range(medians.shape[1]):
        order = np.argsort(np.argsort(medians[:, column]))
        rank = (order + 0.5) / len(order)
        weights = np.maximum(weights, 1.0 + 4.0 * (2.0 * np.abs(rank - 0.5)) ** 4)
    return weights / np.mean(weights)


class EncodedRegressor:
    def __init__(self, specification: dict, seed: int, workers: int):
        self.specification = specification
        self.seed = seed
        self.workers = workers
        self.models = []
        self.x_scaler = None
        self.y_scaler = None

    def fit(self, x, y, sample_weight=None):
        spec = self.specification
        family = spec["family"]
        if family in ("extra_trees", "random_forest"):
            common = dict(
                n_estimators=int(spec["n_estimators"]),
                min_samples_leaf=int(spec["min_samples_leaf"]),
                max_features=float(spec["max_features"]),
                random_state=self.seed,
                n_jobs=self.workers,
            )
            cls = ExtraTreesRegressor if family == "extra_trees" else RandomForestRegressor
            model = cls(bootstrap=family == "random_forest", **common)
            model.fit(x, y, sample_weight=sample_weight)
            self.models = [model]
        elif family in ("hist_gradient", "gradient_boosting"):
            self.models = []
            for column in range(y.shape[1]):
                if family == "hist_gradient":
                    model = HistGradientBoostingRegressor(
                        max_iter=int(spec["max_iter"]),
                        learning_rate=float(spec["learning_rate"]),
                        max_leaf_nodes=int(spec["max_leaf_nodes"]),
                        min_samples_leaf=int(spec["min_samples_leaf"]),
                        l2_regularization=float(spec["l2_regularization"]),
                        random_state=self.seed + column,
                    )
                else:
                    model = GradientBoostingRegressor(
                        n_estimators=int(spec["n_estimators"]),
                        learning_rate=float(spec["learning_rate"]),
                        max_depth=int(spec["max_depth"]),
                        loss=str(spec["loss"]),
                        random_state=self.seed + column,
                    )
                model.fit(x, y[:, column], sample_weight=sample_weight)
                self.models.append(model)
        elif family == "mlp":
            self.x_scaler = StandardScaler().fit(x)
            self.y_scaler = StandardScaler().fit(y)
            model = MLPRegressor(
                hidden_layer_sizes=tuple(spec["hidden_layer_sizes"]),
                alpha=float(spec["alpha"]),
                learning_rate_init=float(spec["learning_rate_init"]),
                max_iter=int(spec["max_iter"]),
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=60,
                random_state=self.seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(self.x_scaler.transform(x), self.y_scaler.transform(y))
            self.models = [model]
        else:
            raise ValueError(f"Unknown v4.1.2 family {family!r}.")
        return self

    def predict(self, x):
        family = self.specification["family"]
        if family in ("extra_trees", "random_forest"):
            return self.models[0].predict(x)
        if family in ("hist_gradient", "gradient_boosting"):
            return np.column_stack([model.predict(x) for model in self.models])
        prediction = self.models[0].predict(self.x_scaler.transform(x))
        return self.y_scaler.inverse_transform(prediction)


def benchmark(settings_path: Path) -> dict:
    settings = load_settings(settings_path)
    split = validate_frozen_split(settings_path, settings)
    development = split[split.split == "development"].copy().reset_index(drop=True)
    x, feature_names = physical_features(settings, development)
    raw, output_names = load_targets(settings, development)
    encoded = encode_targets(raw, len(settings["parameters"]))
    results, predictions = [], {}
    for candidate_index, spec in enumerate(settings["candidate_models"]):
        prediction = np.full_like(raw, np.nan)
        elapsed = 0.0
        for fold in range(int(settings["split"]["development_folds"])):
            train = development.fold.to_numpy() != fold
            test = ~train
            model = EncodedRegressor(
                spec,
                int(settings["seed"]) + candidate_index * 1009 + fold,
                int(settings["benchmark"]["workers"]),
            )
            model.fit(
                x[train],
                encoded[train],
                tail_weights(raw[train], bool(spec.get("tail_weighted", False))),
            )
            started = time.perf_counter()
            prediction[test] = decode_targets(
                model.predict(x[test]), len(settings["parameters"])
            )
            elapsed += time.perf_counter() - started
        metrics = quantile_metrics(raw, prediction, development, settings)
        seconds = elapsed / len(development)
        passed = bool(
            metrics["passed"]
            and seconds <= float(settings["gates"]["maximum_prediction_seconds_per_galaxy"])
        )
        results.append(
            {
                "candidate": spec,
                "metrics": metrics,
                "prediction_seconds_per_galaxy": seconds,
                "runtime_passed": seconds
                <= float(settings["gates"]["maximum_prediction_seconds_per_galaxy"]),
                "passed": passed,
            }
        )
        predictions[spec["name"]] = prediction
    selected = min(results, key=lambda value: value["metrics"]["normalized_error_score"])
    selected_prediction = predictions[selected["candidate"]["name"]]
    table = development[["analysis_order", "row_index", "object_group_id", "panel", "fold"]].copy()
    for index, name in enumerate(output_names):
        table[f"reference_{name}"] = raw[:, index]
        table[f"accelerated_{name}"] = selected_prediction[:, index]
    root = Path(settings["output_root"])
    output_table = root / "development_oof_predictions_v412.csv.gz"
    table.to_csv(output_table, index=False, compression="gzip")
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "development_benchmark_complete_final_holdout_untouched",
        "development_cases": len(development),
        "features": len(feature_names),
        "outputs": output_names,
        "candidates": results,
        "selected_candidate": selected["candidate"]["name"],
        "development_gate_passed": bool(selected["passed"]),
        "final_holdout_targets_read": False,
        "feature_names": feature_names,
        "oof_predictions_sha256": file_sha256(output_table),
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "split_sha256": file_sha256(split_path(settings)),
            "reference_summary_sha256": file_sha256(Path(settings["reference_summary"])),
            "runner_sha256": file_sha256(Path(__file__)),
            "v411_helpers_sha256": file_sha256(Path("src/accelerated_posterior_v411.py")),
            "predecessor_result_sha256": file_sha256(Path(settings["predecessor_development_result"])),
        },
    }
    atomic_json(result, root / "development_benchmark_v412.json")
    print(json.dumps(result, indent=2))
    return result


def validate(settings_path: Path) -> dict:
    settings = load_settings(settings_path)
    split = validate_frozen_split(settings_path, settings)
    root = Path(settings["output_root"])
    benchmark_path = root / "development_benchmark_v412.json"
    report = json.loads(benchmark_path.read_text(encoding="utf-8"))
    if report.get("development_gate_passed") is not True:
        raise RuntimeError("The v4.1.2 development gate did not authorize holdout access.")
    provenance = report["provenance"]
    if provenance.get("runner_sha256") != file_sha256(Path(__file__)):
        raise RuntimeError("The v4.1.2 runner changed after model selection.")
    if provenance.get("v411_helpers_sha256") != file_sha256(Path("src/accelerated_posterior_v411.py")):
        raise RuntimeError("The frozen feature/metric helpers changed after model selection.")
    development = split[split.split == "development"].copy().reset_index(drop=True)
    holdout = split[split.split == "final_holdout"].copy().reset_index(drop=True)
    x_dev, feature_names = physical_features(settings, development)
    y_dev, output_names = load_targets(settings, development)
    x_holdout, holdout_names = physical_features(settings, holdout)
    if feature_names != holdout_names:
        raise RuntimeError("Feature mismatch between development and holdout.")
    by_name = {value["name"]: value for value in settings["candidate_models"]}
    spec = dict(by_name[report["selected_candidate"]])
    if "n_estimators" in spec:
        spec["n_estimators"] = max(
            int(spec["n_estimators"]), int(settings["benchmark"]["final_model_estimators"])
        )
    model = EncodedRegressor(
        spec, int(settings["seed"]) + 900001, int(settings["benchmark"]["workers"])
    )
    model.fit(
        x_dev,
        encode_targets(y_dev, len(settings["parameters"])),
        tail_weights(y_dev, bool(spec.get("tail_weighted", False))),
    )
    started = time.perf_counter()
    prediction = decode_targets(model.predict(x_holdout), len(settings["parameters"]))
    seconds = (time.perf_counter() - started) / len(holdout)
    # This is the first and only read of final-holdout posterior targets.
    y_holdout, final_names = load_targets(settings, holdout)
    if output_names != final_names:
        raise RuntimeError("Posterior-output mismatch between development and holdout.")
    metrics = quantile_metrics(y_holdout, prediction, holdout, settings)
    scaler = StandardScaler().fit(x_dev)
    pca = PCA(n_components=0.99, svd_solver="full").fit(scaler.transform(x_dev))
    embedded_dev = pca.transform(scaler.transform(x_dev))
    development_distances = NearestNeighbors(n_neighbors=2).fit(embedded_dev).kneighbors(embedded_dev)[0][:, 1]
    threshold = float(np.quantile(development_distances, float(settings["gates"]["ood_development_nearest_neighbor_quantile"])))
    embedded_holdout = pca.transform(scaler.transform(x_holdout))
    distances = NearestNeighbors(n_neighbors=1).fit(embedded_dev).kneighbors(embedded_holdout)[0][:, 0]
    ood = distances > threshold
    probability = holdout.panel.to_numpy() == "probability_sample"
    ood_fraction = float(np.mean(ood[probability]))
    gates = {
        "posterior_summary_accuracy": bool(metrics["passed"]),
        "probability_ood_fraction": ood_fraction <= float(settings["gates"]["maximum_final_probability_ood_fraction"]),
        "runtime": seconds <= float(settings["gates"]["maximum_prediction_seconds_per_galaxy"]),
    }
    passed = bool(all(gates.values()))
    table = holdout[["analysis_order", "row_index", "object_group_id", "panel"]].copy()
    table["ood_distance"] = distances
    table["ood_flag"] = ood
    for index, name in enumerate(output_names):
        table[f"reference_{name}"] = y_holdout[:, index]
        table[f"accelerated_{name}"] = prediction[:, index]
    output_table = root / "final_holdout_predictions_v412.csv.gz"
    table.to_csv(output_table, index=False, compression="gzip")
    model_path = root / "accelerated_posterior_v412.joblib"
    joblib.dump(
        {
            "model": model,
            "feature_names": feature_names,
            "output_names": output_names,
            "scaler": scaler,
            "pca": pca,
            "ood_training_embedding": embedded_dev,
            "ood_threshold": threshold,
            "settings_sha256": file_sha256(settings_path),
            "split_sha256": file_sha256(split_path(settings)),
        },
        model_path,
        compress=3,
    )
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "final_holdout_evaluated_once",
        "selected_candidate": spec,
        "final_holdout_cases": len(holdout),
        "metrics": metrics,
        "ood": {
            "pca_components": int(pca.n_components_),
            "threshold": threshold,
            "probability_ood_fraction": ood_fraction,
            "all_holdout_ood_cases": int(np.sum(ood)),
        },
        "prediction_seconds_per_galaxy": seconds,
        "gates": gates,
        "accelerated_method_validation_passed": passed,
        "full_catalog_authorized_for_frozen_v410_scope": passed,
        "model_sha256": file_sha256(model_path),
        "holdout_predictions_sha256": file_sha256(output_table),
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "split_sha256": file_sha256(split_path(settings)),
            "benchmark_sha256": file_sha256(benchmark_path),
            "runner_sha256": file_sha256(Path(__file__)),
            "v411_helpers_sha256": file_sha256(Path("src/accelerated_posterior_v411.py")),
        },
    }
    atomic_json(result, root / "final_validation_v412.json")
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "benchmark", "validate"))
    parser.add_argument("--config", default="config/accelerated_validation_v412.yaml")
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "prepare":
        build_split(path)
    elif args.action == "benchmark":
        benchmark(path)
    else:
        validate(path)


if __name__ == "__main__":
    main()

