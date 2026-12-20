"""Train an ensemble IonRad v3 emulator with independent and local-error gates."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from scipy.spatial import cKDTree
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from production_grid_v3 import sha256_file
from provenance_v3 import file_sha256, verify_manifest


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def reusable_emulator(outdir: Path, config_hash: str, code_hash: str, grid_hash: str) -> tuple[bool, dict | None]:
    """Return an existing emulator only when all frozen provenance still matches."""

    metrics_path = outdir / "emulator_metrics.json"
    if not metrics_path.exists():
        return False, None
    try:
        metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False, None
    provenance_ok = bool(
        metadata.get("artifact_schema_version") == 4
        and metadata.get("config_sha256") == config_hash
        and metadata.get("code_manifest_sha256") == code_hash
        and metadata.get("grid_sha256") == grid_hash
    )
    if not provenance_ok:
        return False, metadata
    paths = {
        "model": outdir / "emulator.joblib",
        "x_scaler": outdir / "x_scaler.joblib",
        "y_scaler": outdir / "y_scaler.joblib",
        "local_residual_model": outdir / "local_residual_model.npz",
    }
    expected = metadata.get("artifacts", {})
    artifacts_ok = all(
        path.exists() and sha256_file(path) == expected.get(f"{name}_sha256")
        for name, path in paths.items()
    )
    return bool(artifacts_ok and metadata.get("scientific_use_allowed") is True), metadata


def spatial_cell_split(frame, features, axes, bins_per_axis, test_fraction, seed):
    cell = np.zeros(len(frame), dtype=np.int64)
    multiplier = 1
    for name in features:
        low, high = map(float, axes[name])
        normalized = np.clip((frame[name].to_numpy(float) - low) / (high - low), 0, 1)
        bins = np.minimum((normalized * bins_per_axis).astype(int), bins_per_axis - 1)
        cell += multiplier * bins
        multiplier *= bins_per_axis
    unique = np.unique(cell)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    chosen, count = [], 0
    for value in unique:
        chosen.append(value)
        count += int((cell == value).sum())
        if count >= int(np.ceil(test_fraction * len(frame))):
            break
    mask = np.isin(cell, chosen)
    if mask.all() or (~mask).all():
        raise RuntimeError("Spatial cell split produced an empty partition.")
    return np.flatnonzero(~mask), np.flatnonzero(mask), cell


def metrics(y_true, prediction, targets):
    residual = y_true - prediction
    return {
        name: {
            "bias_dex": float(np.mean(residual[:, index])),
            "rmse_dex": float(np.sqrt(np.mean(residual[:, index] ** 2))),
            "absolute_error_q95_dex": float(np.quantile(np.abs(residual[:, index]), 0.95)),
            "maximum_absolute_error_dex": float(np.max(np.abs(residual[:, index]))),
        }
        for index, name in enumerate(targets)
    }


def regularized_covariance(residuals):
    covariance = np.atleast_2d(np.cov(residuals, rowvar=False, ddof=1))
    covariance = (covariance + covariance.T) / 2
    scale = max(float(np.trace(covariance) / len(covariance)), 1e-8)
    return covariance + np.eye(len(covariance)) * scale * 1e-6


def heteroscedasticity(residuals, normalized_features, features, targets):
    """Measure RMSE variation across feature quartiles on independent models."""
    detail, maximum = {}, 1.0
    for target_index, target in enumerate(targets):
        target_detail = {}
        for feature_index, feature in enumerate(features):
            values = normalized_features[:, feature_index]
            edges = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
            rmses = []
            for low, high in zip(edges[:-1], edges[1:]):
                mask = (values >= low) & (values <= high if high == edges[-1] else values < high)
                rmses.append(float(np.sqrt(np.mean(residuals[mask, target_index] ** 2))))
            positive = [value for value in rmses if value > 1e-8]
            ratio = max(positive) / min(positive) if positive else 1.0
            maximum = max(maximum, ratio)
            target_detail[feature] = {"quartile_rmse_dex": rmses, "maximum_to_minimum_ratio": ratio}
        detail[target] = target_detail
    return {"maximum_rmse_ratio": float(maximum), "by_target_and_feature": detail}


def error_by_training_distance(residuals, validation_scaled, training_scaled, targets):
    """Test whether emulator error increases in sparsely sampled regions."""

    tree = cKDTree(training_scaled)
    distance = tree.query(validation_scaled, k=1)[0]
    edges = np.quantile(distance, [0.0, 0.25, 0.5, 0.75, 1.0])
    detail, maximum_ratio = {}, 1.0
    for index, target in enumerate(targets):
        values = []
        for bin_index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            mask = (distance >= low) & (
                distance <= high if bin_index == len(edges) - 2 else distance < high
            )
            values.append(
                float(np.sqrt(np.mean(residuals[mask, index] ** 2)))
                if mask.any()
                else None
            )
        finite = [value for value in values if value is not None]
        near = max(finite[0], 1e-8) if finite else 1e-8
        ratio = finite[-1] / near if finite else np.inf
        maximum_ratio = max(maximum_ratio, ratio)
        detail[target] = {
            "distance_quartile_rmse_dex": values,
            "far_to_near_rmse_ratio": float(ratio),
        }
    return {
        "distance_quantiles": np.quantile(
            distance, [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
        ).tolist(),
        "maximum_far_to_near_rmse_ratio": float(maximum_ratio),
        "by_target": detail,
        "validation_distance": distance,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--grid")
    parser.add_argument("--outdir")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    code_path = Path(config["paths"]["code_manifest"])
    ok, detail = verify_manifest(code_path)
    if not ok:
        raise RuntimeError(f"Code differs from preflight freeze: {detail}")
    grid_root = Path(config["paths"]["grid_root"])
    grid_path = Path(args.grid) if args.grid else grid_root / "production_grid.csv.gz"
    summary_path = grid_root / "production_grid_summary.json"
    outdir = Path(args.outdir) if args.outdir else Path(config["paths"]["emulator_root"])
    outdir.mkdir(parents=True, exist_ok=True)
    if not grid_path.exists() or not summary_path.exists():
        raise FileNotFoundError("A complete production grid is required.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not summary.get("production_grid_authorized_for_emulator_training"):
        raise RuntimeError("The observable-domain grid gate has not authorized training.")
    if summary.get("grid_sha256") != sha256_file(grid_path):
        raise RuntimeError("Grid checksum differs from its gate summary.")
    if summary.get("config_sha256") != sha256_file(config_path) or summary.get("code_manifest_sha256") != file_sha256(code_path):
        raise RuntimeError("Grid provenance differs from the frozen run.")

    config_hash = sha256_file(config_path)
    code_hash = file_sha256(code_path)
    grid_hash = sha256_file(grid_path)
    reusable, previous_metadata = reusable_emulator(outdir, config_hash, code_hash, grid_hash)
    if reusable:
        print(json.dumps({"scientific_use_allowed": True, "reused_exact_frozen_emulator": True}, indent=2))
        return
    if previous_metadata is not None and (
        previous_metadata.get("config_sha256") == config_hash
        and previous_metadata.get("code_manifest_sha256") == code_hash
        and previous_metadata.get("grid_sha256") == grid_hash
        and previous_metadata.get("scientific_use_allowed") is False
    ):
        raise RuntimeError(
            "The emulator already failed under this exact frozen design; revise the design under a new code freeze instead of rerolling training."
        )

    frame = pd.read_csv(grid_path)
    settings = config["emulator"]
    features, targets = list(settings["features"]), list(settings["targets"])
    required = ["model_id", "role", "validation_purpose", "cloudy_converged"] + features + targets
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Grid lacks columns: {missing}")
    if not np.isfinite(frame[features + targets].to_numpy(float)).all():
        raise ValueError("Grid contains non-finite emulator data.")
    if frame.model_id.duplicated().any() or frame.duplicated(features).any():
        raise ValueError("Grid contains duplicate identifiers or emulator feature tuples.")
    training = frame[frame.role == "training"].reset_index(drop=True)
    validation = frame[(frame.role == "validation") & (frame.validation_purpose == "emulator_validation")].reset_index(drop=True)
    if len(validation) < int(settings["minimum_independent_validation_models"]):
        raise ValueError("Independent validation set is too small.")
    train_index, test_index, cells = spatial_cell_split(
        training,
        features,
        config["grid"]["axes"],
        int(settings["spatial_bins_per_axis"]),
        float(settings["internal_test_fraction"]),
        int(settings["seed"]),
    )
    x_train, y_train = training.iloc[train_index][features].to_numpy(float), training.iloc[train_index][targets].to_numpy(float)
    x_test, y_test = training.iloc[test_index][features].to_numpy(float), training.iloc[test_index][targets].to_numpy(float)
    x_validation, y_validation = validation[features].to_numpy(float), validation[targets].to_numpy(float)
    x_scaler, y_scaler = StandardScaler().fit(x_train), StandardScaler().fit(y_train)
    x_fit, y_fit = x_scaler.transform(x_train), y_scaler.transform(y_train)
    models = []
    for member in range(int(settings["ensemble_members"])):
        model = MLPRegressor(
            hidden_layer_sizes=tuple(map(int, settings["hidden_layers"])),
            activation="relu",
            solver="adam",
            max_iter=4000,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=60,
            random_state=int(settings["seed"]) + member,
        )
        model.fit(x_fit, y_fit)
        models.append(model)

    def predict(values):
        member_predictions = np.stack(
            [y_scaler.inverse_transform(model.predict(x_scaler.transform(values))) for model in models]
        )
        return member_predictions.mean(axis=0), member_predictions

    test_prediction, _ = predict(x_test)
    validation_prediction, validation_members = predict(x_validation)
    residuals = y_validation - validation_prediction
    global_covariance = regularized_covariance(residuals)
    validation_scaled = x_scaler.transform(x_validation)
    training_scaled = x_scaler.transform(x_train)
    hetero = heteroscedasticity(residuals, validation_scaled, features, targets)
    distance_error = error_by_training_distance(
        residuals, validation_scaled, training_scaled, targets
    )
    validation_metrics = metrics(y_validation, validation_prediction, targets)
    thresholds = {name: float(value) for name, value in settings["maximum_rmse_dex"].items()}
    threshold_results = {
        name: {
            "measured_rmse_dex": validation_metrics[name]["rmse_dex"],
            "maximum_allowed_rmse_dex": thresholds[name],
            "passed": validation_metrics[name]["rmse_dex"] <= thresholds[name],
        }
        for name in targets
    }
    hetero_threshold = float(settings["heteroscedasticity_maximum_rmse_ratio"])
    # Heteroscedasticity is handled in the likelihood by k-nearest-neighbour
    # local residual covariance; this diagnostic ensures it is not pathological.
    hetero_passed = hetero["maximum_rmse_ratio"] <= hetero_threshold
    distance_threshold = float(settings["maximum_far_to_near_rmse_ratio"])
    distance_passed = (
        distance_error["maximum_far_to_near_rmse_ratio"] <= distance_threshold
    )
    passed = (
        all(value["passed"] for value in threshold_results.values())
        and hetero_passed
        and distance_passed
    )

    model_path, x_path, y_path = outdir / "emulator.joblib", outdir / "x_scaler.joblib", outdir / "y_scaler.joblib"
    joblib.dump(models, model_path)
    joblib.dump(x_scaler, x_path)
    joblib.dump(y_scaler, y_path)
    local_path = outdir / "local_residual_model.npz"
    neighbor_count = min(int(settings["local_covariance_neighbors"]), len(residuals))
    local_tree = cKDTree(validation_scaled)
    neighbor_indices = np.atleast_2d(local_tree.query(validation_scaled, k=neighbor_count)[1])
    local_covariances = np.stack(
        [regularized_covariance(residuals[indices]) for indices in neighbor_indices]
    )
    np.savez_compressed(
        local_path,
        normalized_features=validation_scaled,
        residuals_dex=residuals,
        local_covariances_dex2=local_covariances,
        member_predictions_dex=validation_members,
    )
    pd.DataFrame(residuals, columns=targets).assign(
        model_id=validation.model_id.to_numpy(),
        nearest_training_distance=distance_error.pop("validation_distance"),
    ).to_csv(outdir / "independent_residuals_dex.csv", index=False)
    artifact = {
        "artifact_schema_version": 4,
        "scientific_use_allowed": passed,
        "validation_gate_passed": passed,
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": file_sha256(code_path),
        "grid_path": str(grid_path),
        "grid_sha256": sha256_file(grid_path),
        "features": features,
        "source_feature_interpretation": "latent BPASS generator coordinates; not catalog stellar-age or stellar-metallicity measurements",
        "source_hardness_table_sha256": config["checksums"]["source_hardness_table_sha256"],
        "targets": targets,
        "feature_bounds": {name: config["grid"]["axes"][name] for name in features},
        "target_units": "log10 intrinsic line/Hbeta ratio (dex)",
        "residual_covariance_units": "dex^2",
        "residual_covariance_dex2": global_covariance.tolist(),
        "local_residual_covariance": {
            "method": "k-nearest independent-validation residual covariance",
            "neighbors": neighbor_count,
            "global_shrinkage": float(settings["local_covariance_global_shrinkage"]),
        },
        "training_models_total": len(training),
        "training_models_fit": len(train_index),
        "spatial_cell_holdout_models": len(test_index),
        "independent_validation_models": len(validation),
        "reserved_posterior_recovery_models": int(((frame.role == "validation") & (frame.validation_purpose == "posterior_recovery")).sum()),
        "fit_model_ids": training.iloc[train_index].model_id.tolist(),
        "cell_holdout_model_ids": training.iloc[test_index].model_id.tolist(),
        "spatial_cell_ids": cells.tolist(),
        "cell_holdout_metrics": metrics(y_test, test_prediction, targets),
        "independent_validation_metrics": validation_metrics,
        "independent_validation_thresholds": threshold_results,
        "heteroscedasticity": {**hetero, "maximum_allowed_ratio": hetero_threshold, "passed": hetero_passed},
        "error_by_nearest_training_distance": {
            **distance_error,
            "maximum_allowed_far_to_near_rmse_ratio": distance_threshold,
            "passed": distance_passed,
            "adaptive_augmentation_required_on_failure": bool(
                settings.get("adaptive_augmentation_required_on_distance_failure", True)
            ),
        },
        "hidden_layers": settings["hidden_layers"],
        "ensemble_members": len(models),
        "iterations_by_member": [int(model.n_iter_) for model in models],
        "seed": int(settings["seed"]),
        "artifacts": {
            "model_sha256": sha256_file(model_path),
            "x_scaler_sha256": sha256_file(x_path),
            "y_scaler_sha256": sha256_file(y_path),
            "local_residual_model_sha256": sha256_file(local_path),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    atomic_json(artifact, outdir / "emulator_metrics.json")
    print(json.dumps({"scientific_use_allowed": passed, "thresholds": threshold_results, "heteroscedasticity_passed": hetero_passed, "training_distance_passed": distance_passed}, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
