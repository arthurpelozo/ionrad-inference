"""Train the five-dimensional IonRad v2 emulator with fail-closed validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from provenance_v2 import verify_manifest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def spatial_cell_split(
    frame: pd.DataFrame,
    features: list[str],
    axes: dict,
    bins_per_axis: int,
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cell = np.zeros(len(frame), dtype=np.int64)
    multiplier = 1
    for name in features:
        low, high = map(float, axes[name])
        normalized = np.clip((frame[name].to_numpy(float) - low) / (high - low), 0, 1)
        bins = np.minimum((normalized * bins_per_axis).astype(int), bins_per_axis - 1)
        cell += multiplier * bins
        multiplier *= bins_per_axis
    unique_cells = np.unique(cell)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_cells)
    chosen = []
    selected_rows = 0
    required_rows = int(np.ceil(test_fraction * len(frame)))
    for value in unique_cells:
        chosen.append(value)
        selected_rows += int((cell == value).sum())
        if selected_rows >= required_rows:
            break
    test_mask = np.isin(cell, chosen)
    train_index = np.flatnonzero(~test_mask)
    test_index = np.flatnonzero(test_mask)
    if not len(train_index) or not len(test_index):
        raise ValueError("Spatial cell split produced an empty partition.")
    return train_index, test_index, cell


def metrics(y_true: np.ndarray, prediction: np.ndarray, targets: list[str]) -> dict:
    residual = y_true - prediction
    rmse = np.sqrt(np.mean(residual**2, axis=0))
    bias = np.mean(residual, axis=0)
    q95 = np.quantile(np.abs(residual), 0.95, axis=0)
    maximum = np.max(np.abs(residual), axis=0)
    return {
        name: {
            "bias_dex": float(bias[index]),
            "rmse_dex": float(rmse[index]),
            "absolute_error_q95_dex": float(q95[index]),
            "maximum_absolute_error_dex": float(maximum[index]),
        }
        for index, name in enumerate(targets)
    }


def regularized_covariance(residuals: np.ndarray) -> np.ndarray:
    covariance = np.cov(residuals, rowvar=False, ddof=1)
    covariance = (covariance + covariance.T) / 2.0
    scale = max(float(np.trace(covariance) / len(covariance)), 1e-8)
    covariance += np.eye(len(covariance)) * scale * 1e-6
    return covariance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy.yaml")
    parser.add_argument("--grid")
    parser.add_argument("--outdir")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    code_manifest_path = Path(config["paths"]["code_manifest"])
    code_ok, detail = verify_manifest(code_manifest_path)
    if not code_ok:
        raise RuntimeError(f"Code differs from the preflight freeze: {detail}")
    grid_root = Path(config["paths"]["grid_root"])
    grid_path = Path(args.grid) if args.grid else grid_root / "production_grid.csv.gz"
    outdir = Path(args.outdir) if args.outdir else Path(config["paths"]["emulator_root"])
    outdir.mkdir(parents=True, exist_ok=True)

    summary_path = grid_root / "production_grid_summary.json"
    if not grid_path.exists() or not summary_path.exists():
        raise FileNotFoundError("A complete aggregated production grid is required.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not summary.get("production_grid_authorized_for_emulator_training"):
        raise RuntimeError("Grid summary does not authorize emulator training.")
    if summary.get("grid_sha256") != sha256_file(grid_path):
        raise RuntimeError("Production grid checksum differs from its gate summary.")
    if (
        summary.get("config_sha256") != sha256_file(config_path)
        or summary.get("code_manifest_sha256") != sha256_file(code_manifest_path)
    ):
        raise RuntimeError("Grid gate provenance differs from the current frozen run.")

    frame = pd.read_csv(grid_path)
    emulator = config["emulator"]
    features = list(emulator["features"])
    targets = list(emulator["targets"])
    required = ["model_id", "role", "validation_purpose", "cloudy_converged", "input_sha256", "output_sha256"] + features + targets
    missing = [name for name in required if name not in frame]
    if missing:
        raise ValueError(f"Grid lacks required columns: {missing}")
    numeric = frame[features + targets].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("Grid contains non-finite features or targets.")
    converged = frame["cloudy_converged"].astype(str).str.lower().isin({"true", "1", "yes"})
    if not converged.all():
        raise ValueError("Grid contains non-converged rows.")
    if frame["model_id"].duplicated().any() or frame.duplicated(features).any():
        raise ValueError("Grid contains duplicate IDs or feature tuples.")
    constant = [name for name in targets if frame[name].std(ddof=1) <= 1e-10]
    if constant:
        raise ValueError(f"Constant emulator targets are forbidden: {constant}")

    training = frame[frame["role"] == "training"].reset_index(drop=True)
    validation = frame[
        (frame["role"] == "validation")
        & (frame["validation_purpose"] == "emulator_validation")
    ].reset_index(drop=True)
    recovery_pool_count = int(
        ((frame["role"] == "validation") & (frame["validation_purpose"] == "posterior_recovery")).sum()
    )
    minimum_validation = int(emulator["minimum_independent_validation_models"])
    if len(validation) < minimum_validation:
        raise ValueError(
            f"Need at least {minimum_validation} independent validation models; "
            f"found {len(validation)}."
        )

    train_index, test_index, cells = spatial_cell_split(
        training,
        features,
        config["grid"]["axes"],
        int(emulator["spatial_bins_per_axis"]),
        float(emulator["internal_test_fraction"]),
        int(emulator["seed"]),
    )
    x_train_raw = training.iloc[train_index][features].to_numpy(float)
    y_train_raw = training.iloc[train_index][targets].to_numpy(float)
    x_test_raw = training.iloc[test_index][features].to_numpy(float)
    y_test_raw = training.iloc[test_index][targets].to_numpy(float)
    x_validation_raw = validation[features].to_numpy(float)
    y_validation_raw = validation[targets].to_numpy(float)

    x_scaler = StandardScaler().fit(x_train_raw)
    y_scaler = StandardScaler().fit(y_train_raw)
    model = MLPRegressor(
        hidden_layer_sizes=tuple(int(value) for value in emulator["hidden_layers"]),
        activation="relu",
        solver="adam",
        max_iter=4000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=50,
        random_state=int(emulator["seed"]),
    )
    model.fit(x_scaler.transform(x_train_raw), y_scaler.transform(y_train_raw))

    def predict(values: np.ndarray) -> np.ndarray:
        return y_scaler.inverse_transform(model.predict(x_scaler.transform(values)))

    test_prediction = predict(x_test_raw)
    validation_prediction = predict(x_validation_raw)
    test_metrics = metrics(y_test_raw, test_prediction, targets)
    validation_metrics = metrics(y_validation_raw, validation_prediction, targets)
    residuals = y_validation_raw - validation_prediction
    covariance = regularized_covariance(residuals)

    thresholds = {name: float(value) for name, value in emulator["maximum_rmse_dex"].items()}
    threshold_results = {
        name: {
            "maximum_allowed_rmse_dex": thresholds[name],
            "measured_rmse_dex": validation_metrics[name]["rmse_dex"],
            "passed": validation_metrics[name]["rmse_dex"] <= thresholds[name],
        }
        for name in targets
    }
    validation_passed = all(value["passed"] for value in threshold_results.values())

    model_path = outdir / "emulator.joblib"
    x_scaler_path = outdir / "x_scaler.joblib"
    y_scaler_path = outdir / "y_scaler.joblib"
    joblib.dump(model, model_path)
    joblib.dump(x_scaler, x_scaler_path)
    joblib.dump(y_scaler, y_scaler_path)
    pd.DataFrame(residuals, columns=targets).assign(
        model_id=validation["model_id"].to_numpy()
    ).to_csv(outdir / "independent_residuals_dex.csv", index=False)

    artifact = {
        "artifact_schema_version": 3,
        "scientific_use_allowed": validation_passed,
        "validation_gate_passed": validation_passed,
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "code_manifest_sha256": sha256_file(code_manifest_path),
        "grid_path": str(grid_path),
        "grid_sha256": sha256_file(grid_path),
        "features": features,
        "targets": targets,
        "feature_bounds": {name: config["grid"]["axes"][name] for name in features},
        "target_units": "log10 intrinsic line/Hbeta ratio (dex)",
        "residual_covariance_units": "dex^2",
        "residual_covariance_dex2": covariance.tolist(),
        "training_models_total": int(len(training)),
        "training_models_fit": int(len(train_index)),
        "spatial_cell_holdout_models": int(len(test_index)),
        "independent_validation_models": int(len(validation)),
        "reserved_posterior_recovery_models": recovery_pool_count,
        "fit_model_ids": training.iloc[train_index]["model_id"].tolist(),
        "cell_holdout_model_ids": training.iloc[test_index]["model_id"].tolist(),
        "spatial_cell_ids": cells.tolist(),
        "cell_holdout_metrics": test_metrics,
        "independent_validation_metrics": validation_metrics,
        "independent_validation_thresholds": threshold_results,
        "hidden_layers": emulator["hidden_layers"],
        "iterations": int(model.n_iter_),
        "seed": int(emulator["seed"]),
        "artifacts": {
            "model_sha256": sha256_file(model_path),
            "x_scaler_sha256": sha256_file(x_scaler_path),
            "y_scaler_sha256": sha256_file(y_scaler_path),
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
    print(json.dumps({
        "scientific_use_allowed": validation_passed,
        "independent_validation_models": len(validation),
        "threshold_results": threshold_results,
        "outdir": str(outdir),
    }, indent=2))
    if not validation_passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
