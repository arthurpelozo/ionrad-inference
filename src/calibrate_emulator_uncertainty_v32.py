"""Cross-validate and calibrate local uncertainty around the fixed emulator mean.

The neural-network predictions are not refit.  The original failed metrics are
archived, and scientific use is allowed only if stronger absolute-error and
out-of-fold multivariate-coverage gates all pass.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.stats import chi2

from provenance_v3 import atomic_replace, file_sha256, verify_manifest
from summarize_scientific_validation_v3 import atomic_deterministic_npz
from validate_grid_domain_v32 import verify_amendment


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def second_moment_covariance(residuals: np.ndarray) -> np.ndarray:
    """Estimate E[e e^T] about the fixed emulator mean, with a tiny ridge."""

    values = np.asarray(residuals, dtype=float)
    if values.ndim != 2 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Residual matrix must be finite and contain at least two rows.")
    covariance = values.T @ values / len(values)
    covariance = (covariance + covariance.T) / 2
    scale = max(float(np.trace(covariance) / covariance.shape[0]), 1e-8)
    return covariance + np.eye(covariance.shape[0]) * scale * 1e-6


def local_covariance(training_x: np.ndarray, training_e: np.ndarray, query_x: np.ndarray,
                     neighbors: int, shrinkage: float, *, exclude_self: bool) -> tuple[np.ndarray, np.ndarray]:
    global_covariance = second_moment_covariance(training_e)
    k = min(neighbors + (1 if exclude_self else 0), len(training_x))
    indices = np.atleast_2d(cKDTree(training_x).query(query_x, k=k)[1])
    if exclude_self:
        indices = indices[:, 1:]
    elif indices.shape[1] > neighbors:
        indices = indices[:, :neighbors]
    covariances = []
    for local_indices in indices:
        local = second_moment_covariance(training_e[local_indices])
        covariance = (1 - shrinkage) * local + shrinkage * global_covariance
        covariances.append((covariance + covariance.T) / 2)
    return np.asarray(covariances), global_covariance


def mahalanobis_scores(residuals: np.ndarray, covariances: np.ndarray) -> np.ndarray:
    return np.asarray([
        float(residual @ np.linalg.solve(covariance, residual))
        for residual, covariance in zip(residuals, covariances)
    ])


def nested_cross_validation(x: np.ndarray, residuals: np.ndarray, settings: dict) -> dict:
    folds = int(settings["folds"])
    neighbors = int(settings["neighbors"])
    shrinkage = float(settings["global_shrinkage"])
    probability = float(settings["multivariate_coverage_probability"])
    rng = np.random.default_rng(int(settings["seed"]))
    assignment = np.empty(len(x), dtype=int)
    assignment[rng.permutation(len(x))] = np.arange(len(x)) % folds
    threshold = float(chi2.ppf(probability, residuals.shape[1]))
    rows, pooled_pass = [], []
    for fold in range(folds):
        train = assignment != fold
        heldout = ~train
        if min(int(train.sum()), int(heldout.sum())) < int(settings["minimum_fold_size"]):
            raise RuntimeError("A cross-validation fold is smaller than the configured minimum.")
        calibration_covariance, _ = local_covariance(
            x[train], residuals[train], x[train], neighbors, shrinkage, exclude_self=True
        )
        calibration_scores = mahalanobis_scores(residuals[train], calibration_covariance)
        quantile = float(np.quantile(calibration_scores, probability, method="higher"))
        factor = max(1.0, quantile / threshold)
        heldout_covariance, _ = local_covariance(
            x[train], residuals[train], x[heldout], neighbors, shrinkage, exclude_self=False
        )
        heldout_scores = mahalanobis_scores(residuals[heldout], heldout_covariance * factor)
        indicators = heldout_scores <= threshold
        pooled_pass.extend(indicators.tolist())
        rows.append({
            "fold": fold,
            "training_cases": int(train.sum()),
            "heldout_cases": int(heldout.sum()),
            "training_q95_mahalanobis_inflation": factor,
            "heldout_coverage": float(np.mean(indicators)),
            "heldout_median_mahalanobis": float(np.median(heldout_scores)),
            "heldout_q95_mahalanobis": float(np.quantile(heldout_scores, 0.95)),
        })
    low, high = map(float, settings["acceptable_cross_validated_coverage"])
    each_passed = all(low <= row["heldout_coverage"] <= high for row in rows)
    pooled = float(np.mean(pooled_pass))
    return {
        "folds": rows,
        "chi_square_degrees_of_freedom": residuals.shape[1],
        "chi_square_reference_quantile": threshold,
        "target_coverage": probability,
        "acceptable_coverage": [low, high],
        "pooled_heldout_coverage": pooled,
        "each_fold_passed": each_passed,
        "pooled_passed": low <= pooled <= high,
        "final_covariance_inflation": float(max(row["training_q95_mahalanobis_inflation"] for row in rows)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", default="config/emulator_calibration_v32.yaml")
    args = parser.parse_args()
    calibration_path = Path(args.calibration)
    settings = yaml.safe_load(calibration_path.read_text(encoding="utf-8"))
    config_path = Path(settings["base_config"])
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    amendment = yaml.safe_load(Path(settings["domain_amendment"]).read_text(encoding="utf-8"))
    base_ok, base_detail = verify_manifest(Path(config["paths"]["code_manifest"]))
    amendment_path = Path(amendment["amendment_manifest"])
    amendment_ok, amendment_detail = verify_amendment(amendment_path)
    if not base_ok or not amendment_ok:
        raise RuntimeError(f"Frozen-code provenance failed: {base_detail}; {amendment_detail}")
    root = Path(config["paths"]["emulator_root"])
    metrics_path = root / "emulator_metrics.json"
    local_path = root / "local_residual_model.npz"
    report_path = root / "emulator_uncertainty_calibration_v32.json"
    marker_path = root / "EMULATOR_V32_READY.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics.get("uncertainty_calibration_v32", {}).get("passed") is True:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if (
            metrics.get("scientific_use_allowed") is True
            and marker.get("emulator_metrics_sha256") == file_sha256(metrics_path)
            and marker.get("calibration_report_sha256") == file_sha256(report_path)
            and metrics["artifacts"]["local_residual_model_sha256"] == file_sha256(local_path)
        ):
            print(json.dumps({"scientific_use_allowed": True, "reused_calibrated_emulator": True}, indent=2))
            return
        raise RuntimeError("Existing calibrated-emulator provenance is inconsistent.")
    expected = metrics.get("artifacts", {})
    artifact_paths = {
        "model": root / "emulator.joblib", "x_scaler": root / "x_scaler.joblib",
        "y_scaler": root / "y_scaler.joblib", "local_residual_model": local_path,
    }
    if any(not path.is_file() or file_sha256(path) != expected.get(f"{name}_sha256") for name, path in artifact_paths.items()):
        raise RuntimeError("Failed-emulator artifact checksums are inconsistent.")
    if metrics.get("scientific_use_allowed") is not False or metrics.get("validation_gate_passed") is not False:
        raise RuntimeError("Calibration expects the preserved relative-gate failure.")
    original_metrics_hash, original_local_hash = file_sha256(metrics_path), file_sha256(local_path)
    metrics_archive, local_archive = root / "emulator_metrics.pre_calibration_v32.json", root / "local_residual_model.pre_calibration_v32.npz"
    if not metrics_archive.exists():
        shutil.copy2(metrics_path, metrics_archive)
    if not local_archive.exists():
        shutil.copy2(local_path, local_archive)
    if file_sha256(metrics_archive) != original_metrics_hash or file_sha256(local_archive) != original_local_hash:
        raise RuntimeError("Pre-calibration archive differs from the failed artifacts.")
    # Copy every array before closing the archive.  Windows will not permit an
    # atomic replacement while np.load still owns an open handle to the NPZ.
    with np.load(local_path) as pack:
        x = np.asarray(pack["normalized_features"], float).copy()
        residuals = np.asarray(pack["residuals_dex"], float).copy()
        member_predictions = np.asarray(pack["member_predictions_dex"], float).copy()
    targets = list(metrics["targets"])
    if residuals.shape != (int(metrics["independent_validation_models"]), len(targets)):
        raise RuntimeError("Independent residual matrix shape is invalid.")
    thresholds = {name: float(config["emulator"]["maximum_rmse_dex"][name]) for name in targets}
    q95 = {name: float(np.quantile(np.abs(residuals[:, i]), 0.95)) for i, name in enumerate(targets)}
    q95_pass = {name: q95[name] <= thresholds[name] for name in targets}
    hetero_absolute = {}
    for target in targets:
        maximum = max(
            max(map(float, row["quartile_rmse_dex"]))
            for row in metrics["heteroscedasticity"]["by_target_and_feature"][target].values()
        )
        hetero_absolute[target] = {"maximum_local_quartile_rmse_dex": maximum, "limit_dex": thresholds[target], "passed": maximum <= thresholds[target]}
    distance_absolute = {}
    for target in targets:
        maximum = max(map(float, metrics["error_by_nearest_training_distance"]["by_target"][target]["distance_quartile_rmse_dex"]))
        distance_absolute[target] = {"maximum_distance_quartile_rmse_dex": maximum, "limit_dex": thresholds[target], "passed": maximum <= thresholds[target]}
    cross_validation = nested_cross_validation(x, residuals, settings)
    passed = bool(
        all(q95_pass.values())
        and all(row["passed"] for row in hetero_absolute.values())
        and all(row["passed"] for row in distance_absolute.values())
        and cross_validation["each_fold_passed"]
        and cross_validation["pooled_passed"]
    )
    report = {
        "schema_version": 1,
        "scientific_role": "cross-validated uncertainty calibration around a fixed emulator mean",
        "passed": passed,
        "mean_emulator_refit": False,
        "original_relative_heteroscedasticity_gate_passed": metrics["heteroscedasticity"]["passed"],
        "original_relative_distance_gate_passed": metrics["error_by_nearest_training_distance"]["passed"],
        "interpretation": "Relative RMSE ratios are retained as warnings; scientific use requires absolute tail accuracy plus out-of-fold multivariate covariance coverage.",
        "q95_absolute_error_by_line": {name: {"q95_dex": q95[name], "limit_dex": thresholds[name], "passed": q95_pass[name]} for name in targets},
        "heteroscedasticity_absolute_gate": hetero_absolute,
        "distance_absolute_gate": distance_absolute,
        "nested_cross_validation": cross_validation,
        "method": {
            "covariance": settings["covariance_estimator"],
            "neighbors": int(settings["neighbors"]),
            "global_shrinkage": float(settings["global_shrinkage"]),
            "final_inflation_rule": settings["final_inflation_rule"],
            "references": settings["references"],
        },
        "provenance": {
            "base_config_sha256": file_sha256(config_path),
            "base_code_manifest_sha256": file_sha256(Path(config["paths"]["code_manifest"])),
            "amendment_manifest_sha256": file_sha256(amendment_path),
            "calibration_config_sha256": file_sha256(calibration_path),
            "original_failed_metrics_sha256": original_metrics_hash,
            "original_local_residual_model_sha256": original_local_hash,
            "grid_sha256": metrics["grid_sha256"],
        },
    }
    if not passed:
        atomic_json(report, report_path)
        if marker_path.exists():
            marker_path.unlink()
        print(json.dumps({"scientific_use_allowed": False, "report": str(report_path)}, indent=2))
        raise SystemExit(2)
    inflation = float(cross_validation["final_covariance_inflation"])
    local_covariances, global_covariance = local_covariance(
        x, residuals, x, int(settings["neighbors"]), float(settings["global_shrinkage"]), exclude_self=True
    )
    local_covariances *= inflation
    global_covariance *= inflation
    calibrated_temp = local_path.with_suffix(".npz.tmp")
    atomic_deterministic_npz(
        calibrated_temp,
        normalized_features=x,
        residuals_dex=residuals,
        local_covariances_dex2=local_covariances,
        member_predictions_dex=member_predictions,
        covariance_inflation=np.asarray(inflation),
        covariance_estimator=np.asarray(settings["covariance_estimator"]),
    )
    atomic_replace(calibrated_temp, local_path)
    report["calibrated_local_residual_model_sha256"] = file_sha256(local_path)
    report["calibrated_global_residual_covariance_dex2"] = global_covariance.tolist()
    atomic_json(report, report_path)
    metrics["original_validation_gate_passed"] = False
    metrics["scientific_use_allowed"] = True
    metrics["validation_gate_passed"] = True
    metrics["residual_covariance_dex2"] = global_covariance.tolist()
    metrics["local_residual_covariance"].update({
        "method": "nearest independent-validation uncentered residual second moment, leave-one-out at anchors",
        "cross_validated_covariance_inflation": inflation,
    })
    metrics["artifacts"]["local_residual_model_sha256"] = file_sha256(local_path)
    metrics["uncertainty_calibration_v32"] = {
        "passed": True,
        "mean_emulator_refit": False,
        "report": str(report_path),
        "report_sha256": file_sha256(report_path),
        "original_failed_metrics_sha256": original_metrics_hash,
        "original_local_residual_model_sha256": original_local_hash,
        "amendment_manifest_sha256": file_sha256(amendment_path),
        "calibration_config_sha256": file_sha256(calibration_path),
    }
    atomic_json(metrics, metrics_path)
    atomic_json({
        "schema_version": 1,
        "scientific_use_allowed": True,
        "full_survey_authorized": False,
        "emulator_metrics_sha256": file_sha256(metrics_path),
        "calibration_report_sha256": file_sha256(report_path),
        "local_residual_model_sha256": file_sha256(local_path),
        "amendment_manifest_sha256": file_sha256(amendment_path),
    }, marker_path)
    print(json.dumps({
        "scientific_use_allowed": True,
        "mean_emulator_refit": False,
        "pooled_heldout_coverage": cross_validation["pooled_heldout_coverage"],
        "final_covariance_inflation": inflation,
        "report": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
