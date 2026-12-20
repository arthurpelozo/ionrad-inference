"""Prospective v4.1.1 posterior-summary distillation and validation.

The 1000 high-fidelity v4.1.0 posteriors are split deterministically into an
800-object development set and a 200-object final holdout before training.
Benchmarking never reads holdout posterior targets.  Only a development-pass
candidate may be evaluated once on the final holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import yaml

from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


LINE_NAMES = [
    "Ha", "Hb", "Hg", "Hd", "OIII5007", "OIII4363", "NII6584",
    "OII3726", "OII3729", "SII6717", "SII6731", "OI6300",
    "HeI5876", "ArIII7135", "NeIII3869",
]


def stable_hash(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest().upper()


def load_settings(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    summary = json.loads(Path(value["reference_summary"]).read_text(encoding="utf-8"))
    if summary.get("reference_stage_passed") is not True:
        raise RuntimeError("The v4.1.0 reference stage has not passed.")
    if summary.get("cases") != 1000 or summary.get("valid") != 1000:
        raise RuntimeError("The frozen reference stage is not 1000/1000 valid.")
    if list(value["parameters"]) != ["oh12", "logNO", "ebv"]:
        raise RuntimeError("The accelerated scope must match the frozen v4.1.0 scope.")
    return value


def split_path(settings: dict) -> Path:
    return Path(settings["output_root"]) / "split_v411.csv"


def manifest_path(settings: dict) -> Path:
    return Path(settings["output_root"]) / "split_manifest_v411.json"


def build_split(settings_path: Path) -> dict:
    settings = load_settings(settings_path)
    rows_path = Path(settings["stage_rows"])
    rows = pd.read_csv(rows_path).sort_values("analysis_order").reset_index(drop=True)
    if len(rows) != 1000 or rows.object_group_id.duplicated().any():
        raise RuntimeError("The reference design is not the frozen unique 1000-object panel.")
    split = settings["split"]
    holdout_counts = {
        "probability_sample": int(split["final_probability_cases"]),
        "certainty_stress": int(split["final_stress_cases"]),
    }
    parts = []
    for panel, block in rows.groupby("panel", sort=True):
        current = block.copy()
        current["split_hash"] = [
            stable_hash(f"v411:final:{int(value)}")
            for value in current.object_group_id
        ]
        current = current.sort_values("split_hash").reset_index(drop=True)
        holdout = holdout_counts[panel]
        current["split"] = "development"
        current.loc[: holdout - 1, "split"] = "final_holdout"
        development = current[current.split == "development"].copy()
        development["fold_hash"] = [
            stable_hash(f"v411:fold:{int(value)}")
            for value in development.object_group_id
        ]
        development = development.sort_values("fold_hash").reset_index(drop=True)
        development["fold"] = np.arange(len(development)) % int(
            split["development_folds"]
        )
        current["fold"] = -1
        current.loc[
            current.analysis_order.isin(development.analysis_order), "fold"
        ] = development.set_index("analysis_order").loc[
            current.loc[
                current.analysis_order.isin(development.analysis_order),
                "analysis_order",
            ],
            "fold",
        ].to_numpy()
        parts.append(current)
    result = pd.concat(parts, ignore_index=True).sort_values("analysis_order")
    expected = {
        ("development", "probability_sample"): int(split["development_probability_cases"]),
        ("development", "certainty_stress"): int(split["development_stress_cases"]),
        ("final_holdout", "probability_sample"): int(split["final_probability_cases"]),
        ("final_holdout", "certainty_stress"): int(split["final_stress_cases"]),
    }
    observed = result.groupby(["split", "panel"]).size().to_dict()
    if observed != expected:
        raise RuntimeError(f"Unexpected split counts: {observed!r}.")
    output = split_path(settings)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    manifest = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "frozen_before_model_training",
        "settings_sha256": file_sha256(settings_path),
        "stage_rows_sha256": file_sha256(rows_path),
        "reference_summary_sha256": file_sha256(Path(settings["reference_summary"])),
        "observation_table_sha256": file_sha256(Path(settings["observation_table"])),
        "split_sha256": file_sha256(output),
        "counts": {
            f"{key[0]}:{key[1]}": int(value) for key, value in observed.items()
        },
        "final_holdout_targets_read": False,
    }
    atomic_json(manifest, manifest_path(settings))
    print(json.dumps(manifest, indent=2))
    return manifest


def validate_frozen_split(settings_path: Path, settings: dict) -> pd.DataFrame:
    manifest = json.loads(manifest_path(settings).read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen_before_model_training":
        raise RuntimeError("The v4.1.1 split manifest is not frozen.")
    if manifest.get("settings_sha256") != file_sha256(settings_path):
        raise RuntimeError("The accelerated-validation settings changed after splitting.")
    path = split_path(settings)
    if manifest.get("split_sha256") != file_sha256(path):
        raise RuntimeError("The accelerated-validation split changed after freezing.")
    return pd.read_csv(path).sort_values("analysis_order").reset_index(drop=True)


def signed_log_ratio(value: np.ndarray) -> np.ndarray:
    return np.sign(value) * np.log1p(np.abs(value) / 0.05)


def build_features(settings: dict, rows: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    columns = ["source_row"]
    for name in LINE_NAMES:
        columns.extend([f"{name}_flux", f"{name}_err"])
    observations = pd.read_csv(Path(settings["observation_table"]), usecols=columns)
    selected = observations.iloc[rows.row_index.astype(int).to_numpy()].reset_index(drop=True)
    if not np.array_equal(
        selected.source_row.astype(np.int64).to_numpy(),
        rows.source_row.astype(np.int64).to_numpy(),
    ):
        raise RuntimeError("Observation/source-row identity mismatch in accelerated features.")
    hb = selected.Hb_flux.to_numpy(dtype=float)
    hb_error = selected.Hb_err.to_numpy(dtype=float)
    scale = np.maximum(np.abs(hb), np.maximum(hb_error, np.finfo(float).tiny))
    values, names = [], []
    raw_ratios = {}
    for name in LINE_NAMES:
        flux = selected[f"{name}_flux"].to_numpy(dtype=float)
        error = selected[f"{name}_err"].to_numpy(dtype=float)
        valid = np.isfinite(flux) & np.isfinite(error) & (error > 0)
        ratio = np.where(valid, flux / scale, 0.0)
        fractional_error = np.where(valid, error / scale, 10.0)
        snr = np.where(valid, flux / error, 0.0)
        raw_ratios[name] = ratio
        values.extend(
            [
                signed_log_ratio(ratio),
                np.log10(np.clip(fractional_error, 1e-6, 10.0)),
                np.arcsinh(np.clip(snr, -100.0, 100.0) / 3.0),
                valid.astype(float),
            ]
        )
        names.extend(
            [
                f"{name}_signed_log_ratio",
                f"{name}_log_fractional_error",
                f"{name}_asinh_snr",
                f"{name}_valid",
            ]
        )
    diagnostics = {
        "Ha_over_Hb": raw_ratios["Ha"],
        "O3_over_Hb": raw_ratios["OIII5007"],
        "N2_over_Ha": raw_ratios["NII6584"]
        / np.maximum(np.abs(raw_ratios["Ha"]), 1e-6),
        "O2sum_over_Hb": raw_ratios["OII3726"] + raw_ratios["OII3729"],
        "O3_over_O2sum": raw_ratios["OIII5007"]
        / np.maximum(
            np.abs(raw_ratios["OII3726"] + raw_ratios["OII3729"]), 1e-6
        ),
        "N2_over_O2sum": raw_ratios["NII6584"]
        / np.maximum(
            np.abs(raw_ratios["OII3726"] + raw_ratios["OII3729"]), 1e-6
        ),
        "S2sum_over_Hb": raw_ratios["SII6717"] + raw_ratios["SII6731"],
        "S2_doublet_ratio": raw_ratios["SII6717"]
        / np.maximum(np.abs(raw_ratios["SII6731"]), 1e-6),
    }
    for name, value in diagnostics.items():
        values.append(signed_log_ratio(np.clip(value, -1e4, 1e4)))
        names.append(name)
    values.extend(
        [
            np.log10(np.clip(np.abs(hb), 1e-6, None)),
            np.log10(np.clip(np.abs(hb) / hb_error, 1e-6, 1e6)),
        ]
    )
    names.extend(["log10_abs_Hb_flux", "log10_Hb_snr"])
    matrix = np.column_stack(values).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise RuntimeError("Non-finite accelerated feature matrix.")
    return matrix, names


def case_path(settings: dict, order: int, row_index: int) -> Path:
    return (
        Path(settings["reference_root"])
        / "cases"
        / f"case_{order:04d}_row_{row_index}.json"
    )


def load_targets(
    settings: dict, rows: pd.DataFrame
) -> tuple[np.ndarray, list[str]]:
    parameters = list(settings["parameters"])
    quantiles = list(settings["posterior_quantiles"])
    output_names = [f"{name}_{quantile}" for name in parameters for quantile in quantiles]
    values = []
    for row in rows.itertuples(index=False):
        record = json.loads(
            case_path(settings, int(row.analysis_order), int(row.row_index)).read_text(
                encoding="utf-8"
            )
        )
        if record.get("status") != "success" or record.get("valid") is not True:
            raise RuntimeError(f"Invalid reference case {row.analysis_order}.")
        posterior = record["posterior"]
        names = list(posterior["parameter_names"])
        current = []
        for name in parameters:
            index = names.index(name)
            for quantile in quantiles:
                current.append(float(posterior[quantile][index]))
        values.append(current)
    return np.asarray(values, dtype=float), output_names


def make_model(specification: dict, seed: int, workers: int, final: bool = False):
    count = int(specification["n_estimators"])
    if final:
        count = max(count, 768)
    common = dict(
        n_estimators=count,
        min_samples_leaf=int(specification["min_samples_leaf"]),
        max_features=float(specification["max_features"]),
        random_state=seed,
        n_jobs=workers,
    )
    if specification["family"] == "extra_trees":
        return ExtraTreesRegressor(bootstrap=False, **common)
    if specification["family"] == "random_forest":
        return RandomForestRegressor(bootstrap=True, **common)
    raise ValueError(f"Unknown accelerated model family {specification['family']!r}.")


def output_index(parameters: list[str], quantiles: list[str], name: str, quantile: str) -> int:
    return parameters.index(name) * len(quantiles) + quantiles.index(quantile)


def quantile_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    rows: pd.DataFrame,
    settings: dict,
) -> dict:
    parameters = list(settings["parameters"])
    quantiles = list(settings["posterior_quantiles"])
    probability = rows.panel.to_numpy() == "probability_sample"
    stress = rows.panel.to_numpy() == "certainty_stress"
    finite = np.isfinite(prediction).all(axis=1)
    crossings = 0
    for name in parameters:
        indices = [output_index(parameters, quantiles, name, q) for q in quantiles]
        crossings += int(np.sum(np.any(np.diff(prediction[:, indices], axis=1) < 0, axis=1)))
    per_parameter = {}
    gates = settings["gates"]
    all_parameter_gates = True
    for name in parameters:
        i16 = output_index(parameters, quantiles, name, "q16")
        i50 = output_index(parameters, quantiles, name, "q50")
        i84 = output_index(parameters, quantiles, name, "q84")
        error50 = prediction[:, i50] - truth[:, i50]
        endpoint = np.column_stack(
            (prediction[:, i16] - truth[:, i16], prediction[:, i84] - truth[:, i84])
        )
        true_width = np.maximum(truth[:, i84] - truth[:, i16], 1e-12)
        predicted_width = prediction[:, i84] - prediction[:, i16]
        intersection = np.maximum(
            0.0,
            np.minimum(prediction[:, i84], truth[:, i84])
            - np.maximum(prediction[:, i16], truth[:, i16]),
        )
        union = np.maximum(
            np.maximum(prediction[:, i84], truth[:, i84])
            - np.minimum(prediction[:, i16], truth[:, i16]),
            1e-12,
        )
        use = probability
        correlation = spearmanr(truth[use, i50], prediction[use, i50]).statistic
        current = {
            "probability_cases": int(np.sum(use)),
            "median_bias": float(np.median(error50[use])),
            "median_absolute_q50_error": float(np.median(np.abs(error50[use]))),
            "p90_absolute_q50_error": float(np.quantile(np.abs(error50[use]), 0.90)),
            "median_absolute_q16_q84_endpoint_error": float(
                np.median(np.abs(endpoint[use]))
            ),
            "p90_absolute_q16_q84_endpoint_error": float(
                np.quantile(np.abs(endpoint[use]), 0.90)
            ),
            "median_68_interval_iou": float(np.median((intersection / union)[use])),
            "median_68_width_ratio": float(
                np.median((predicted_width / true_width)[use])
            ),
            "q50_spearman": float(correlation),
            "stress_p90_absolute_q50_error": float(
                np.quantile(np.abs(error50[stress]), 0.90)
            ),
        }
        current_gates = {
            "median_bias": abs(current["median_bias"])
            <= float(gates["maximum_absolute_median_bias"][name]),
            "median_absolute_q50_error": current["median_absolute_q50_error"]
            <= float(gates["maximum_median_absolute_q50_error"][name]),
            "p90_absolute_q50_error": current["p90_absolute_q50_error"]
            <= float(gates["maximum_p90_absolute_q50_error"][name]),
            "median_endpoint_error": current[
                "median_absolute_q16_q84_endpoint_error"
            ]
            <= float(
                gates["maximum_median_absolute_q16_q84_endpoint_error"][name]
            ),
            "p90_endpoint_error": current["p90_absolute_q16_q84_endpoint_error"]
            <= float(gates["maximum_p90_absolute_q16_q84_endpoint_error"][name]),
            "interval_iou": current["median_68_interval_iou"]
            >= float(gates["minimum_median_68_interval_iou"]),
            "width_ratio": float(gates["minimum_median_68_width_ratio"])
            <= current["median_68_width_ratio"]
            <= float(gates["maximum_median_68_width_ratio"]),
            "spearman": current["q50_spearman"]
            >= float(gates["minimum_q50_spearman"]),
            "stress_p90": current["stress_p90_absolute_q50_error"]
            <= float(settings["scientific_tolerance"][name])
            * float(
                gates[
                    "stress_maximum_p90_absolute_q50_error_in_scientific_tolerance_units"
                ]
            ),
        }
        current["gates"] = current_gates
        current["passed"] = bool(all(current_gates.values()))
        all_parameter_gates &= current["passed"]
        per_parameter[name] = current
    normalized_score = 0.0
    for name, current in per_parameter.items():
        normalized_score += (
            current["median_absolute_q50_error"]
            / float(gates["maximum_median_absolute_q50_error"][name])
            + current["p90_absolute_q50_error"]
            / float(gates["maximum_p90_absolute_q50_error"][name])
            + current["median_absolute_q16_q84_endpoint_error"]
            / float(gates["maximum_median_absolute_q16_q84_endpoint_error"][name])
            + current["p90_absolute_q16_q84_endpoint_error"]
            / float(gates["maximum_p90_absolute_q16_q84_endpoint_error"][name])
        )
    global_gates = {
        "finite": bool(finite.all()),
        "raw_quantile_monotonicity": crossings == 0,
        "per_parameter": bool(all_parameter_gates),
    }
    return {
        "cases": len(rows),
        "finite_cases": int(np.sum(finite)),
        "raw_quantile_crossing_cases_summed_across_parameters": crossings,
        "per_parameter": per_parameter,
        "normalized_error_score": float(normalized_score),
        "gates": global_gates,
        "passed": bool(all(global_gates.values())),
    }


def benchmark(settings_path: Path) -> dict:
    settings = load_settings(settings_path)
    split = validate_frozen_split(settings_path, settings)
    development = split[split.split == "development"].copy().reset_index(drop=True)
    x, feature_names = build_features(settings, development)
    y, output_names = load_targets(settings, development)
    workers = int(settings["benchmark"]["workers"])
    candidate_results = []
    best_prediction = None
    for candidate_index, specification in enumerate(settings["candidate_models"]):
        prediction = np.full_like(y, np.nan)
        prediction_seconds = 0.0
        for fold in range(int(settings["split"]["development_folds"])):
            train = development.fold.to_numpy() != fold
            test = ~train
            model = make_model(
                specification,
                int(settings["seed"]) + candidate_index * 1009 + fold,
                workers,
            )
            model.fit(x[train], y[train])
            started = time.perf_counter()
            prediction[test] = model.predict(x[test])
            prediction_seconds += time.perf_counter() - started
        metrics = quantile_metrics(y, prediction, development, settings)
        seconds_per_galaxy = prediction_seconds / len(development)
        runtime_passed = seconds_per_galaxy <= float(
            settings["gates"]["maximum_prediction_seconds_per_galaxy"]
        )
        result = {
            "candidate": specification,
            "metrics": metrics,
            "prediction_seconds_per_galaxy": seconds_per_galaxy,
            "runtime_passed": runtime_passed,
            "passed": bool(metrics["passed"] and runtime_passed),
        }
        candidate_results.append(result)
    selected = min(
        candidate_results,
        key=lambda value: value["metrics"]["normalized_error_score"],
    )
    selected_name = selected["candidate"]["name"]
    # Regenerate only the selected OOF predictions for an auditable table.
    specification = selected["candidate"]
    selected_prediction = np.full_like(y, np.nan)
    for fold in range(int(settings["split"]["development_folds"])):
        train = development.fold.to_numpy() != fold
        test = ~train
        model = make_model(
            specification,
            int(settings["seed"])
            + list(settings["candidate_models"]).index(specification) * 1009
            + fold,
            workers,
        )
        model.fit(x[train], y[train])
        selected_prediction[test] = model.predict(x[test])
    table = development[
        ["analysis_order", "row_index", "object_group_id", "panel", "fold"]
    ].copy()
    for index, name in enumerate(output_names):
        table[f"reference_{name}"] = y[:, index]
        table[f"accelerated_{name}"] = selected_prediction[:, index]
    root = Path(settings["output_root"])
    output_table = root / "development_oof_predictions_v411.csv.gz"
    table.to_csv(output_table, index=False, compression="gzip")
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "development_benchmark_complete_final_holdout_untouched",
        "development_cases": len(development),
        "features": len(feature_names),
        "outputs": output_names,
        "candidates": candidate_results,
        "selected_candidate": selected_name,
        "development_gate_passed": bool(selected["passed"]),
        "final_holdout_targets_read": False,
        "feature_names": feature_names,
        "oof_predictions_sha256": file_sha256(output_table),
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "split_sha256": file_sha256(split_path(settings)),
            "reference_summary_sha256": file_sha256(Path(settings["reference_summary"])),
            "runner_sha256": file_sha256(Path(__file__)),
        },
    }
    output = root / "development_benchmark_v411.json"
    atomic_json(result, output)
    print(json.dumps(result, indent=2))
    return result


def validate(settings_path: Path) -> dict:
    settings = load_settings(settings_path)
    split = validate_frozen_split(settings_path, settings)
    root = Path(settings["output_root"])
    benchmark_path = root / "development_benchmark_v411.json"
    benchmark_result = json.loads(benchmark_path.read_text(encoding="utf-8"))
    if benchmark_result.get("development_gate_passed") is not True:
        raise RuntimeError("The development benchmark did not authorize final holdout access.")
    if benchmark_result["provenance"].get("runner_sha256") != file_sha256(Path(__file__)):
        raise RuntimeError("The accelerated runner changed after development benchmarking.")
    development = split[split.split == "development"].copy().reset_index(drop=True)
    holdout = split[split.split == "final_holdout"].copy().reset_index(drop=True)
    x_development, feature_names = build_features(settings, development)
    y_development, output_names = load_targets(settings, development)
    x_holdout, holdout_feature_names = build_features(settings, holdout)
    if feature_names != holdout_feature_names:
        raise RuntimeError("Development and holdout features differ.")
    candidates = {value["name"]: value for value in settings["candidate_models"]}
    specification = dict(candidates[benchmark_result["selected_candidate"]])
    specification["n_estimators"] = int(settings["benchmark"]["final_model_estimators"])
    model = make_model(
        specification,
        int(settings["seed"]) + 900001,
        int(settings["benchmark"]["workers"]),
        final=True,
    )
    model.fit(x_development, y_development)
    started = time.perf_counter()
    prediction = model.predict(x_holdout)
    prediction_seconds_per_galaxy = (time.perf_counter() - started) / len(holdout)
    # Final targets are read only here, after the candidate is frozen.
    y_holdout, holdout_output_names = load_targets(settings, holdout)
    if output_names != holdout_output_names:
        raise RuntimeError("Development and holdout posterior outputs differ.")
    metrics = quantile_metrics(y_holdout, prediction, holdout, settings)

    scaler = StandardScaler().fit(x_development)
    standardized = scaler.transform(x_development)
    pca = PCA(n_components=0.99, svd_solver="full").fit(standardized)
    embedded_development = pca.transform(standardized)
    neighbors = NearestNeighbors(n_neighbors=2).fit(embedded_development)
    development_distances = neighbors.kneighbors(embedded_development)[0][:, 1]
    threshold = float(
        np.quantile(
            development_distances,
            float(settings["gates"]["ood_development_nearest_neighbor_quantile"]),
        )
    )
    embedded_holdout = pca.transform(scaler.transform(x_holdout))
    holdout_distances = NearestNeighbors(n_neighbors=1).fit(
        embedded_development
    ).kneighbors(embedded_holdout)[0][:, 0]
    ood = holdout_distances > threshold
    probability = holdout.panel.to_numpy() == "probability_sample"
    probability_ood_fraction = float(np.mean(ood[probability]))
    gates = {
        "posterior_summary_accuracy": bool(metrics["passed"]),
        "probability_ood_fraction": probability_ood_fraction
        <= float(settings["gates"]["maximum_final_probability_ood_fraction"]),
        "runtime": prediction_seconds_per_galaxy
        <= float(settings["gates"]["maximum_prediction_seconds_per_galaxy"]),
    }
    final_passed = bool(all(gates.values()))
    table = holdout[
        ["analysis_order", "row_index", "object_group_id", "panel"]
    ].copy()
    table["ood_distance"] = holdout_distances
    table["ood_flag"] = ood
    for index, name in enumerate(output_names):
        table[f"reference_{name}"] = y_holdout[:, index]
        table[f"accelerated_{name}"] = prediction[:, index]
    output_table = root / "final_holdout_predictions_v411.csv.gz"
    table.to_csv(output_table, index=False, compression="gzip")
    model_path = root / "accelerated_posterior_v411.joblib"
    joblib.dump(
        {
            "model": model,
            "feature_names": feature_names,
            "output_names": output_names,
            "scaler": scaler,
            "pca": pca,
            "ood_training_embedding": embedded_development,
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
        "selected_candidate": specification,
        "final_holdout_cases": len(holdout),
        "final_probability_cases": int(np.sum(probability)),
        "final_stress_cases": int(np.sum(~probability)),
        "metrics": metrics,
        "ood": {
            "pca_components": int(pca.n_components_),
            "threshold": threshold,
            "probability_ood_fraction": probability_ood_fraction,
            "all_holdout_ood_cases": int(np.sum(ood)),
        },
        "prediction_seconds_per_galaxy": prediction_seconds_per_galaxy,
        "gates": gates,
        "accelerated_method_validation_passed": final_passed,
        "full_catalog_authorized_for_frozen_v410_scope": final_passed,
        "model_sha256": file_sha256(model_path),
        "holdout_predictions_sha256": file_sha256(output_table),
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "split_sha256": file_sha256(split_path(settings)),
            "benchmark_sha256": file_sha256(benchmark_path),
            "reference_summary_sha256": file_sha256(Path(settings["reference_summary"])),
            "runner_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(result, root / "final_validation_v411.json")
    print(json.dumps(result, indent=2))
    if not final_passed:
        raise SystemExit(2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "benchmark", "validate"))
    parser.add_argument("--config", default="config/accelerated_validation_v411.yaml")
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

