"""Small simulator-trained conditional-quantile pilot for the O/H posterior."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import yaml

from accelerated_posterior_v411 import (
    load_settings as load_accelerated_settings,
    load_targets,
    quantile_metrics,
    split_path,
    validate_frozen_split,
)
from audit_sbi_generator_v415 import batch_model_and_covariance
from inference_v3 import load_artifacts
from inference_v40 import build_flux_observation_v40
from inference_sampler_v406 import VectorizedFluxPosteriorV406
from provenance_v3 import file_sha256
from run_reference_stage1000_v410 import load_context
from run_sii_exact_pilot_v406 import NestedTargetV406
from screen_observation_model_v40 import required_columns
from screen_observation_model_v405 import atomic_json


CANONICAL_LINES = [
    "Ha_Hb",
    "Hg_Hb",
    "OIII5007_Hb",
    "OIII4363_Hb",
    "NII6584_Hb",
    "OII3727sum_Hb",
    "SII6717_Hb",
    "SII6731_Hb",
    "HeI5876_Hb",
    "ArIII7135_Hb",
    "NeIII3869_Hb",
]


def signed_log_ratio(value: np.ndarray) -> np.ndarray:
    return np.sign(value) * np.log1p(np.abs(value) / 0.05)


def likelihood_features(observation, fluxes: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Fixed-width features from exactly the lines entering the v4.1.0 likelihood."""

    fluxes = np.atleast_2d(np.asarray(fluxes, dtype=float))
    if fluxes.shape[1] != len(observation.fluxes):
        raise ValueError("Synthetic flux vector and observation layout differ.")
    names_in_observation = ["Hb", *observation.targets]
    position = {name: index for index, name in enumerate(names_in_observation)}
    measurement_sigma = np.sqrt(np.diag(observation.covariance))
    hb = fluxes[:, position["Hb"]]
    hb_sigma = measurement_sigma[position["Hb"]]
    scale = np.maximum(np.abs(hb), max(float(hb_sigma), np.finfo(float).tiny))
    values: list[np.ndarray] = []
    names: list[str] = []
    ratios: dict[str, np.ndarray] = {}
    for name in CANONICAL_LINES:
        present = name in position
        if present:
            current = fluxes[:, position[name]]
            sigma = float(measurement_sigma[position[name]])
            ratio = current / scale
            fractional_error = np.full(len(fluxes), sigma) / scale
            snr = current / sigma
        else:
            ratio = np.zeros(len(fluxes))
            fractional_error = np.full(len(fluxes), 10.0)
            snr = np.zeros(len(fluxes))
        ratios[name] = ratio
        values.extend(
            [
                signed_log_ratio(ratio),
                np.log10(np.clip(fractional_error, 1e-6, 10.0)),
                np.arcsinh(np.clip(snr, -100.0, 100.0) / 3.0),
                np.full(len(fluxes), float(present)),
            ]
        )
        names.extend(
            [
                f"{name}:signed_log_Hb_scaled_flux",
                f"{name}:log_fractional_measurement_error",
                f"{name}:asinh_snr",
                f"{name}:present",
            ]
        )

    def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        return numerator / np.maximum(np.abs(denominator), 1e-6)

    derived = {
        "Ha_over_Hb": ratios["Ha_Hb"],
        "O3_over_Hb": ratios["OIII5007_Hb"],
        "N2_over_Ha": safe_divide(ratios["NII6584_Hb"], ratios["Ha_Hb"]),
        "O3_over_O2": safe_divide(ratios["OIII5007_Hb"], ratios["OII3727sum_Hb"]),
        "N2_over_O2": safe_divide(ratios["NII6584_Hb"], ratios["OII3727sum_Hb"]),
        "S2sum_over_Hb": ratios["SII6717_Hb"] + ratios["SII6731_Hb"],
        "S2_doublet": safe_divide(ratios["SII6717_Hb"], ratios["SII6731_Hb"]),
        "Ne3_over_O2": safe_divide(ratios["NeIII3869_Hb"], ratios["OII3727sum_Hb"]),
    }
    for name, value in derived.items():
        values.append(signed_log_ratio(np.clip(value, -1e4, 1e4)))
        names.append(name)
    values.extend(
        [
            np.log10(np.clip(np.abs(hb), 1e-8, None)),
            np.log10(np.clip(np.abs(hb) / hb_sigma, 1e-6, 1e6)),
        ]
    )
    names.extend(["log10_abs_Hb_flux", "log10_Hb_snr"])
    matrix = np.column_stack(values).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise RuntimeError("Non-finite SBI likelihood features.")
    return matrix, names


def context_objects(settings: dict):
    reference_path = Path(settings["reference_settings"])
    (
        reference,
        base_path,
        base,
        config,
        amendment406,
        sigma,
        _,
        _,
        _,
        _,
    ) = load_context(reference_path)
    accelerated_path = Path(settings["accelerated_settings"])
    accelerated = load_accelerated_settings(accelerated_path)
    split = validate_frozen_split(accelerated_path, accelerated)
    development = (
        split[split.split == "development"]
        .sort_values("analysis_order")
        .reset_index(drop=True)
    )
    if len(development) != int(settings["development_contexts"]):
        raise RuntimeError("The SBI pilot must use all and only the 800 development contexts.")
    artifacts = load_artifacts(config, base_path)
    observations = pd.read_csv(
        Path(amendment406["observation_table"]["output"]),
        usecols=required_columns(list(base["emulator"]["targets"])),
    )
    return (
        reference,
        base_path,
        base,
        config,
        amendment406,
        sigma,
        accelerated,
        development,
        artifacts,
        observations,
    )


def make_posterior(row, observations, artifacts, config, amendment406, sigma):
    observed = observations.iloc[int(row.row_index)]
    if int(observed.source_row) != int(row.source_row):
        raise RuntimeError("Observation/source identity mismatch in SBI generation.")
    observation = build_flux_observation_v40(
        observed,
        artifacts,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    posterior = VectorizedFluxPosteriorV406(
        observation,
        artifacts,
        config,
        amendment406["sii_amplitude_nuisance"],
        sigma,
    )
    target = NestedTargetV406(posterior, amendment406["sii_amplitude_nuisance"])
    return posterior, target


def generate(settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    audit_path = Path(settings["generator_audit"])
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("generator_audit_passed") is not True:
        raise RuntimeError("The corrected generator audit has not passed.")
    (
        _,
        _,
        _,
        config,
        amendment406,
        sigma,
        accelerated,
        development,
        artifacts,
        observations,
    ) = context_objects(settings)
    rng = np.random.default_rng(int(settings["seed"]))
    per_context = int(settings["simulations_per_context"])
    feature_blocks, target_blocks, context_blocks = [], [], []
    feature_names = None
    started = time.perf_counter()
    for row in development.itertuples(index=False):
        posterior, target = make_posterior(
            row, observations, artifacts, config, amendment406, sigma
        )
        unit = rng.uniform(1e-6, 1.0 - 1e-6, size=(per_context, target.ndim))
        theta = target.prior_transform(unit)
        # Condition the broad independent amplitude nuisance near the empirical
        # noise context. Hbeta is then redrawn by the exact likelihood below.
        hb_observed = float(posterior.observation.fluxes[0])
        theta[:, -1] = np.log10(hb_observed) + (
            0.4 * theta[:, -2] * posterior.observation.k_lambda[0]
        )
        model, covariance = batch_model_and_covariance(posterior, theta)
        lower = np.linalg.cholesky(covariance)
        noise = np.einsum(
            "bij,bj->bi", lower, rng.normal(size=model.shape), optimize=True
        )
        simulated = model + noise
        features, current_names = likelihood_features(
            posterior.observation, simulated
        )
        if feature_names is None:
            feature_names = current_names
        elif feature_names != current_names:
            raise RuntimeError("SBI feature schema changed between contexts.")
        feature_blocks.append(features)
        target_blocks.append(theta[:, 0].astype(np.float32))
        context_blocks.append(
            np.full(per_context, int(row.analysis_order), dtype=np.int32)
        )
    x = np.vstack(feature_blocks)
    y = np.concatenate(target_blocks)
    context = np.concatenate(context_blocks)
    expected = int(settings["total_simulations"])
    if len(x) != expected or len(y) != expected:
        raise RuntimeError(f"Unexpected simulation-bank size {len(x)} != {expected}.")
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    bank_path = root / "simulation_bank_v416.npz"
    np.savez_compressed(
        bank_path,
        x=x,
        oh12=y,
        context_analysis_order=context,
        feature_names=np.asarray(feature_names, dtype=str),
    )
    result = {
        "schema_version": 1,
        "status": "development_simulation_bank_complete",
        "simulations": len(x),
        "contexts": len(development),
        "simulations_per_context": per_context,
        "features": x.shape[1],
        "oh12_range": [float(np.min(y)), float(np.max(y))],
        "elapsed_seconds": time.perf_counter() - started,
        "final_holdout_targets_read": False,
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "generator_audit_sha256": file_sha256(audit_path),
            "accelerated_split_sha256": file_sha256(split_path(accelerated)),
            "runner_sha256": file_sha256(Path(__file__)),
            "bank_sha256": file_sha256(bank_path),
        },
    }
    atomic_json(result, root / "simulation_bank_v416.json")
    print(json.dumps(result, indent=2))
    return result


def train_and_validate(settings_path: Path) -> dict:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    root = Path(settings["output_root"])
    bank_path = root / "simulation_bank_v416.npz"
    manifest_path = root / "simulation_bank_v416.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["provenance"]["settings_sha256"] != file_sha256(settings_path):
        raise RuntimeError("The SBI settings changed after bank generation.")
    if manifest["provenance"]["runner_sha256"] != file_sha256(Path(__file__)):
        raise RuntimeError("The SBI runner changed after bank generation.")
    if manifest["provenance"]["bank_sha256"] != file_sha256(bank_path):
        raise RuntimeError("The SBI simulation bank changed after generation.")
    bank = np.load(bank_path)
    x = np.asarray(bank["x"], dtype=np.float32)
    y = np.asarray(bank["oh12"], dtype=float)
    feature_names = [str(value) for value in bank["feature_names"]]
    (
        _,
        _,
        _,
        config,
        amendment406,
        sigma,
        accelerated,
        development,
        artifacts,
        observations,
    ) = context_objects(settings)
    real_blocks = []
    for row in development.itertuples(index=False):
        posterior, _ = make_posterior(
            row, observations, artifacts, config, amendment406, sigma
        )
        features, current_names = likelihood_features(
            posterior.observation, posterior.observation.fluxes
        )
        if current_names != feature_names:
            raise RuntimeError("Real and simulated SBI feature schemas differ.")
        real_blocks.append(features)
    x_real = np.vstack(real_blocks)
    specification = settings["quantile_regressor"]
    quantiles = [float(value) for value in settings["quantiles"]]
    predictions, models = [], []
    train_started = time.perf_counter()
    for index, quantile in enumerate(quantiles):
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=int(specification["max_iter"]),
            learning_rate=float(specification["learning_rate"]),
            max_leaf_nodes=int(specification["max_leaf_nodes"]),
            min_samples_leaf=int(specification["min_samples_leaf"]),
            l2_regularization=float(specification["l2_regularization"]),
            early_stopping=bool(specification["early_stopping"]),
            validation_fraction=float(specification["validation_fraction"]),
            n_iter_no_change=int(specification["n_iter_no_change"]),
            random_state=int(settings["seed"]) + index,
        )
        model.fit(x, y)
        predictions.append(model.predict(x_real))
        models.append(model)
    raw_oh_prediction = np.column_stack(predictions)
    crossing_cases = int(np.sum(np.any(np.diff(raw_oh_prediction, axis=1) < 0, axis=1)))
    oh_prediction = np.sort(raw_oh_prediction, axis=1)
    oh_prediction = np.clip(
        oh_prediction,
        float(config["grid"]["axes"]["oh12"][0]),
        float(config["grid"]["axes"]["oh12"][1]),
    )

    truth, output_names = load_targets(accelerated, development)
    base = pd.read_csv(Path(settings["base_oof_predictions"]))
    identity = ["analysis_order", "row_index", "object_group_id", "panel", "fold"]
    if not base[identity].reset_index(drop=True).equals(
        development[identity].reset_index(drop=True)
    ):
        raise RuntimeError("Base OOF rows differ from the frozen development set.")
    combined = np.column_stack(
        [base[f"accelerated_{name}"].to_numpy(float) for name in output_names]
    )
    combined[:, : len(quantiles)] = oh_prediction
    metrics = quantile_metrics(truth, combined, development, accelerated)
    prediction_path = root / "development_predictions_v416.csv.gz"
    table = development[identity].copy()
    for index, name in enumerate(output_names):
        table[f"reference_{name}"] = truth[:, index]
        table[f"accelerated_{name}"] = combined[:, index]
    table.to_csv(prediction_path, index=False, compression="gzip")
    model_path = root / "sbi_oh_quantiles_v416.joblib"
    joblib.dump(
        {
            "models": models,
            "quantiles": quantiles,
            "feature_names": feature_names,
            "settings_sha256": file_sha256(settings_path),
            "bank_sha256": file_sha256(bank_path),
        },
        model_path,
        compress=3,
    )
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "development_SBI_OH_pilot_complete_final_holdout_untouched",
        "simulations": len(x),
        "features": len(feature_names),
        "raw_quantile_crossing_cases": crossing_cases,
        "monotone_rearrangement": "rowwise quantile sorting",
        "training_seconds": time.perf_counter() - train_started,
        "metrics": metrics,
        "development_gate_passed": bool(metrics["passed"]),
        "final_holdout_targets_read": False,
        "full_catalog_authorized": False,
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "bank_manifest_sha256": file_sha256(manifest_path),
            "bank_sha256": file_sha256(bank_path),
            "base_oof_predictions_sha256": file_sha256(Path(settings["base_oof_predictions"])),
            "model_sha256": file_sha256(model_path),
            "predictions_sha256": file_sha256(prediction_path),
            "runner_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(result, root / "development_benchmark_v416.json")
    print(json.dumps(result, indent=2))
    return result


def smoke(settings_path: Path) -> None:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    (
        _, _, _, config, amendment406, sigma, _, development, artifacts, observations
    ) = context_objects(settings)
    rng = np.random.default_rng(int(settings["seed"]))
    for row in development.head(2).itertuples(index=False):
        posterior, target = make_posterior(
            row, observations, artifacts, config, amendment406, sigma
        )
        theta = target.prior_transform(
            rng.uniform(1e-5, 1.0 - 1e-5, size=(3, target.ndim))
        )
        theta[:, -1] = np.log10(posterior.observation.fluxes[0]) + (
            0.4 * theta[:, -2] * posterior.observation.k_lambda[0]
        )
        model, covariance = batch_model_and_covariance(posterior, theta)
        lower = np.linalg.cholesky(covariance)
        simulated = model + np.einsum(
            "bij,bj->bi", lower, rng.normal(size=model.shape), optimize=True
        )
        features, names = likelihood_features(posterior.observation, simulated)
        if features.shape != (3, len(names)):
            raise RuntimeError("SBI smoke feature shape failed.")
    print(json.dumps({"status": "smoke_passed", "features": len(names)}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "generate", "train"))
    parser.add_argument("--config", default="config/sbi_quantile_pilot_v416.yaml")
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "smoke":
        smoke(path)
    elif args.action == "generate":
        generate(path)
    else:
        train_and_validate(path)


if __name__ == "__main__":
    main()
