"""Benchmark multimodal samplers against the frozen IonRad v4.0.3 posterior.

This is a diagnostic comparison, not a rescue of the failed stage-100 gate.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import erf, erfinv, logsumexp
import yaml

from inference_v3 import load_artifacts
from inference_sampler_v40 import VectorizedFluxPosteriorV40
from inference_v40 import build_flux_observation_v40
from provenance_v3 import atomic_replace, file_sha256
from run_exact_stage100_v403 import load_context
from screen_observation_model_v40 import required_columns


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, probabilities) -> np.ndarray:
    order = np.argsort(values)
    values = np.asarray(values, dtype=float)[order]
    weights = np.asarray(weights, dtype=float)[order]
    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]
    return np.interp(probabilities, cumulative, values)


class NestedTarget:
    """Prior transform and likelihood matching the authoritative v4 posterior."""

    def __init__(self, posterior: VectorizedFluxPosteriorV40):
        self.posterior = posterior
        self.bounds = np.asarray(posterior.bounds, dtype=float)
        self.ndim = len(self.bounds)
        self.ebv_index = self.ndim - 2
        self.ebv_sigma = float(posterior.config["inference"]["ebv_halfnormal_sigma"])
        sensitivity = posterior.config["inference"].get("prior_sensitivity_normal")
        if sensitivity:
            raise RuntimeError(
                "The benchmark prior transform does not support sensitivity priors."
            )
        low, high = self.bounds[self.ebv_index]
        scale = self.ebv_sigma * np.sqrt(2.0)
        self.ebv_cdf_low = float(erf(low / scale))
        self.ebv_cdf_high = float(erf(high / scale))

    def prior_transform(self, unit: np.ndarray) -> np.ndarray:
        unit = np.asarray(unit, dtype=float)
        transformed = self.bounds[:, 0] + unit * (
            self.bounds[:, 1] - self.bounds[:, 0]
        )
        probability = self.ebv_cdf_low + unit[..., self.ebv_index] * (
            self.ebv_cdf_high - self.ebv_cdf_low
        )
        transformed[..., self.ebv_index] = (
            self.ebv_sigma * np.sqrt(2.0) * erfinv(probability)
        )
        return transformed

    def log_prior_kernel(self, theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        return -0.5 * (theta[..., self.ebv_index] / self.ebv_sigma) ** 2

    def log_likelihood(self, theta: np.ndarray):
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            return float(self.posterior(theta) - self.log_prior_kernel(theta))
        return self.posterior(theta) - self.log_prior_kernel(theta)


def build_target(settings_path: Path, analysis_order: int):
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    frozen_path = Path(settings["frozen_stage_config"])
    (
        frozen_settings,
        base,
        config,
        _,
        _,
        rows,
        provenance,
    ) = load_context(frozen_path)
    immutable_inputs = [
        "base_config",
        "likelihood_amendment",
        "selection_policy",
        "scientific_scope",
        "interval_calibration",
        "exploratory_map_summary",
        "stage_rows",
        "stage_metadata",
        "candidate",
    ]
    changed = [
        key
        for key in immutable_inputs
        if settings.get(key) != frozen_settings.get(key)
    ]
    if changed:
        raise RuntimeError(
            f"Benchmark differs from frozen v4.0.3 inputs: {changed}"
        )
    selected = rows[rows.analysis_order.astype(int) == int(analysis_order)]
    if len(selected) != 1:
        raise RuntimeError(f"Analysis order {analysis_order} is not configured once.")
    design = selected.iloc[0]
    artifacts = load_artifacts(config, Path(settings["base_config"]))
    amendment = yaml.safe_load(Path(settings["likelihood_amendment"]).read_text())
    observations = pd.read_csv(
        Path(amendment["observation_table"]["output"]),
        usecols=required_columns(list(base["emulator"]["targets"])),
    )
    row = observations.iloc[int(design.row_index)]
    observation = build_flux_observation_v40(
        row,
        artifacts,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    posterior = VectorizedFluxPosteriorV40(observation, artifacts, config)
    return settings, config, design, NestedTarget(posterior), provenance


def summarize_samples(
    points: np.ndarray,
    weights: np.ndarray,
    parameter_names: list[str],
    target: NestedTarget,
) -> dict:
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    quantiles = np.column_stack(
        [
            weighted_quantile(points[:, index], weights, [0.16, 0.5, 0.84])
            for index in range(points.shape[1])
        ]
    )
    boundary = []
    for index, (low, high) in enumerate(target.bounds):
        tolerance = 0.01 * (high - low)
        boundary.append(
            float(
                np.sum(
                    weights
                    * (
                        (points[:, index] <= low + tolerance)
                        | (points[:, index] >= high - tolerance)
                    )
                )
            )
        )
    return {
        "parameter_names": parameter_names,
        "q16": quantiles[0].tolist(),
        "q50": quantiles[1].tolist(),
        "q84": quantiles[2].tolist(),
        "weighted_effective_sample_size": float(1.0 / np.sum(weights**2)),
        "boundary_fraction": boundary,
    }


def save_equal_samples(
    points: np.ndarray,
    weights: np.ndarray,
    count: int,
    seed: int,
    path: Path,
) -> None:
    rng = np.random.default_rng(seed)
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    indices = rng.choice(len(points), size=count, replace=True, p=weights)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, samples=np.asarray(points[indices], dtype=np.float32))
    os.replace(temporary, path)


def run_nautilus(
    target: NestedTarget,
    settings: dict,
    seed: int,
    smoke: bool,
    profile: str,
):
    from nautilus import Sampler

    if profile == "phase0":
        values = settings["benchmark"]["nautilus"].copy()
    elif profile == "selected_validation":
        values = settings["benchmark"]["selected_method_validation"][
            "nautilus"
        ].copy()
    else:
        raise ValueError(f"Unsupported benchmark profile {profile!r}.")
    if smoke:
        values.update(n_live=100, n_batch=100, n_eff=100, n_like_max=3000, timeout_seconds=300)
    sampler = Sampler(
        target.prior_transform,
        target.log_likelihood,
        n_dim=target.ndim,
        n_live=int(values["n_live"]),
        n_batch=int(values["n_batch"]),
        vectorized=True,
        pass_dict=False,
        seed=seed,
        resume=False,
    )
    completed = bool(
        sampler.run(
            f_live=float(values["f_live"]),
            n_eff=int(values["n_eff"]),
            n_like_max=int(values["n_like_max"]),
            timeout=float(values["timeout_seconds"]),
            verbose=False,
        )
    )
    points, log_weights, log_likelihood = sampler.posterior(return_as_dict=False)
    weights = np.exp(log_weights - logsumexp(log_weights))
    diagnostics = {
        "completed_declared_stopping_rule": completed,
        "likelihood_evaluations": int(sampler.n_like),
        "effective_sample_size_reported": float(sampler.n_eff),
        "log_evidence": float(sampler.log_z),
        "posterior_points": len(points),
        "maximum_log_likelihood": float(np.max(log_likelihood)),
        "settings": values,
    }
    return points, weights, diagnostics


def run_dynesty(target: NestedTarget, settings: dict, seed: int, smoke: bool):
    from dynesty import DynamicNestedSampler

    values = settings["benchmark"]["dynesty"].copy()
    if smoke:
        values.update(n_live=100, n_effective=100, maxcall=3000, dlogz_init=1.0)
    sampler = DynamicNestedSampler(
        target.log_likelihood,
        target.prior_transform,
        target.ndim,
        nlive=int(values["n_live"]),
        bound=str(values["bound"]),
        sample=str(values["sample"]),
        rstate=np.random.default_rng(seed),
    )
    sampler.run_nested(
        nlive_init=int(values["n_live"]),
        dlogz_init=float(values["dlogz_init"]),
        n_effective=int(values["n_effective"]),
        maxcall=int(values["maxcall"]),
        print_progress=False,
    )
    result = sampler.results
    weights = np.exp(result.logwt - result.logz[-1])
    weights /= weights.sum()
    diagnostics = {
        "completed_declared_stopping_rule": bool(np.sum(result.ncall) < int(values["maxcall"])),
        "likelihood_evaluations": int(np.sum(result.ncall)),
        "effective_sample_size_reported": float(1.0 / np.sum(weights**2)),
        "log_evidence": float(result.logz[-1]),
        "log_evidence_error": float(result.logzerr[-1]),
        "posterior_points": len(result.samples),
        "maximum_log_likelihood": float(np.max(result.logl)),
        "settings": values,
    }
    return np.asarray(result.samples), weights, diagnostics


def run_case(
    settings_path: Path,
    method: str,
    analysis_order: int,
    repetition: int,
    smoke: bool,
    profile: str,
) -> dict:
    settings, _, design, target, provenance = build_target(settings_path, analysis_order)
    root = Path(settings["output_root"])
    if profile == "selected_validation":
        root = root / "selected_validation"
        selected = settings["benchmark"]["selected_method_validation"]
        if method != selected["method"]:
            raise RuntimeError(
                f"Selected validation authorizes only {selected['method']!r}."
            )
        if int(analysis_order) not in {
            int(value) for value in selected["analysis_orders"]
        }:
            raise RuntimeError(
                f"Order {analysis_order} is not in selected validation."
            )
        if not 0 <= int(repetition) < int(selected["repetitions"]):
            raise RuntimeError(
                f"Repetition {repetition} is outside selected validation."
            )
    suffix = "_smoke" if smoke else ""
    stem = f"{method}_order_{analysis_order:03d}_rep_{repetition:02d}{suffix}"
    output_path = root / "cases" / f"{stem}.json"
    sample_path = root / "samples" / f"{stem}.npz"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    seed = int(settings["seed"]) + 1009 * analysis_order + 100_003 * repetition
    started = time.perf_counter()
    if method == "nautilus":
        points, weights, diagnostics = run_nautilus(
            target, settings, seed, smoke, profile
        )
    elif method == "dynesty":
        points, weights, diagnostics = run_dynesty(target, settings, seed, smoke)
    else:
        raise ValueError(f"Unsupported method {method!r}.")
    parameter_names = target.posterior.artifacts.features + ["ebv", "log_flux_scale"]
    summary = summarize_samples(points, weights, parameter_names, target)
    saved = int(settings["benchmark"]["saved_equal_weight_samples"])
    save_equal_samples(points, weights, saved, seed + 700_001, sample_path)
    result = {
        "schema_version": 1,
        "diagnostic_only": True,
        "changes_v403_gate_verdict": False,
        "method": method,
        "profile": profile,
        "analysis_order": int(analysis_order),
        "row_index": int(design.row_index),
        "stress_reason": str(design.stress_reason),
        "repetition": int(repetition),
        "smoke": bool(smoke),
        "elapsed_seconds": time.perf_counter() - started,
        "posterior": summary,
        "diagnostics": diagnostics,
        "sample_file": str(sample_path),
        "sample_file_sha256": file_sha256(sample_path),
        "provenance": {
            **provenance,
            "benchmark_settings_sha256": file_sha256(settings_path),
            "script_sha256": file_sha256(Path(__file__)),
        },
    }
    atomic_json(result, output_path)
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/sampler_benchmark_v404.yaml")
    parser.add_argument("--method", choices=["nautilus", "dynesty"], required=True)
    parser.add_argument("--analysis-order", type=int, required=True)
    parser.add_argument("--repetition", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--profile",
        choices=["phase0", "selected_validation"],
        default="phase0",
    )
    args = parser.parse_args()
    run_case(
        Path(args.config),
        args.method,
        args.analysis_order,
        args.repetition,
        args.smoke,
        args.profile,
    )


if __name__ == "__main__":
    main()
