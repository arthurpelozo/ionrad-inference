"""Run a small exact Nautilus comparison of the v4.0.7/v4.0.8 DIG models."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import erf, erfinv
import yaml

from benchmark_samplers_v404 import (
    run_nautilus,
    save_equal_samples,
    summarize_samples,
    weighted_quantile,
)
from inference_sampler_dig import (
    VectorizedFluxPosteriorV407,
    VectorizedFluxPosteriorV408,
)
from inference_v406 import load_v406
from inference_v407 import load_v407
from inference_v408 import load_v408
from provenance_v3 import file_sha256
from run_sii_exact_pilot_v406 import posterior_predictive_summary
from screen_dig_fraction_v407 import load_context as load_screen_v407
from screen_dig_fraction_v407 import make_posterior as make_scalar_v407
from screen_dig_fraction_v407 import stable_seed
from screen_dig_only_v408 import atomic_json


class NestedTargetDIG:
    """Normalized bounded prior transform plus pure likelihood for Nautilus."""

    def __init__(self, posterior):
        self.posterior = posterior
        self.bounds = np.asarray(posterior.bounds, dtype=float)
        self.ndim = len(self.bounds)
        self.ebv_index = self.ndim - 2
        self.fdig_index = int(posterior.fdig_index)
        self.ebv_sigma = float(
            posterior.config["inference"]["ebv_halfnormal_sigma"]
        )
        self.fdig_sigma = float(posterior.fdig_sigma)
        self.sii_index = (
            int(posterior.sii_parameter_index)
            if hasattr(posterior, "sii_parameter_index")
            else None
        )
        self.sii_mean = (
            float(posterior.sii_settings.get("prior_mean_dex", 0.0))
            if self.sii_index is not None
            else None
        )
        self.sii_sigma = (
            float(posterior.sii_sigma_dex)
            if self.sii_index is not None
            else None
        )
        sensitivity = posterior.config["inference"].get(
            "prior_sensitivity_normal"
        )
        if sensitivity:
            raise RuntimeError("The DIG exact pilot does not support sensitivity priors.")

    @staticmethod
    def _halfnormal_transform(unit, low, high, sigma):
        scale = sigma * np.sqrt(2.0)
        cdf_low = erf(low / scale)
        cdf_high = erf(high / scale)
        probability = cdf_low + unit * (cdf_high - cdf_low)
        return scale * erfinv(probability)

    @staticmethod
    def _normal_transform(unit, low, high, mean, sigma):
        scale = sigma * np.sqrt(2.0)
        cdf_low = 0.5 * (1.0 + erf((low - mean) / scale))
        cdf_high = 0.5 * (1.0 + erf((high - mean) / scale))
        probability = cdf_low + unit * (cdf_high - cdf_low)
        return mean + scale * erfinv(2.0 * probability - 1.0)

    def prior_transform(self, unit: np.ndarray) -> np.ndarray:
        unit = np.asarray(unit, dtype=float)
        transformed = self.bounds[:, 0] + unit * (
            self.bounds[:, 1] - self.bounds[:, 0]
        )
        low, high = self.bounds[self.ebv_index]
        transformed[..., self.ebv_index] = self._halfnormal_transform(
            unit[..., self.ebv_index], low, high, self.ebv_sigma
        )
        low, high = self.bounds[self.fdig_index]
        transformed[..., self.fdig_index] = self._halfnormal_transform(
            unit[..., self.fdig_index], low, high, self.fdig_sigma
        )
        if self.sii_index is not None:
            low, high = self.bounds[self.sii_index]
            transformed[..., self.sii_index] = self._normal_transform(
                unit[..., self.sii_index],
                low,
                high,
                self.sii_mean,
                self.sii_sigma,
            )
        return transformed

    def log_prior_kernel(self, theta: np.ndarray):
        theta = np.asarray(theta, dtype=float)
        value = -0.5 * (theta[..., self.ebv_index] / self.ebv_sigma) ** 2
        value -= 0.5 * (theta[..., self.fdig_index] / self.fdig_sigma) ** 2
        if self.sii_index is not None:
            value -= 0.5 * (
                (theta[..., self.sii_index] - self.sii_mean) / self.sii_sigma
            ) ** 2
        return value

    def log_likelihood(self, theta: np.ndarray):
        theta = np.asarray(theta, dtype=float)
        result = self.posterior(theta) - self.log_prior_kernel(theta)
        return float(result) if theta.ndim == 1 else result


def context(settings_path: Path):
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    screen_path = Path(settings["screen_v407"])
    screen = load_screen_v407(screen_path)
    screen_settings, cases, base_path, _, config, amendment406, amendment407 = screen
    available = {case["case_id"]: case for case in cases}
    declared = [str(case_id) for case_id in settings["cases"]]
    missing = sorted(set(declared) - set(available))
    if missing:
        raise RuntimeError(f"Exact-pilot cases absent from the frozen screen: {missing}.")
    if len(declared) != len(set(declared)):
        raise RuntimeError("Duplicate exact-pilot cases are not allowed.")
    selected = [available[case_id] for case_id in declared]
    amendment408 = load_v408(Path(settings["likelihood_amendment_v408"]))
    return (
        settings,
        screen_settings,
        selected,
        base_path,
        config,
        amendment406,
        amendment407,
        amendment408,
    )


def provenance(settings_path: Path, settings: dict) -> dict:
    paths = {
        "settings": settings_path,
        "base_config": Path(settings["base_config"]),
        "likelihood_v405": Path(settings["likelihood_amendment_v405"]),
        "likelihood_v406": Path(settings["likelihood_amendment_v406"]),
        "likelihood_v407": Path(settings["likelihood_amendment_v407"]),
        "likelihood_v408": Path(settings["likelihood_amendment_v408"]),
        "screen_v407": Path(settings["screen_v407"]),
        "screen_v408": Path(settings["screen_v408"]),
        "sampler": Path("src/inference_sampler_dig.py"),
        "runner": Path(__file__),
    }
    return {f"{name}_sha256": file_sha256(path) for name, path in paths.items()}


def output_path(root: Path, case_id: str, candidate: str) -> Path:
    return root / "cases" / f"{case_id}_{candidate}.json"


def build_target(settings_path: Path, candidate: str, case_id: str):
    (
        settings,
        screen_settings,
        cases,
        base_path,
        config,
        amendment406,
        amendment407,
        amendment408,
    ) = context(settings_path)
    if candidate not in settings["candidates"]:
        raise ValueError(f"Candidate {candidate!r} is not declared.")
    case = {value["case_id"]: value for value in cases}[case_id]
    scalar, truth, calibration_slope = make_scalar_v407(
        case,
        screen_settings,
        base_path,
        config,
        amendment406,
        amendment407,
    )
    if candidate == "dig_plus_sii_v407":
        posterior = VectorizedFluxPosteriorV407(
            scalar.observation,
            scalar.artifacts,
            scalar.config,
            scalar.sii_settings,
            scalar.sii_sigma_dex,
            scalar.dig_settings,
            scalar.dig_transform,
        )
    elif candidate == "dig_only_v408":
        posterior = VectorizedFluxPosteriorV408(
            scalar.observation,
            scalar.artifacts,
            scalar.config,
            amendment408["dig_fraction_nuisance"],
            amendment408["dig_component_transform"],
        )
    else:
        raise ValueError(candidate)
    return settings, case, truth, calibration_slope, NestedTargetDIG(posterior)


def vectorization_check(
    target: NestedTargetDIG,
    seed: int,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> dict:
    rng = np.random.default_rng(seed)
    unit = rng.uniform(1e-4, 1.0 - 1e-4, size=(16, target.ndim))
    points = target.prior_transform(unit)
    batch = np.asarray(target.posterior(points), dtype=float)
    scalar = np.asarray([target.posterior(point) for point in points], dtype=float)
    difference = np.abs(batch - scalar)
    maximum = float(np.max(difference))
    relative = float(
        np.max(difference / np.maximum(1.0, np.maximum(np.abs(batch), np.abs(scalar))))
    )
    passed = bool(
        np.isfinite(maximum)
        and np.isfinite(relative)
        and (
            maximum <= absolute_tolerance
            or relative <= relative_tolerance
        )
    )
    if not passed:
        raise RuntimeError(
            "Scalar/vector mismatch exceeds both tolerances: "
            f"absolute={maximum} (limit={absolute_tolerance}), "
            f"relative={relative} (limit={relative_tolerance})."
        )
    return {
        "points": len(points),
        "maximum_absolute_difference": maximum,
        "maximum_relative_difference": relative,
        "maximum_absolute_allowed": float(absolute_tolerance),
        "maximum_relative_allowed": float(relative_tolerance),
        "passed": passed,
    }


def run_case(settings_path: Path, candidate: str, case_id: str) -> dict:
    settings, case, truth, calibration_slope, target = build_target(
        settings_path, candidate, case_id
    )
    seed = stable_seed(
        int(settings["seed"]), f"{case_id}:{candidate}"
    )
    check = vectorization_check(
        target,
        seed,
        float(settings["maximum_batch_scalar_log_probability_difference"]),
        float(
            settings[
                "maximum_batch_scalar_log_probability_relative_difference"
            ]
        ),
    )
    started = time.perf_counter()
    points, weights, diagnostics = run_nautilus(
        target, settings, seed, False, "selected_validation"
    )
    names = target.posterior.parameter_names
    summary = summarize_samples(points, weights, names, target)
    normalized = np.asarray(weights, dtype=float) / np.sum(weights)
    q025_q975 = np.column_stack(
        [
            weighted_quantile(points[:, index], normalized, [0.025, 0.975])
            for index in range(points.shape[1])
        ]
    )
    summary["q025"] = q025_q975[0].tolist()
    summary["q975"] = q025_q975[1].tolist()
    predictive = posterior_predictive_summary(
        target,
        points,
        weights,
        int(settings["posterior_predictive_draws"]),
        seed + 700001,
    )
    root = Path(settings["output_root"])
    sample_path = root / "samples" / f"{case_id}_{candidate}.npz"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    save_equal_samples(
        points,
        weights,
        int(settings["saved_equal_weight_samples"]),
        seed + 900001,
        sample_path,
    )
    result = {
        "schema_version": 1,
        "diagnostic_only": True,
        "candidate": candidate,
        "case_id": case_id,
        "family": case["family"],
        "variant_id": case["variant_id"],
        "status": "success",
        "elapsed_seconds": time.perf_counter() - started,
        "truth": truth,
        "calibration_tilt_slope": calibration_slope,
        "vectorization_check": check,
        "posterior": summary,
        "posterior_predictive": predictive,
        "diagnostics": diagnostics,
        "sample_file": str(sample_path),
        "sample_file_sha256": file_sha256(sample_path),
        "provenance": provenance(settings_path, settings),
    }
    atomic_json(result, output_path(root, case_id, candidate))
    return result


def current_records(settings_path: Path):
    settings, _, cases, _, _, _, _, _ = context(settings_path)
    expected = provenance(settings_path, settings)
    records = []
    for case in cases:
        for candidate in settings["candidates"]:
            path = output_path(Path(settings["output_root"]), case["case_id"], candidate)
            if not path.is_file():
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if record.get("provenance") == expected:
                records.append(record)
    return settings, cases, expected, records


def status(settings_path: Path) -> dict:
    settings, cases, _, records = current_records(settings_path)
    expected = len(cases) * len(settings["candidates"])
    successful = [record for record in records if record.get("status") == "success"]
    elapsed = [float(record["elapsed_seconds"]) for record in successful]
    return {
        "expected": expected,
        "completed": len(records),
        "successful": len(successful),
        "failed": len(records) - len(successful),
        "remaining": expected - len(records),
        "median_case_seconds": float(np.median(elapsed)) if elapsed else None,
        "output_root": settings["output_root"],
    }


def run_all(settings_path: Path) -> None:
    settings, cases, expected, records = current_records(settings_path)
    completed = {
        (record["case_id"], record["candidate"])
        for record in records
        if record.get("status") == "success" and record.get("provenance") == expected
    }
    tasks = [
        (case["case_id"], candidate)
        for case in cases
        for candidate in settings["candidates"]
        if (case["case_id"], candidate) not in completed
    ]
    root = Path(settings["output_root"])
    progress_path = root / "dig_exact_pilot_progress_v409.json"
    started = time.perf_counter()
    atomic_json({"status": "running", **status(settings_path)}, progress_path)
    thread_names = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]
    previous = {name: os.environ.get(name) for name in thread_names}
    for name in thread_names:
        os.environ[name] = "1"
    try:
        with ProcessPoolExecutor(
            max_workers=int(settings["maximum_parallel_jobs"]),
            max_tasks_per_child=1,
        ) as executor:
            futures = {
                executor.submit(run_case, settings_path, candidate, case_id): (
                    case_id,
                    candidate,
                )
                for case_id, candidate in tasks
            }
            for future in as_completed(futures):
                case_id, candidate = futures[future]
                try:
                    result = future.result()
                    state = result["status"]
                except Exception as error:
                    state = "failed"
                    atomic_json(
                        {
                            "schema_version": 1,
                            "diagnostic_only": True,
                            "case_id": case_id,
                            "candidate": candidate,
                            "status": "failed",
                            "failure_reason": f"{type(error).__name__}: {error}",
                            "provenance": expected,
                        },
                        output_path(root, case_id, candidate),
                    )
                current = status(settings_path)
                atomic_json(
                    {
                        "status": "running",
                        **current,
                        "elapsed_seconds": time.perf_counter() - started,
                        "last_case_id": case_id,
                        "last_candidate": candidate,
                    },
                    progress_path,
                )
                print(
                    f"case={case_id} candidate={candidate} status={state} "
                    f"completed={current['completed']}/{current['expected']}",
                    flush=True,
                )
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    final = status(settings_path)
    atomic_json(
        {
            "status": "complete" if final["remaining"] == 0 else "partial",
            **final,
            "elapsed_seconds": time.perf_counter() - started,
        },
        progress_path,
    )


def summarize(settings_path: Path) -> dict:
    settings, cases, expected, records = current_records(settings_path)
    total = len(cases) * len(settings["candidates"])
    if len(records) != total or any(record.get("status") != "success" for record in records):
        raise RuntimeError(f"Exact DIG pilot is incomplete or failed: {len(records)}/{total}.")
    primary = ["oh12", "logU", "logNO", "ebv"]
    result = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "diagnostic_only": True,
        "cases": len(cases),
        "fits": len(records),
        "candidate_metrics": {},
        "production_authorized": False,
        "independent_confirmation_required": True,
        "provenance": expected,
    }
    for candidate in settings["candidates"]:
        selected = [record for record in records if record["candidate"] == candidate]
        by_family = {}
        for family in ("same_family", "DIG"):
            family_records = [record for record in selected if record["family"] == family]
            metrics = {}
            for name in primary:
                biases, widths68, covered68, covered95 = [], [], [], []
                for record in family_records:
                    posterior = record["posterior"]
                    index = posterior["parameter_names"].index(name)
                    truth = float(record["truth"][name])
                    q025 = float(posterior["q025"][index])
                    q16 = float(posterior["q16"][index])
                    q50 = float(posterior["q50"][index])
                    q84 = float(posterior["q84"][index])
                    q975 = float(posterior["q975"][index])
                    biases.append(q50 - truth)
                    widths68.append(q84 - q16)
                    covered68.append(q16 <= truth <= q84)
                    covered95.append(q025 <= truth <= q975)
                metrics[name] = {
                    "median_bias": float(np.median(biases)),
                    "median_absolute_bias": float(np.median(np.abs(biases))),
                    "median_68pct_width": float(np.median(widths68)),
                    "coverage68": int(np.sum(covered68)),
                    "coverage95": int(np.sum(covered95)),
                    "cases": len(family_records),
                }
            fdig = []
            fdig_coverage95 = []
            for record in family_records:
                posterior = record["posterior"]
                index = posterior["parameter_names"].index("fDIG")
                truth = 0.4 if family == "DIG" else 0.0
                fdig.append(float(posterior["q50"][index]))
                fdig_coverage95.append(
                    float(posterior["q025"][index])
                    <= truth
                    <= float(posterior["q975"][index])
                )
            metrics["fDIG"] = {
                "median_posterior_median": float(np.median(fdig)),
                "coverage95": int(np.sum(fdig_coverage95)),
                "cases": len(family_records),
            }
            by_family[family] = metrics
        result["candidate_metrics"][candidate] = by_family
    root = Path(settings["output_root"])
    atomic_json(result, root / "dig_exact_pilot_summary_v409.json")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "case", "run", "status", "summarize"))
    parser.add_argument("--config", default="config/dig_exact_pilot_v409.yaml")
    parser.add_argument("--candidate")
    parser.add_argument("--case-id")
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "preflight":
        settings, cases, _, records = current_records(path)
        print(
            json.dumps(
                {
                    "passed": True,
                    "cases": len(cases),
                    "candidates": settings["candidates"],
                    "existing_records": len(records),
                    "output_root": settings["output_root"],
                },
                indent=2,
            )
        )
    elif args.action == "case":
        if args.candidate is None or args.case_id is None:
            parser.error("case requires --candidate and --case-id")
        print(json.dumps(run_case(path, args.candidate, args.case_id), indent=2))
    elif args.action == "run":
        run_all(path)
    elif args.action == "status":
        print(json.dumps(status(path), indent=2))
    else:
        summarize(path)


if __name__ == "__main__":
    main()
