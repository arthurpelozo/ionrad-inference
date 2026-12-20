"""Independent held-out CLOUDY recovery for the selected IonRad v4 likelihood."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import (
    HB_WAVELENGTH,
    derived_source_summary,
    extinction_k,
    load_artifacts,
    map_estimate,
    marginal_information,
    posterior_predictive_summary,
)
from inference_sampler_v37 import one_ensemble_multimodal
from inference_sampler_v40 import VectorizedFluxPosteriorV40
from inference_v40 import build_flux_observation_v40, load_v40_amendment
from provenance_v3 import atomic_replace, file_sha256
from sbc_v40 import configure_candidate, sampler_core_valid


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def load_settings(path: Path) -> tuple[dict, dict, dict, dict, Path]:
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    amendment = load_v40_amendment(Path(settings["likelihood_amendment"]))
    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    selection = yaml.safe_load(
        Path(settings["selection_policy"]).read_text(encoding="utf-8")
    )
    if selection["likelihood_decision"]["primary"] != settings["candidate"]:
        raise RuntimeError("Recovery candidate differs from the selected likelihood.")
    sbc = json.loads(Path(settings["sbc_summary"]).read_text(encoding="utf-8"))
    if sbc.get("sbc_gate_passed") is not True:
        raise RuntimeError("Full v4 SBC has not passed.")
    if sbc.get("candidate") != settings["candidate"]:
        raise RuntimeError("SBC and recovery candidates differ.")
    expected = int(settings["validation_models"]) * int(
        settings["noise_replicates_per_model"]
    )
    if expected != 256:
        raise RuntimeError("The frozen same-family recovery requires 256 cases.")
    return settings, amendment, base, selection, base_path


def provenance(settings_path: Path, settings: dict, amendment: dict) -> dict:
    return {
        "settings_sha256": file_sha256(settings_path),
        "base_config_sha256": file_sha256(Path(settings["base_config"])),
        "likelihood_amendment_sha256": file_sha256(
            Path(settings["likelihood_amendment"])
        ),
        "selection_policy_sha256": file_sha256(Path(settings["selection_policy"])),
        "sbc_summary_sha256": file_sha256(Path(settings["sbc_summary"])),
        "production_grid_sha256": file_sha256(Path(settings["production_grid"])),
        "production_manifest_sha256": file_sha256(
            Path(settings["production_manifest"])
        ),
        "scalar_likelihood_sha256": file_sha256(Path("src/inference_v40.py")),
        "vector_likelihood_sha256": file_sha256(
            Path("src/inference_sampler_v40.py")
        ),
        "sampler_sha256": file_sha256(Path("src/inference_sampler_v37.py")),
        "recovery_sha256": file_sha256(Path("src/recovery_v40.py")),
        "observation_table_sha256": file_sha256(
            Path(amendment["observation_table"]["output"])
        ),
    }


def recovery_cases(settings: dict) -> list[tuple[int, pd.Series, int]]:
    grid = pd.read_csv(settings["production_grid"])
    validation = grid[
        (grid.role == "validation")
        & (grid.validation_purpose == "posterior_recovery")
    ].reset_index(drop=True)
    count = int(settings["validation_models"])
    if len(validation) < count:
        raise RuntimeError(
            f"Need {count} held-out CLOUDY models; found {len(validation)}."
        )
    rng = np.random.default_rng(int(settings["seed"]))
    selected = validation.iloc[rng.choice(len(validation), count, replace=False)]
    cases = []
    case_id = 0
    for _, grid_row in selected.iterrows():
        for replicate in range(int(settings["noise_replicates_per_model"])):
            cases.append((case_id, grid_row, replicate))
            case_id += 1
    return cases


def base_synthetic_row(
    target_fluxes: np.ndarray,
    targets: list[str],
    config: dict,
    settings: dict,
) -> pd.Series:
    synthetic = settings["synthetic_observation"]
    scales = config["inference"]["formal_error_scale_by_line"]
    hb = float(target_fluxes[0])
    row = {
        "Hb_flux": hb,
        "Hb_err": hb
        / float(synthetic["hbeta_signal_to_noise"])
        / float(scales["Hb"]),
    }
    means = {}
    for index, target in enumerate(targets, start=1):
        value = float(target_fluxes[index])
        means[target] = value
        effective = max(
            float(synthetic["numerator_fractional_error"]) * abs(value),
            float(synthetic["numerator_noise_floor_relative_to_hbeta"]) * hb,
        )
        flux_column, error_column, _ = TARGET_OBSERVATIONS[target]
        row[flux_column] = value
        row[error_column] = effective / float(scales[target])

    combined = config["inference"]["combined_likelihood_lines"][
        "OII3727sum_Hb"
    ]
    members = list(combined["members"])
    summed = sum(means[name] for name in members)
    effective_sum = max(
        float(synthetic["numerator_fractional_error"]) * abs(summed),
        float(synthetic["numerator_noise_floor_relative_to_hbeta"]) * hb,
    )
    component_error = (
        effective_sum
        / float(combined["formal_error_scale"])
        / np.sqrt(len(members))
    )
    for name in members:
        _, error_column, _ = TARGET_OBSERVATIONS[name]
        row[error_column] = component_error
    return pd.Series(row)


def synthesize_observation(
    grid_row: pd.Series,
    artifacts,
    config: dict,
    settings: dict,
    rng: np.random.Generator,
):
    synthetic = settings["synthetic_observation"]
    physical = np.asarray([float(grid_row[name]) for name in artifacts.features])
    ebv = float(rng.uniform(*map(float, synthetic["ebv_range"])))
    log_amplitude = float(synthetic["conditional_log_flux_scale"])
    amplitude = 10.0**log_amplitude
    wavelengths = np.asarray(
        [HB_WAVELENGTH]
        + [TARGET_OBSERVATIONS[target][2] for target in artifacts.targets],
        dtype=float,
    )
    log_ratios = np.asarray(
        [float(grid_row[target]) for target in artifacts.targets], dtype=float
    )
    discrepancy = np.zeros(len(artifacts.targets), dtype=float)
    if bool(synthetic["draw_low_rank_structural_discrepancy"]):
        covariance = np.asarray(artifacts.structural_covariance, dtype=float)
        mean = -0.5 * np.log(10.0) * np.diag(covariance)
        discrepancy = rng.multivariate_normal(mean, covariance)
        log_ratios += discrepancy
    intrinsic = np.asarray([1.0, *(10.0**log_ratios)], dtype=float)
    true_fluxes = amplitude * intrinsic * 10.0 ** (
        -0.4 * ebv * extinction_k(wavelengths, config)
    )
    calibration_slope = 0.0
    if bool(synthetic["draw_wavelength_correlated_calibration_tilt"]):
        sigma = float(
            config["inference"].get("calibration_log_wavelength_tilt_sigma", 0.0)
        )
        calibration_slope = float(rng.normal(0.0, sigma))
        x = np.log(wavelengths / HB_WAVELENGTH)
        true_fluxes *= np.exp(calibration_slope * x - 0.5 * sigma**2 * x**2)

    row = base_synthetic_row(
        true_fluxes, artifacts.targets, config, settings
    )
    missing = rng.random(len(artifacts.targets)) < float(
        synthetic["missing_line_probability"]
    )
    missing_order = list(rng.permutation(np.flatnonzero(missing)))
    for target, omit in zip(artifacts.targets, missing):
        if omit:
            flux_column, error_column, _ = TARGET_OBSERVATIONS[target]
            row[flux_column] = np.nan
            row[error_column] = np.nan
    while True:
        try:
            observation = build_flux_observation_v40(
                row,
                artifacts,
                int(config["inference"]["minimum_usable_lines"]),
                config,
            )
            break
        except ValueError as error:
            if not missing_order or "likelihood fluxes" not in str(error):
                raise
            restored_index = missing_order.pop()
            target = artifacts.targets[restored_index]
            flux_column, error_column, _ = TARGET_OBSERVATIONS[target]
            complete = base_synthetic_row(
                true_fluxes, artifacts.targets, config, settings
            )
            row[flux_column] = complete[flux_column]
            row[error_column] = complete[error_column]
            missing[restored_index] = False

    observed_fluxes = rng.multivariate_normal(
        observation.fluxes, observation.covariance
    )
    attempts = 0
    while observed_fluxes[0] <= 0 and attempts < 100:
        observed_fluxes = rng.multivariate_normal(
            observation.fluxes, observation.covariance
        )
        attempts += 1
    if observed_fluxes[0] <= 0:
        raise RuntimeError("Could not generate positive observed Hbeta.")
    diagnostic_fluxes = observation.diagnostic_fluxes.copy()
    if len(diagnostic_fluxes):
        diagnostic_fluxes += rng.normal(
            0.0, np.sqrt(observation.diagnostic_variances)
        )
    generated = replace(
        observation,
        fluxes=np.asarray(observed_fluxes, dtype=float),
        diagnostic_fluxes=np.asarray(diagnostic_fluxes, dtype=float),
    )
    truth = np.concatenate((physical, [ebv, log_amplitude]))
    pattern = {
        "likelihood_fluxes_including_Hbeta": 1 + len(generated.targets),
        "missing_individual_lines": [
            target
            for target, omit in zip(artifacts.targets, missing)
            if omit
        ],
        "negative_likelihood_fluxes": int(np.sum(generated.fluxes[1:] < 0)),
        "structural_discrepancy_dex": discrepancy.tolist(),
        "calibration_tilt_slope": calibration_slope,
    }
    return VectorizedFluxPosteriorV40(generated, artifacts, config), truth, pattern


def infer_posterior(posterior, artifacts, config: dict, seed: int) -> dict:
    map_theta, map_log_probability = map_estimate(posterior, seed)
    samples, _, diagnostics = one_ensemble_multimodal(
        posterior, map_theta, config, seed + 100_003
    )
    samples = np.asarray(samples, dtype=float)
    quantiles = np.quantile(
        samples, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0
    )
    predictive = posterior_predictive_summary(
        samples, posterior, config, seed + 700_001
    )
    derived = derived_source_summary(samples, posterior)
    boundary_fraction = []
    for index, bound in enumerate(posterior.bounds):
        tolerance = 0.01 * (bound[1] - bound[0])
        boundary_fraction.append(
            float(
                np.mean(
                    (samples[:, index] <= bound[0] + tolerance)
                    | (samples[:, index] >= bound[1] - tolerance)
                )
            )
        )
    return {
        "valid": sampler_core_valid(diagnostics, samples),
        "parameter_names": artifacts.features + ["ebv", "log_flux_scale"],
        "map": map_theta.tolist(),
        "map_log_probability": float(map_log_probability),
        "q025": quantiles[0].tolist(),
        "q16": quantiles[1].tolist(),
        "q50": quantiles[2].tolist(),
        "q84": quantiles[3].tolist(),
        "q975": quantiles[4].tolist(),
        "diagnostics": diagnostics,
        "legacy_acceptance_interval_warning": not bool(
            diagnostics["acceptance_passed"]
        ),
        "information": marginal_information(samples, posterior),
        "derived_source": derived,
        "posterior_predictive": predictive,
        "boundary_fraction": boundary_fraction,
    }


def case_path(root: Path, case_id: int) -> Path:
    return root / "cases" / f"recovery_{case_id:04d}.json"


def run_case(settings_path: Path, case_id: int) -> None:
    settings, amendment, base, _, base_path = load_settings(settings_path)
    cases = recovery_cases(settings)
    if not 0 <= case_id < len(cases):
        raise ValueError(case_id)
    _, grid_row, replicate = cases[case_id]
    config = configure_candidate(base, amendment, settings)
    artifacts = load_artifacts(config, base_path)
    seed = int(settings["seed"]) + case_id
    rng = np.random.default_rng(seed)
    posterior, truth, pattern = synthesize_observation(
        grid_row, artifacts, config, settings, rng
    )
    derived_names = list(config["inference"]["derived_source_outputs"])
    derived_truth = [float(grid_row[name]) for name in derived_names]
    started = time.perf_counter()
    record = {
        "schema_version": 1,
        "case_id": case_id,
        "model_id": str(grid_row.model_id),
        "replicate": int(replicate),
        "status": "failed",
        "valid": False,
        "truth": truth.tolist(),
        "derived_names": derived_names,
        "derived_truth": derived_truth,
        "observation_pattern": pattern,
        "provenance": provenance(settings_path, settings, amendment),
    }
    try:
        result = infer_posterior(
            posterior, artifacts, config, seed + 1_000_000
        )
        record.update(
            {
                "status": "success",
                "valid": bool(result["valid"]),
                "result": result,
            }
        )
    except Exception as error:
        record["failure_reason"] = f"{type(error).__name__}: {error}"
    record["elapsed_seconds"] = time.perf_counter() - started
    atomic_json(record, case_path(Path(settings["output_root"]), case_id))
    print(
        f"case={case_id} model={record['model_id']} status={record['status']} "
        f"valid={record['valid']}",
        flush=True,
    )
    if record["status"] != "success":
        raise SystemExit(2)


def collect_records(settings_path: Path) -> tuple[dict, dict, list[dict]]:
    settings, amendment, _, _, _ = load_settings(settings_path)
    expected_provenance = provenance(settings_path, settings, amendment)
    expected = int(settings["validation_models"]) * int(
        settings["noise_replicates_per_model"]
    )
    records = []
    root = Path(settings["output_root"])
    for case_id in range(expected):
        path = case_path(root, case_id)
        if not path.is_file():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if record.get("provenance") == expected_provenance:
            records.append(record)
    return settings, amendment, records


def summarize(settings_path: Path, fail_on_gate: bool = True) -> dict:
    settings, amendment, records = collect_records(settings_path)
    expected = int(settings["validation_models"]) * int(
        settings["noise_replicates_per_model"]
    )
    successful = [record for record in records if record["status"] == "success"]
    valid = [record for record in successful if record["valid"]]
    valid_fraction = len(valid) / expected
    parameter_gates = {}
    derived_gates = {}
    if valid:
        names = valid[0]["result"]["parameter_names"]
        truth = np.asarray([record["truth"] for record in valid], dtype=float)
        arrays = {
            label: np.asarray(
                [record["result"][label] for record in valid], dtype=float
            )
            for label in ("q025", "q16", "q50", "q84", "q975")
        }
        bias = np.median(arrays["q50"] - truth, axis=0)
        coverage68 = np.mean(
            (truth >= arrays["q16"]) & (truth <= arrays["q84"]), axis=0
        )
        coverage95 = np.mean(
            (truth >= arrays["q025"]) & (truth <= arrays["q975"]), axis=0
        )
        latent = set(
            settings["gate"]["latent_source_coordinates_not_catalog_truth_gates"]
        )
        for index, name in enumerate(names):
            maximum = float(
                settings["gate"]["maximum_absolute_median_bias"][name]
            )
            required = name not in latent
            parameter_gates[name] = {
                "median_bias": float(bias[index]),
                "maximum_absolute_median_bias": maximum,
                "coverage68": float(coverage68[index]),
                "coverage95": float(coverage95[index]),
                "required_for_recovery_gate": required,
                "bias_passed": bool(abs(bias[index]) <= maximum),
                "coverage68_passed": bool(
                    float(settings["gate"]["coverage68_bounds"][0])
                    <= coverage68[index]
                    <= float(settings["gate"]["coverage68_bounds"][1])
                ),
                "coverage95_passed": bool(
                    float(settings["gate"]["coverage95_bounds"][0])
                    <= coverage95[index]
                    <= float(settings["gate"]["coverage95_bounds"][1])
                ),
            }

        derived_names = valid[0]["derived_names"]
        derived_truth = np.asarray(
            [record["derived_truth"] for record in valid], dtype=float
        )
        derived_arrays = {
            label: np.asarray(
                [record["result"]["derived_source"][label] for record in valid],
                dtype=float,
            )
            for label in ("q025", "q16", "q50", "q84", "q975")
        }
        information = [
            record["result"]["derived_source"]["information"]
            for record in valid
        ]
        for index, name in enumerate(derived_names):
            median_bias = float(
                np.median(derived_arrays["q50"][:, index] - derived_truth[:, index])
            )
            c68 = float(
                np.mean(
                    (derived_truth[:, index] >= derived_arrays["q16"][:, index])
                    & (derived_truth[:, index] <= derived_arrays["q84"][:, index])
                )
            )
            c95 = float(
                np.mean(
                    (derived_truth[:, index] >= derived_arrays["q025"][:, index])
                    & (derived_truth[:, index] <= derived_arrays["q975"][:, index])
                )
            )
            median_kl = float(
                np.median([case[index]["kl_to_prior_nats"] for case in information])
            )
            median_shrinkage = float(
                np.median([case[index]["variance_shrinkage"] for case in information])
            )
            identifiable = bool(
                median_kl
                >= float(settings["gate"]["minimum_hardness_kl_nats_to_report"])
                and median_shrinkage
                >= float(
                    settings["gate"][
                        "minimum_hardness_variance_shrinkage_to_report"
                    ]
                )
            )
            maximum = float(
                settings["gate"][
                    "maximum_absolute_median_derived_hardness_bias"
                ][name]
            )
            derived_gates[name] = {
                "median_bias": median_bias,
                "maximum_absolute_median_bias": maximum,
                "coverage68": c68,
                "coverage95": c95,
                "median_kl_to_prior_nats": median_kl,
                "median_variance_shrinkage": median_shrinkage,
                "identifiable_for_catalog_reporting": identifiable,
                "required_for_recovery_gate": identifiable,
                "bias_passed": bool(abs(median_bias) <= maximum),
                "coverage68_passed": bool(
                    float(settings["gate"]["coverage68_bounds"][0])
                    <= c68
                    <= float(settings["gate"]["coverage68_bounds"][1])
                ),
                "coverage95_passed": bool(
                    float(settings["gate"]["coverage95_bounds"][0])
                    <= c95
                    <= float(settings["gate"]["coverage95_bounds"][1])
                ),
            }
    numerical_passed = bool(
        parameter_gates
        and all(
            value[criterion]
            for value in parameter_gates.values()
            if value["required_for_recovery_gate"]
            for criterion in (
                "bias_passed",
                "coverage68_passed",
                "coverage95_passed",
            )
        )
        and derived_gates
        and all(
            value[criterion]
            for value in derived_gates.values()
            if value["required_for_recovery_gate"]
            for criterion in (
                "bias_passed",
                "coverage68_passed",
                "coverage95_passed",
            )
        )
    )
    complete = len(records) == expected and len(successful) == expected
    passed = bool(
        complete
        and valid_fraction >= float(settings["gate"]["minimum_valid_fraction"])
        and numerical_passed
    )
    output = {
        "schema_version": 1,
        "same_family_recovery_gate_passed": passed,
        "numerical_bias_and_coverage_gate_passed": numerical_passed,
        "cases_expected": expected,
        "cases_completed": len(records),
        "cases_successful": len(successful),
        "cases_valid": len(valid),
        "valid_fraction": valid_fraction,
        "bias_and_coverage_use_only_sampler_valid_cases": True,
        "legacy_acceptance_warning_count": sum(
            bool(
                record.get("result", {}).get(
                    "legacy_acceptance_interval_warning"
                )
            )
            for record in successful
        ),
        "parameter_gates": parameter_gates,
        "derived_hardness_gates": derived_gates,
        "cloudy_was_not_rerun": True,
        "provenance": provenance(settings_path, settings, amendment),
    }
    root = Path(settings["output_root"])
    atomic_json(output, root / "same_family_recovery_summary_v40.json")
    if fail_on_gate and not passed:
        raise SystemExit(2)
    return output


def orchestrate(settings_path: Path) -> None:
    settings, amendment, records = collect_records(settings_path)
    expected_provenance = provenance(settings_path, settings, amendment)
    total = int(settings["validation_models"]) * int(
        settings["noise_replicates_per_model"]
    )
    root = Path(settings["output_root"])
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    reusable = {
        int(record["case_id"])
        for record in records
        if record.get("status") == "success"
        and record.get("provenance") == expected_provenance
    }
    queue = [case_id for case_id in range(total) if case_id not in reusable]
    workers = int(settings["workers"])
    active = {}
    failures = []
    progress_path = root / "recovery_progress_v40.json"
    started = time.perf_counter()
    try:
        while queue or active:
            while queue and len(active) < workers:
                case_id = queue.pop(0)
                stdout = (logs / f"recovery_{case_id:04d}.out.log").open(
                    "a", encoding="utf-8"
                )
                stderr = (logs / f"recovery_{case_id:04d}.err.log").open(
                    "a", encoding="utf-8"
                )
                command = [
                    sys.executable,
                    "-u",
                    str(Path(__file__)),
                    "run-case",
                    "--config",
                    str(settings_path),
                    "--case-id",
                    str(case_id),
                ]
                environment = os.environ.copy()
                threads = str(settings["blas_threads_per_process"])
                for name in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                ):
                    environment[name] = threads
                process = subprocess.Popen(
                    command, stdout=stdout, stderr=stderr, env=environment
                )
                active[case_id] = (process, stdout, stderr)
            completed = total - len(queue) - len(active)
            elapsed = time.perf_counter() - started
            rate = completed / elapsed if completed and elapsed > 0 else 0.0
            atomic_json(
                {
                    "status": "running",
                    "completed": completed,
                    "total": total,
                    "active": sorted(active),
                    "pending": len(queue),
                    "failed": len(failures),
                    "elapsed_seconds": elapsed,
                    "estimated_remaining_seconds": (
                        (total - completed) / rate if rate > 0 else None
                    ),
                },
                progress_path,
            )
            time.sleep(2.0)
            for case_id, (process, stdout, stderr) in list(active.items()):
                returncode = process.poll()
                if returncode is None:
                    continue
                stdout.close()
                stderr.close()
                del active[case_id]
                if returncode:
                    failures.append(case_id)
            if failures:
                for process, stdout, stderr in active.values():
                    process.terminate()
                    process.wait()
                    stdout.close()
                    stderr.close()
                active.clear()
                atomic_json(
                    {
                        "status": "failed",
                        "completed": total - len(queue),
                        "total": total,
                        "failed_cases": failures,
                    },
                    progress_path,
                )
                raise SystemExit(2)
    except KeyboardInterrupt:
        for process, stdout, stderr in active.values():
            process.terminate()
            process.wait()
            stdout.close()
            stderr.close()
        raise
    result = summarize(settings_path, fail_on_gate=False)
    atomic_json(
        {
            "status": "complete",
            "completed": total,
            "total": total,
            "failed": 0,
            "elapsed_seconds": time.perf_counter() - started,
            "same_family_recovery_gate_passed": result[
                "same_family_recovery_gate_passed"
            ],
            "result": str(root / "same_family_recovery_summary_v40.json"),
        },
        progress_path,
    )
    print(json.dumps(result, indent=2))
    if not result["same_family_recovery_gate_passed"]:
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "summarize", "status"):
        child = subparsers.add_parser(name)
        child.add_argument("--config", default="config/recovery_v40.yaml")
    case = subparsers.add_parser("run-case")
    case.add_argument("--config", default="config/recovery_v40.yaml")
    case.add_argument("--case-id", type=int, required=True)
    args = parser.parse_args()
    settings_path = Path(args.config)
    if args.command == "run":
        orchestrate(settings_path)
    elif args.command == "run-case":
        run_case(settings_path, args.case_id)
    elif args.command == "summarize":
        print(json.dumps(summarize(settings_path), indent=2))
    else:
        settings, _, records = collect_records(settings_path)
        expected = int(settings["validation_models"]) * int(
            settings["noise_replicates_per_model"]
        )
        print(
            json.dumps(
                {
                    "expected": expected,
                    "completed": len(records),
                    "valid": sum(bool(record.get("valid")) for record in records),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
