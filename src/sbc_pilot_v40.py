"""Paired, resumable emulator-level SBC pilot for IonRad v4 candidates."""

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
from inference_sampler_v37 import one_ensemble_multimodal
from inference_sampler_v40 import VectorizedFluxPosteriorV40
from inference_v3 import extinction_k, load_artifacts, map_estimate
from inference_v40 import (
    build_flux_observation_v40,
    candidate_config,
    load_v40_amendment,
)
from provenance_v3 import atomic_replace, file_sha256
from sbc_v31 import draw_truth, emulator_prediction


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def load_settings(path: Path) -> tuple[dict, dict, dict, Path]:
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    amendment_path = Path(settings["likelihood_amendment"])
    amendment = load_v40_amendment(amendment_path)
    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    preflight = json.loads(Path(settings["sampler_preflight"]).read_text())
    diagnostic = json.loads(Path(settings["vectorization_diagnostic"]).read_text())
    if diagnostic.get("accepted_for_v40_validation") is not True:
        raise RuntimeError("The vectorized v4 likelihood was not accepted.")
    for candidate in settings["candidates"]:
        preferred = preflight["summary"][candidate][
            "preferred_for_sbc_preflight"
        ]
        if preferred != "mixed_differential_evolution":
            raise RuntimeError(f"The preregistered sampler was not preferred for {candidate}.")
    if diagnostic["provenance"]["vector_implementation_sha256"] != file_sha256(
        Path("src/inference_sampler_v40.py")
    ):
        raise RuntimeError("The vectorized likelihood changed after validation.")
    return settings, amendment, base, base_path


def configure_candidate(
    base: dict, amendment: dict, candidate: str, settings: dict
) -> dict:
    config = candidate_config(base, amendment, candidate)
    declared = settings["sampler"]
    sampler = config["inference"]["sampler"]
    sampler.update(
        {
            "walkers": int(declared["walkers"]),
            "maximum_steps": int(declared["maximum_steps"]),
            "check_interval_steps": int(declared["check_interval_steps"]),
            "minimum_steps": int(declared["minimum_steps"]),
            "burn_in_tau_multiplier": float(declared["burn_in_tau_multiplier"]),
            "minimum_postburn_tau_multiples": float(
                declared["minimum_postburn_tau_multiples"]
            ),
            "minimum_ess_per_parameter": float(
                declared["minimum_ess_per_parameter"]
            ),
            "minimum_acceptance_fraction": float(
                declared["acceptance_interval"][0]
            ),
            "maximum_acceptance_fraction": float(
                declared["acceptance_interval"][1]
            ),
            "dense_autocorr_checks_until_steps": int(
                declared["dense_autocorr_checks_until_steps"]
            ),
            "late_autocorr_check_interval_steps": int(
                declared["late_autocorr_check_interval_steps"]
            ),
            "saved_posterior_draws": int(declared["saved_posterior_draws"]),
        }
    )
    return config


def synthetic_template_row(
    physical: np.ndarray,
    ebv: float,
    log_amplitude: float,
    artifacts,
    config: dict,
    settings: dict,
) -> pd.Series:
    prediction = emulator_prediction(artifacts, physical)
    amplitude = 10.0**log_amplitude
    scales = config["inference"]["formal_error_scale_by_line"]
    synthetic = settings["synthetic_observation"]
    hb_k = float(extinction_k(np.asarray([4861.33]), config)[0])
    hb = amplitude * 10.0 ** (-0.4 * ebv * hb_k)
    row = {
        "Hb_flux": hb,
        "Hb_err": (
            hb
            / float(synthetic["hbeta_signal_to_noise"])
            / float(scales["Hb"])
        ),
    }
    means = {}
    for index, target in enumerate(artifacts.targets):
        flux_column, error_column, wavelength = TARGET_OBSERVATIONS[target]
        value = amplitude * 10.0 ** prediction[index] * 10.0 ** (
            -0.4
            * ebv
            * float(extinction_k(np.asarray([wavelength]), config)[0])
        )
        means[target] = value
        effective = max(
            float(synthetic["numerator_fractional_error"]) * abs(value),
            float(synthetic["numerator_noise_floor_relative_to_hbeta"]) * hb,
        )
        row[flux_column] = value
        row[error_column] = effective / float(scales[target])

    combined = config["inference"]["combined_likelihood_lines"][
        "OII3727sum_Hb"
    ]
    members = combined["members"]
    summed = sum(means[name] for name in members)
    effective_sum = max(
        float(synthetic["numerator_fractional_error"]) * abs(summed),
        float(synthetic["numerator_noise_floor_relative_to_hbeta"]) * hb,
    )
    component_formal = (
        effective_sum / float(combined["formal_error_scale"]) / np.sqrt(2.0)
    )
    for name in members:
        _, error_column, _ = TARGET_OBSERVATIONS[name]
        row[error_column] = component_formal
    return pd.Series(row)


def draw_synthetic_posterior(
    candidate: str,
    config: dict,
    amendment: dict,
    settings: dict,
    artifacts,
    rng: np.random.Generator,
):
    physical, ebv, log_amplitude = draw_truth(config, artifacts.features, rng)
    log_amplitude = float(settings["synthetic_observation"]["log_flux_scale"])
    row = synthetic_template_row(
        physical, ebv, log_amplitude, artifacts, config, settings
    )
    observation = build_flux_observation_v40(
        row,
        artifacts,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    truth = np.concatenate((physical, [ebv, log_amplitude]))
    template = VectorizedFluxPosteriorV40(observation, artifacts, config)
    mean = template.model_fluxes(truth)
    nominal = template._nominal_covariance(truth, mean)
    family = config["inference"]["likelihood_family"]
    if family == "gaussian":
        observed = rng.multivariate_normal(mean, nominal)
    elif family == "student_t":
        nu = float(config["inference"]["student_t_degrees_of_freedom"])
        scale = nominal * ((nu - 2.0) / nu)
        normal = rng.multivariate_normal(np.zeros(len(mean)), scale)
        observed = mean + normal / np.sqrt(rng.chisquare(nu) / nu)
    else:
        raise ValueError(family)
    generated = replace(observation, fluxes=np.asarray(observed, dtype=float))
    return VectorizedFluxPosteriorV40(generated, artifacts, config), truth


def provenance(settings_path: Path, settings: dict, amendment: dict) -> dict:
    return {
        "settings_sha256": file_sha256(settings_path),
        "base_config_sha256": file_sha256(Path(settings["base_config"])),
        "likelihood_amendment_sha256": file_sha256(
            Path(settings["likelihood_amendment"])
        ),
        "sampler_preflight_sha256": file_sha256(
            Path(settings["sampler_preflight"])
        ),
        "vectorization_diagnostic_sha256": file_sha256(
            Path(settings["vectorization_diagnostic"])
        ),
        "scalar_likelihood_sha256": file_sha256(Path("src/inference_v40.py")),
        "vector_likelihood_sha256": file_sha256(
            Path("src/inference_sampler_v40.py")
        ),
        "sampler_sha256": file_sha256(Path("src/inference_sampler_v37.py")),
        "sbc_pilot_sha256": file_sha256(Path("src/sbc_pilot_v40.py")),
        "observation_table_sha256": file_sha256(
            Path(amendment["observation_table"]["output"])
        ),
    }


def case_path(root: Path, candidate: str, case_id: int) -> Path:
    return root / "cases" / candidate / f"sbc_pilot_{case_id:04d}.json"


def run_case(settings_path: Path, candidate: str, case_id: int) -> None:
    settings, amendment, base, base_path = load_settings(settings_path)
    if candidate not in settings["candidates"]:
        raise ValueError(candidate)
    expected = int(settings["cases_per_candidate"])
    if not 0 <= case_id < expected:
        raise ValueError(case_id)
    config = configure_candidate(base, amendment, candidate, settings)
    artifacts = load_artifacts(config, base_path)
    seed = int(settings["seed"]) + case_id
    rng = np.random.default_rng(seed)
    posterior, truth = draw_synthetic_posterior(
        candidate, config, amendment, settings, artifacts, rng
    )
    started = time.perf_counter()
    record = {
        "schema_version": 1,
        "candidate": candidate,
        "case_id": case_id,
        "seed": seed,
        "status": "failed",
        "valid": False,
        "truth": truth.tolist(),
        "parameter_names": artifacts.features + ["ebv", "log_flux_scale"],
        "provenance": provenance(settings_path, settings, amendment),
    }
    try:
        map_theta, map_log_probability = map_estimate(posterior, seed + 1_000_000)
        samples, chain, diagnostics = one_ensemble_multimodal(
            posterior, map_theta, config, seed + 2_000_000
        )
        samples = np.asarray(samples, dtype=float)
        quantiles = np.quantile(
            samples, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0
        )
        retained_steps = max(
            int(config["inference"]["sampler"]["saved_posterior_draws"])
            // int(config["inference"]["sampler"]["walkers"]),
            1,
        )
        indices = np.sort(
            rng.choice(
                len(chain),
                size=retained_steps,
                replace=len(chain) < retained_steps,
            )
        )
        retained = np.asarray(chain[indices], dtype=float).reshape(
            -1, len(truth)
        )
        ranks = [
            int(np.sum(retained[:, index] < value))
            for index, value in enumerate(truth)
        ]
        age_index = artifacts.features.index("source_logAgeYr")
        z_index = artifacts.features.index("stellar_logZ_absolute")
        derived_names = list(config["inference"]["derived_source_outputs"])
        derived_samples = artifacts.source_interpolator.evaluate(
            retained[:, age_index], retained[:, z_index]
        )[derived_names].to_numpy(float)
        derived_truth = artifacts.source_interpolator.evaluate(
            np.asarray([truth[age_index]]), np.asarray([truth[z_index]])
        )[derived_names].to_numpy(float)[0]
        record.update(
            {
                "status": "success",
                "valid": bool(diagnostics["ensemble_passed"]),
                "map": map_theta.tolist(),
                "map_log_probability": float(map_log_probability),
                "q025": quantiles[0].tolist(),
                "q16": quantiles[1].tolist(),
                "q50": quantiles[2].tolist(),
                "q84": quantiles[3].tolist(),
                "q975": quantiles[4].tolist(),
                "posterior_draws": len(retained),
                "ranks": ranks,
                "covered68": (
                    (truth >= quantiles[1]) & (truth <= quantiles[3])
                ).tolist(),
                "covered95": (
                    (truth >= quantiles[0]) & (truth <= quantiles[4])
                ).tolist(),
                "derived_names": derived_names,
                "derived_truth": derived_truth.tolist(),
                "derived_ranks": [
                    int(np.sum(derived_samples[:, index] < value))
                    for index, value in enumerate(derived_truth)
                ],
                "diagnostics": diagnostics,
            }
        )
    except Exception as error:
        record["failure_reason"] = f"{type(error).__name__}: {error}"
    record["elapsed_seconds"] = time.perf_counter() - started
    path = case_path(Path(settings["output_root"]), candidate, case_id)
    atomic_json(record, path)
    print(
        f"candidate={candidate} case={case_id} status={record['status']} "
        f"valid={record['valid']}",
        flush=True,
    )
    if record["status"] != "success":
        raise SystemExit(2)


def collect_records(settings_path: Path) -> tuple[dict, dict, list[dict]]:
    settings, amendment, _, _ = load_settings(settings_path)
    expected_provenance = provenance(settings_path, settings, amendment)
    records = []
    root = Path(settings["output_root"])
    for candidate in settings["candidates"]:
        for case_id in range(int(settings["cases_per_candidate"])):
            path = case_path(root, candidate, case_id)
            if not path.is_file():
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if record.get("provenance") == expected_provenance:
                records.append(record)
    return settings, amendment, records


def summarize(settings_path: Path) -> dict:
    settings, amendment, records = collect_records(settings_path)
    expected_per = int(settings["cases_per_candidate"])
    by_candidate = {}
    for candidate in settings["candidates"]:
        chosen = [record for record in records if record["candidate"] == candidate]
        successful = [record for record in chosen if record["status"] == "success"]
        valid = [record for record in successful if record["valid"]]
        candidate_summary = {
            "expected": expected_per,
            "completed": len(chosen),
            "successful": len(successful),
            "valid": len(valid),
            "valid_fraction": len(valid) / expected_per,
            "numerical_pilot_passed": bool(
                len(successful) == expected_per
                and len(valid) / expected_per
                >= float(
                    settings["pilot_decision"][
                        "minimum_valid_fraction_per_candidate"
                    ]
                )
            ),
        }
        if valid:
            truth = np.asarray([record["truth"] for record in valid])
            q16 = np.asarray([record["q16"] for record in valid])
            q50 = np.asarray([record["q50"] for record in valid])
            q84 = np.asarray([record["q84"] for record in valid])
            q025 = np.asarray([record["q025"] for record in valid])
            q975 = np.asarray([record["q975"] for record in valid])
            names = valid[0]["parameter_names"]
            candidate_summary["descriptive_only_at_pilot_n"] = {
                name: {
                    "median_bias": float(np.median(q50[:, index] - truth[:, index])),
                    "coverage68": float(
                        np.mean(
                            (truth[:, index] >= q16[:, index])
                            & (truth[:, index] <= q84[:, index])
                        )
                    ),
                    "coverage95": float(
                        np.mean(
                            (truth[:, index] >= q025[:, index])
                            & (truth[:, index] <= q975[:, index])
                        )
                    ),
                }
                for index, name in enumerate(names)
            }
        by_candidate[candidate] = candidate_summary
    output = {
        "schema_version": 1,
        "pilot_not_a_full_sbc_gate": True,
        "coverage_and_ranks_are_descriptive_at_n8": True,
        "candidates": by_candidate,
        "provenance": provenance(settings_path, settings, amendment),
    }
    output_path = Path(settings["output_root"]) / "sbc_pilot_summary_v40.json"
    atomic_json(output, output_path)
    return output


def orchestrate(settings_path: Path) -> None:
    settings, amendment, records = collect_records(settings_path)
    expected_provenance = provenance(settings_path, settings, amendment)
    root = Path(settings["output_root"])
    log_root = root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    reusable = {
        (record["candidate"], int(record["case_id"]))
        for record in records
        if record.get("status") == "success"
        and record.get("provenance") == expected_provenance
    }
    queue = [
        (candidate, case_id)
        for candidate in settings["candidates"]
        for case_id in range(int(settings["cases_per_candidate"]))
        if (candidate, case_id) not in reusable
    ]
    total = len(settings["candidates"]) * int(settings["cases_per_candidate"])
    workers = int(settings["workers"])
    progress_path = root / "sbc_pilot_progress_v40.json"
    active = {}
    failures = []
    started = time.perf_counter()
    try:
        while queue or active:
            while queue and len(active) < workers:
                candidate, case_id = queue.pop(0)
                stdout = (
                    log_root / f"{candidate}_{case_id:04d}.out.log"
                ).open("a", encoding="utf-8")
                stderr = (
                    log_root / f"{candidate}_{case_id:04d}.err.log"
                ).open("a", encoding="utf-8")
                command = [
                    sys.executable,
                    "-u",
                    str(Path(__file__)),
                    "run-case",
                    "--config",
                    str(settings_path),
                    "--candidate",
                    candidate,
                    "--case-id",
                    str(case_id),
                ]
                environment = os.environ.copy()
                threads = str(settings["blas_threads_per_process"])
                for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                    environment[name] = threads
                process = subprocess.Popen(
                    command, stdout=stdout, stderr=stderr, env=environment
                )
                active[(candidate, case_id)] = (process, stdout, stderr)
            completed = total - len(queue) - len(active)
            atomic_json(
                {
                    "status": "running",
                    "completed": completed,
                    "total": total,
                    "active": [list(key) for key in sorted(active)],
                    "pending": len(queue),
                    "failed": len(failures),
                    "elapsed_seconds": time.perf_counter() - started,
                },
                progress_path,
            )
            time.sleep(2.0)
            for key, (process, stdout, stderr) in list(active.items()):
                returncode = process.poll()
                if returncode is None:
                    continue
                stdout.close()
                stderr.close()
                del active[key]
                if returncode:
                    failures.append({"candidate": key[0], "case_id": key[1]})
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
    result = summarize(settings_path)
    atomic_json(
        {
            "status": "complete",
            "completed": total,
            "total": total,
            "failed": 0,
            "elapsed_seconds": time.perf_counter() - started,
            "result": str(root / "sbc_pilot_summary_v40.json"),
        },
        progress_path,
    )
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "summarize", "status"):
        child = subparsers.add_parser(name)
        child.add_argument("--config", default="config/sbc_pilot_v40.yaml")
        if name == "run":
            pass
    case = subparsers.add_parser("run-case")
    case.add_argument("--config", default="config/sbc_pilot_v40.yaml")
    case.add_argument("--candidate", required=True)
    case.add_argument("--case-id", type=int, required=True)
    args = parser.parse_args()
    settings_path = Path(args.config)
    if args.command == "run":
        orchestrate(settings_path)
    elif args.command == "run-case":
        run_case(settings_path, args.candidate, args.case_id)
    elif args.command == "summarize":
        print(json.dumps(summarize(settings_path), indent=2))
    else:
        settings, _, records = collect_records(settings_path)
        print(
            json.dumps(
                {
                    "expected": len(settings["candidates"])
                    * int(settings["cases_per_candidate"]),
                    "completed": len(records),
                    "valid": sum(bool(record.get("valid")) for record in records),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
