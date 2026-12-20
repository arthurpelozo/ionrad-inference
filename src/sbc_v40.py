"""Resumable full emulator-level SBC gate for the selected v4 likelihood."""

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
from scipy.stats import kstest
import yaml

from inference_sampler_v37 import one_ensemble_multimodal
from inference_sampler_v40 import VectorizedFluxPosteriorV40
from inference_v3 import load_artifacts, map_estimate
from inference_v40 import (
    build_flux_observation_v40,
    candidate_config,
    load_v40_amendment,
)
from provenance_v3 import atomic_replace, file_sha256
from sbc_pilot_v40 import synthetic_template_row
from sbc_v31 import draw_truth, emulator_prediction


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def load_settings(path: Path) -> tuple[dict, dict, dict, dict, Path]:
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    amendment_path = Path(settings["likelihood_amendment"])
    amendment = load_v40_amendment(amendment_path)
    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    selection = yaml.safe_load(
        Path(settings["selection_policy"]).read_text(encoding="utf-8")
    )
    candidate = settings["candidate"]
    if selection["likelihood_decision"]["primary"] != candidate:
        raise RuntimeError("Full SBC candidate differs from the frozen selection policy.")
    if selection["required_next_gate"]["emulator_level_SBC_cases"] != int(
        settings["cases"]
    ):
        raise RuntimeError("Full SBC case count differs from the frozen policy.")
    preflight = json.loads(Path(settings["sampler_preflight"]).read_text())
    preferred = preflight["summary"][candidate]["preferred_for_sbc_preflight"]
    if preferred != "mixed_differential_evolution":
        raise RuntimeError("The selected sampler did not pass its preflight.")
    diagnostic = json.loads(Path(settings["vectorization_diagnostic"]).read_text())
    if diagnostic.get("accepted_for_v40_validation") is not True:
        raise RuntimeError("The vectorized v4 likelihood was not accepted.")
    if diagnostic["provenance"]["vector_implementation_sha256"] != file_sha256(
        Path("src/inference_sampler_v40.py")
    ):
        raise RuntimeError("The vectorized likelihood changed after validation.")
    return settings, amendment, base, selection, base_path


def configure_candidate(base: dict, amendment: dict, settings: dict) -> dict:
    config = candidate_config(base, amendment, settings["candidate"])
    declared = settings["sampler"]
    sampler = config["inference"]["sampler"]
    acceptance = declared["diagnostic_acceptance_interval"]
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
            # The sampler reports this legacy interval, but full-SBC validity is
            # based on IAT/ESS and finiteness, as frozen in the selection policy.
            "minimum_acceptance_fraction": float(acceptance[0]),
            "maximum_acceptance_fraction": float(acceptance[1]),
            "dense_autocorr_checks_until_steps": int(
                declared["dense_autocorr_checks_until_steps"]
            ),
            "late_autocorr_check_interval_steps": int(
                declared["late_autocorr_check_interval_steps"]
            ),
            "saved_posterior_draws": int(declared["posterior_rank_draws"]),
        }
    )
    return config


def sampler_core_valid(diagnostics: dict, samples: np.ndarray) -> bool:
    acceptance = float(diagnostics.get("acceptance_fraction", np.nan))
    tau = np.asarray(diagnostics.get("tau", []), dtype=float)
    ess = np.asarray(diagnostics.get("ess", []), dtype=float)
    return bool(
        diagnostics.get("iat_ess_converged")
        and samples.ndim == 2
        and samples.shape[0] > 0
        and np.isfinite(samples).all()
        and tau.size > 0
        and ess.size == tau.size
        and np.isfinite(tau).all()
        and np.isfinite(ess).all()
        and 0.0 < acceptance < 1.0
    )


def approximately_independent_rank_draws(
    chain: np.ndarray,
    diagnostics: dict,
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, int]:
    """Thin the post-burn chain by max(IAT) before selecting fixed rank draws."""
    tau = np.asarray(diagnostics["tau"], dtype=float)
    thin = max(1, int(np.ceil(np.max(tau))))
    offset = int(rng.integers(0, min(thin, len(chain))))
    pool = np.asarray(chain[offset::thin], dtype=float).reshape(
        -1, chain.shape[-1]
    )
    if len(pool) < count:
        raise RuntimeError(
            f"Only {len(pool)} IAT-thinned draws are available; {count} required."
        )
    indices = rng.choice(len(pool), size=count, replace=False)
    return pool[indices], thin, len(pool)


def draw_synthetic_posterior(
    config: dict,
    amendment: dict,
    settings: dict,
    artifacts,
    rng: np.random.Generator,
):
    physical, ebv, _ = draw_truth(config, artifacts.features, rng)
    log_amplitude = float(
        settings["synthetic_observation"]["conditional_log_flux_scale"]
    )
    template_settings = {
        "synthetic_observation": settings["synthetic_observation"]
    }
    row = synthetic_template_row(
        physical,
        ebv,
        log_amplitude,
        artifacts,
        config,
        template_settings,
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
    covariance = template._nominal_covariance(truth, mean)
    observed = rng.multivariate_normal(mean, covariance)
    generated = replace(observation, fluxes=np.asarray(observed, dtype=float))
    return VectorizedFluxPosteriorV40(generated, artifacts, config), truth


def provenance(settings_path: Path, settings: dict, amendment: dict) -> dict:
    return {
        "settings_sha256": file_sha256(settings_path),
        "base_config_sha256": file_sha256(Path(settings["base_config"])),
        "likelihood_amendment_sha256": file_sha256(
            Path(settings["likelihood_amendment"])
        ),
        "selection_policy_sha256": file_sha256(Path(settings["selection_policy"])),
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
        "synthetic_helper_sha256": file_sha256(Path("src/sbc_pilot_v40.py")),
        "sbc_sha256": file_sha256(Path("src/sbc_v40.py")),
        "observation_table_sha256": file_sha256(
            Path(amendment["observation_table"]["output"])
        ),
    }


def case_path(root: Path, case_id: int) -> Path:
    return root / "cases" / f"sbc_{case_id:04d}.json"


def run_case(settings_path: Path, case_id: int) -> None:
    settings, amendment, base, _, base_path = load_settings(settings_path)
    expected = int(settings["cases"])
    if not 0 <= case_id < expected:
        raise ValueError(case_id)
    config = configure_candidate(base, amendment, settings)
    artifacts = load_artifacts(config, base_path)
    seed = int(settings["seed"]) + case_id
    rng = np.random.default_rng(seed)
    posterior, truth = draw_synthetic_posterior(
        config, amendment, settings, artifacts, rng
    )
    started = time.perf_counter()
    record = {
        "schema_version": 1,
        "candidate": settings["candidate"],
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
        chain = np.asarray(chain, dtype=float)
        quantiles = np.quantile(
            samples, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0
        )
        rank_draws, rank_thin, rank_pool_size = approximately_independent_rank_draws(
            chain,
            diagnostics,
            int(settings["sampler"]["posterior_rank_draws"]),
            rng,
        )
        ranks = [
            int(np.sum(rank_draws[:, index] < value))
            for index, value in enumerate(truth)
        ]
        age_index = artifacts.features.index("source_logAgeYr")
        z_index = artifacts.features.index("stellar_logZ_absolute")
        derived_names = list(config["inference"]["derived_source_outputs"])
        derived_samples = artifacts.source_interpolator.evaluate(
            samples[:, age_index], samples[:, z_index]
        )[derived_names].to_numpy(float)
        derived_rank_draws = artifacts.source_interpolator.evaluate(
            rank_draws[:, age_index], rank_draws[:, z_index]
        )[derived_names].to_numpy(float)
        derived_truth = artifacts.source_interpolator.evaluate(
            np.asarray([truth[age_index]]), np.asarray([truth[z_index]])
        )[derived_names].to_numpy(float)[0]
        derived_quantiles = np.quantile(
            derived_samples, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0
        )
        valid = sampler_core_valid(diagnostics, samples)
        record.update(
            {
                "status": "success",
                "valid": valid,
                "legacy_acceptance_interval_warning": not bool(
                    diagnostics["acceptance_passed"]
                ),
                "map": map_theta.tolist(),
                "map_log_probability": float(map_log_probability),
                "q025": quantiles[0].tolist(),
                "q16": quantiles[1].tolist(),
                "q50": quantiles[2].tolist(),
                "q84": quantiles[3].tolist(),
                "q975": quantiles[4].tolist(),
                "posterior_rank_draws": len(rank_draws),
                "rank_thinning_steps": rank_thin,
                "rank_pool_size": rank_pool_size,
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
                    int(np.sum(derived_rank_draws[:, index] < value))
                    for index, value in enumerate(derived_truth)
                ],
                "derived_covered68": (
                    (derived_truth >= derived_quantiles[1])
                    & (derived_truth <= derived_quantiles[3])
                ).tolist(),
                "derived_covered95": (
                    (derived_truth >= derived_quantiles[0])
                    & (derived_truth <= derived_quantiles[4])
                ).tolist(),
                "diagnostics": diagnostics,
            }
        )
    except Exception as error:
        record["failure_reason"] = f"{type(error).__name__}: {error}"
    record["elapsed_seconds"] = time.perf_counter() - started
    atomic_json(record, case_path(Path(settings["output_root"]), case_id))
    print(
        f"case={case_id} status={record['status']} valid={record['valid']}",
        flush=True,
    )
    if record["status"] != "success":
        raise SystemExit(2)


def collect_records(settings_path: Path) -> tuple[dict, dict, list[dict]]:
    settings, amendment, _, _, _ = load_settings(settings_path)
    expected_provenance = provenance(settings_path, settings, amendment)
    records = []
    root = Path(settings["output_root"])
    for case_id in range(int(settings["cases"])):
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


def metric_summary(
    names: list[str],
    ranks: np.ndarray,
    draws: np.ndarray,
    coverage68: np.ndarray,
    coverage95: np.ndarray,
    settings: dict,
) -> dict:
    normalized = (ranks + 0.5) / (draws[:, None] + 1.0)
    pvalues = np.asarray(
        [kstest(normalized[:, index], "uniform").pvalue for index in range(len(names))]
    )
    gate = settings["gate"]
    passed = (
        (pvalues >= float(gate["minimum_rank_uniformity_pvalue"]))
        & (coverage68 >= float(gate["coverage68_bounds"][0]))
        & (coverage68 <= float(gate["coverage68_bounds"][1]))
        & (coverage95 >= float(gate["coverage95_bounds"][0]))
        & (coverage95 <= float(gate["coverage95_bounds"][1]))
    )
    return {
        name: {
            "rank_uniformity_pvalue": float(pvalues[index]),
            "coverage68": float(coverage68[index]),
            "coverage95": float(coverage95[index]),
            "passed": bool(passed[index]),
        }
        for index, name in enumerate(names)
    }


def summarize(settings_path: Path, fail_on_gate: bool = True) -> dict:
    settings, amendment, records = collect_records(settings_path)
    expected = int(settings["cases"])
    successful = [record for record in records if record["status"] == "success"]
    valid = [record for record in successful if record["valid"]]
    valid_fraction = len(valid) / expected
    complete = len(records) == expected and len(successful) == expected
    if valid:
        names = valid[0]["parameter_names"]
        indices = {name: index for index, name in enumerate(names)}
        formal_names = list(settings["gate"]["formal_parameter_names"])
        formal_indices = [indices[name] for name in formal_names]
        ranks_all = np.asarray([record["ranks"] for record in valid], dtype=float)
        draws = np.asarray(
            [record["posterior_rank_draws"] for record in valid], dtype=float
        )
        covered68_all = np.asarray(
            [record["covered68"] for record in valid], dtype=float
        )
        covered95_all = np.asarray(
            [record["covered95"] for record in valid], dtype=float
        )
        parameters = metric_summary(
            formal_names,
            ranks_all[:, formal_indices],
            draws,
            covered68_all[:, formal_indices].mean(axis=0),
            covered95_all[:, formal_indices].mean(axis=0),
            settings,
        )
        nuisance_names = list(settings["gate"]["nuisance_diagnostic_names"])
        nuisance_indices = [indices[name] for name in nuisance_names]
        nuisance = metric_summary(
            nuisance_names,
            ranks_all[:, nuisance_indices],
            draws,
            covered68_all[:, nuisance_indices].mean(axis=0),
            covered95_all[:, nuisance_indices].mean(axis=0),
            settings,
        )
        derived_names = valid[0]["derived_names"]
        derived_ranks = np.asarray(
            [record["derived_ranks"] for record in valid], dtype=float
        )
        derived_coverage68 = np.asarray(
            [record["derived_covered68"] for record in valid], dtype=float
        ).mean(axis=0)
        derived_coverage95 = np.asarray(
            [record["derived_covered95"] for record in valid], dtype=float
        ).mean(axis=0)
        derived = metric_summary(
            derived_names,
            derived_ranks,
            draws,
            derived_coverage68,
            derived_coverage95,
            settings,
        )
    else:
        parameters, nuisance, derived = {}, {}, {}
    formal_metrics_pass = bool(
        parameters
        and all(item["passed"] for item in parameters.values())
        and derived
        and all(item["passed"] for item in derived.values())
    )
    passed = bool(
        complete
        and valid_fraction >= float(settings["gate"]["minimum_valid_fraction"])
        and formal_metrics_pass
    )
    output = {
        "schema_version": 1,
        "sbc_gate_passed": passed,
        "candidate": settings["candidate"],
        "cases_expected": expected,
        "cases_completed": len(records),
        "cases_successful": len(successful),
        "cases_valid": len(valid),
        "valid_fraction": valid_fraction,
        "legacy_acceptance_warning_count": sum(
            bool(record.get("legacy_acceptance_interval_warning"))
            for record in successful
        ),
        "parameters": parameters,
        "derived_hardness": derived,
        "conditional_amplitude_diagnostic_not_a_formal_gate": nuisance,
        "layers_still_required_after_this_gate": [
            "independent same-family CLOUDY recovery",
            "out-of-family physical, DIG, and multi-HII recovery",
            "exact staged real-galaxy inference and selection-forward validation",
        ],
        "provenance": provenance(settings_path, settings, amendment),
    }
    output_path = Path(settings["output_root"]) / "sbc_summary_v40.json"
    atomic_json(output, output_path)
    if fail_on_gate and not passed:
        raise SystemExit(2)
    return output


def orchestrate(settings_path: Path) -> None:
    settings, amendment, records = collect_records(settings_path)
    expected_provenance = provenance(settings_path, settings, amendment)
    root = Path(settings["output_root"])
    log_root = root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    reusable = {
        int(record["case_id"])
        for record in records
        if record.get("status") == "success"
        and record.get("provenance") == expected_provenance
    }
    queue = [case_id for case_id in range(int(settings["cases"])) if case_id not in reusable]
    total = int(settings["cases"])
    workers = int(settings["workers"])
    progress_path = root / "sbc_progress_v40.json"
    active = {}
    failures = []
    started = time.perf_counter()
    try:
        while queue or active:
            while queue and len(active) < workers:
                case_id = queue.pop(0)
                stdout = (log_root / f"sbc_{case_id:04d}.out.log").open(
                    "a", encoding="utf-8"
                )
                stderr = (log_root / f"sbc_{case_id:04d}.err.log").open(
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
            rate = completed / elapsed if elapsed > 0 and completed else 0.0
            eta = (total - completed) / rate if rate > 0 else None
            atomic_json(
                {
                    "status": "running",
                    "completed": completed,
                    "total": total,
                    "active": sorted(active),
                    "pending": len(queue),
                    "failed": len(failures),
                    "elapsed_seconds": elapsed,
                    "estimated_remaining_seconds": eta,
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
            "sbc_gate_passed": result["sbc_gate_passed"],
            "result": str(root / "sbc_summary_v40.json"),
        },
        progress_path,
    )
    print(json.dumps(result, indent=2))
    if not result["sbc_gate_passed"]:
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "summarize", "status"):
        child = subparsers.add_parser(name)
        child.add_argument("--config", default="config/sbc_v40.yaml")
    case = subparsers.add_parser("run-case")
    case.add_argument("--config", default="config/sbc_v40.yaml")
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
        print(
            json.dumps(
                {
                    "expected": int(settings["cases"]),
                    "completed": len(records),
                    "valid": sum(bool(record.get("valid")) for record in records),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
