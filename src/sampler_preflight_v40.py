"""Fixed-budget, checkpointed sampler comparison for the v4 candidates."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from inference_sampler_v34 import one_ensemble_vectorized
from inference_sampler_v37 import one_ensemble_multimodal
from inference_sampler_v40 import VectorizedFluxPosteriorV40
from inference_v3 import load_artifacts
from inference_v40 import (
    build_flux_observation_v40,
    candidate_config,
    load_v40_amendment,
)
from provenance_v3 import atomic_replace, file_sha256


_CONTEXT = None


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def initialize_worker(preflight_path: str) -> None:
    global _CONTEXT
    preflight = yaml.safe_load(Path(preflight_path).read_text(encoding="utf-8"))
    amendment_path = Path(preflight["likelihood_amendment"])
    amendment = load_v40_amendment(amendment_path)
    base_path = Path(preflight["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    artifacts = load_artifacts(base, base_path)
    frame = pd.read_csv(amendment["observation_table"]["output"])
    screen = json.loads(Path(preflight["map_screen"]).read_text(encoding="utf-8"))
    maps = {
        (record["candidate"], int(record["row_index"])): np.asarray(
            record["map"], dtype=float
        )
        for record in screen["records"]
    }
    _CONTEXT = preflight, amendment, base, artifacts, frame, maps


def configured_candidate(base: dict, amendment: dict, candidate: str, settings: dict) -> dict:
    config = candidate_config(base, amendment, candidate)
    sampler = config["inference"]["sampler"]
    sampler.update(
        {
            "walkers": int(settings["walkers"]),
            "maximum_steps": int(settings["steps"]),
            "minimum_steps": int(settings["minimum_steps"]),
            "check_interval_steps": int(settings["check_interval_steps"]),
            "burn_in_tau_multiplier": float(settings["burn_in_tau_multiplier"]),
            "minimum_postburn_tau_multiples": float(
                settings["minimum_postburn_tau_multiples"]
            ),
            "minimum_ess_per_parameter": float(
                settings["minimum_ess_per_parameter"]
            ),
            "minimum_acceptance_fraction": float(
                settings["acceptance_interval"][0]
            ),
            "maximum_acceptance_fraction": float(
                settings["acceptance_interval"][1]
            ),
            "dense_autocorr_checks_until_steps": int(settings["steps"]),
            "late_autocorr_check_interval_steps": int(
                settings["check_interval_steps"]
            ),
        }
    )
    return config


def run_task(task: dict) -> dict:
    if _CONTEXT is None:
        raise RuntimeError("Worker context is absent.")
    preflight, amendment, base, artifacts, frame, maps = _CONTEXT
    candidate, strategy = task["candidate"], task["strategy"]
    row_index = int(task["row_index"])
    config = configured_candidate(
        base, amendment, candidate, preflight["fixed_budget"]
    )
    row = frame.iloc[row_index]
    observation = build_flux_observation_v40(
        row,
        artifacts,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    posterior = VectorizedFluxPosteriorV40(observation, artifacts, config)
    start = maps[(candidate, row_index)]
    seed = int(task["seed"])
    started = time.perf_counter()
    if strategy == "local_stretch":
        samples, _, diagnostics = one_ensemble_vectorized(
            posterior, start, config, seed
        )
    elif strategy == "mixed_differential_evolution":
        samples, _, diagnostics = one_ensemble_multimodal(
            posterior, start, config, seed
        )
    else:
        raise ValueError(strategy)
    samples = np.asarray(samples, dtype=float)
    quantiles = np.quantile(samples, [0.16, 0.5, 0.84], axis=0)
    tau = np.asarray(diagnostics["tau"], dtype=float)
    ess = np.asarray(diagnostics["ess"], dtype=float)
    return {
        "status": "success",
        "candidate": candidate,
        "strategy": strategy,
        "row_index": row_index,
        "case_role": task["case_role"],
        "seed": seed,
        "parameter_names": artifacts.features + ["ebv", "log_flux_scale"],
        "q16": quantiles[0].tolist(),
        "q50": quantiles[1].tolist(),
        "q84": quantiles[2].tolist(),
        "maximum_tau": float(np.nanmax(tau)),
        "minimum_ess": float(np.nanmin(ess)),
        "diagnostics": diagnostics,
        "elapsed_seconds": time.perf_counter() - started,
    }


def summarize(records: list[dict], strategy_order: list[str]) -> dict:
    successful = [record for record in records if record.get("status") == "success"]
    by_candidate = {}
    for candidate in sorted({record["candidate"] for record in records}):
        strategies = {}
        for strategy in strategy_order:
            chosen = [
                record
                for record in successful
                if record["candidate"] == candidate
                and record["strategy"] == strategy
            ]
            strategies[strategy] = {
                "cases": len(chosen),
                "ensemble_passed": sum(
                    bool(record["diagnostics"]["ensemble_passed"])
                    for record in chosen
                ),
                "median_maximum_tau": (
                    float(np.median([record["maximum_tau"] for record in chosen]))
                    if chosen
                    else None
                ),
                "median_minimum_ess": (
                    float(np.median([record["minimum_ess"] for record in chosen]))
                    if chosen
                    else None
                ),
                "median_acceptance_fraction": (
                    float(
                        np.median(
                            [
                                record["diagnostics"]["acceptance_fraction"]
                                for record in chosen
                            ]
                        )
                    )
                    if chosen
                    else None
                ),
            }
        ranked = sorted(
            strategy_order,
            key=lambda name: (
                -strategies[name]["ensemble_passed"],
                strategies[name]["median_maximum_tau"]
                if strategies[name]["median_maximum_tau"] is not None
                else np.inf,
                -(
                    strategies[name]["median_minimum_ess"]
                    if strategies[name]["median_minimum_ess"] is not None
                    else -np.inf
                ),
                0 if name == "mixed_differential_evolution" else 1,
            ),
        )
        by_candidate[candidate] = {
            "strategies": strategies,
            "preferred_for_sbc_preflight": ranked[0],
        }
    return by_candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/sampler_preflight_v40.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    preflight = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    diagnostic_path = Path(preflight["vectorization_diagnostic"])
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    if diagnostic.get("accepted_for_v40_validation") is not True:
        raise RuntimeError("The v4 vectorized likelihood has not been accepted.")
    amendment_path = Path(preflight["likelihood_amendment"])
    amendment = load_v40_amendment(amendment_path)
    if diagnostic["provenance"]["vector_implementation_sha256"] != file_sha256(
        Path("src/inference_sampler_v40.py")
    ):
        raise RuntimeError("The vectorized implementation changed after its diagnostic.")
    screen_path = Path(preflight["map_screen"])
    if diagnostic["provenance"]["map_screen_sha256"] != file_sha256(screen_path):
        raise RuntimeError("The MAP screen changed after the vectorization diagnostic.")

    tasks = []
    seed = int(preflight["fixed_budget"]["seed"])
    counter = 0
    for case in preflight["cases"]:
        for candidate in preflight["candidates"]:
            for strategy in preflight["strategies"]:
                tasks.append(
                    {
                        "row_index": int(case["row_index"]),
                        "case_role": case["role"],
                        "candidate": candidate,
                        "strategy": strategy,
                        "seed": seed + counter,
                    }
                )
                counter += 1

    output_root = Path(preflight["output_root"])
    progress_path = output_root / "sampler_preflight_progress_v40.json"
    partial_path = output_root / "sampler_preflight_partial_v40.json"
    output_path = output_root / "sampler_preflight_v40.json"
    records = []
    started = time.perf_counter()
    atomic_json(
        {"status": "running", "completed": 0, "total": len(tasks), "failed": 0},
        progress_path,
    )
    with ProcessPoolExecutor(
        max_workers=int(preflight["fixed_budget"]["workers"]),
        initializer=initialize_worker,
        initargs=(str(config_path),),
    ) as executor:
        futures = {executor.submit(run_task, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                record = future.result()
            except Exception as error:
                record = {
                    **task,
                    "status": "failed",
                    "failure_reason": f"{type(error).__name__}: {error}",
                }
            records.append(record)
            snapshot = {
                "status": "running",
                "completed": len(records),
                "total": len(tasks),
                "failed": sum(item.get("status") != "success" for item in records),
                "elapsed_seconds": time.perf_counter() - started,
            }
            atomic_json(snapshot, progress_path)
            atomic_json(
                {
                    **snapshot,
                    "summary": summarize(records, list(preflight["strategies"])),
                    "records": sorted(
                        records,
                        key=lambda item: (
                            item["candidate"], item["strategy"], item["row_index"]
                        ),
                    ),
                },
                partial_path,
            )
            print(
                f"candidate={record['candidate']} strategy={record['strategy']} "
                f"row={record['row_index']} status={record['status']}",
                flush=True,
            )

    failed = sum(record.get("status") != "success" for record in records)
    output = {
        "schema_version": 1,
        "fixed_budget_sampler_screen_not_a_scientific_gate": True,
        "summary": summarize(records, list(preflight["strategies"])),
        "records": sorted(
            records,
            key=lambda item: (
                item["candidate"], item["strategy"], item["row_index"]
            ),
        ),
        "provenance": {
            "config_sha256": file_sha256(config_path),
            "likelihood_amendment_sha256": file_sha256(amendment_path),
            "vectorization_diagnostic_sha256": file_sha256(diagnostic_path),
            "map_screen_sha256": file_sha256(screen_path),
            "observation_table_sha256": file_sha256(
                Path(amendment["observation_table"]["output"])
            ),
        },
    }
    atomic_json(output, output_path)
    atomic_json(
        {
            "status": "complete" if not failed else "failed",
            "completed": len(records),
            "total": len(tasks),
            "failed": failed,
            "elapsed_seconds": time.perf_counter() - started,
            "result": str(output_path),
        },
        progress_path,
    )
    print(json.dumps(output["summary"], indent=2))
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
