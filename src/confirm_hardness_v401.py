"""Independent CLOUDY confirmation of v4.0.1 calibrated hardness intervals."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yaml

from calibrate_hardness_intervals_v40 import calibrated_bounds
from inference_v3 import load_artifacts
from inference_v40 import load_v40_amendment
from provenance_v3 import atomic_replace, file_sha256
from recovery_v40 import (
    infer_posterior,
    recovery_cases,
    synthesize_observation,
)
from sbc_v40 import configure_candidate


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def load_context(path: Path):
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    recovery_path = Path(settings["recovery_config"])
    recovery = yaml.safe_load(recovery_path.read_text(encoding="utf-8"))
    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    amendment = load_v40_amendment(Path(settings["likelihood_amendment"]))
    calibration_path = Path(settings["output"])
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if calibration.get(
        "hardness_interval_calibration_accepted_for_independent_confirmation"
    ) is not True:
        raise RuntimeError("Hardness calibration was not accepted for confirmation.")
    if calibration["provenance"]["settings_sha256"] != file_sha256(path):
        raise RuntimeError("Calibration artifact and v4.0.1 settings differ.")
    if calibration["provenance"]["recovery_config_sha256"] != file_sha256(
        recovery_path
    ):
        raise RuntimeError("Calibration and confirmation recovery settings differ.")
    return settings, recovery, base, amendment, calibration, base_path


def confirmation_cases(settings: dict, recovery: dict) -> list[tuple[int, pd.Series]]:
    grid = pd.read_csv(settings["confirmation"]["production_grid"])
    validation = grid[
        (grid.role == "validation")
        & (grid.validation_purpose == "posterior_recovery")
    ].copy()
    calibration_ids = {str(row.model_id) for _, row, _ in recovery_cases(recovery)}
    remaining = validation[~validation.model_id.astype(str).isin(calibration_ids)].copy()
    remaining = remaining.sort_values("model_id").reset_index(drop=True)
    expected = int(settings["confirmation"]["models"])
    if len(calibration_ids) != 128 or len(remaining) != expected:
        raise RuntimeError(
            f"Expected 128 calibration and {expected} confirmation models; "
            f"found {len(calibration_ids)} and {len(remaining)}."
        )
    overlap = calibration_ids & set(remaining.model_id.astype(str))
    if overlap:
        raise RuntimeError(f"Calibration/confirmation model overlap: {sorted(overlap)}")
    return [(case_id, row) for case_id, (_, row) in enumerate(remaining.iterrows())]


def apply_hardness_calibration(result: dict, calibration: dict) -> dict:
    source = result["derived_source"]
    names = list(source["names"])
    output = {"names": names, "raw": {}, "calibrated": {}}
    for label in ("q025", "q16", "q50", "q84", "q975"):
        output["raw"][label] = list(source[label])
    output["calibrated"]["q50"] = list(source["q50"])
    output["calibrated"]["q16"], output["calibrated"]["q84"] = [], []
    output["calibrated"]["q025"], output["calibrated"]["q975"] = [], []
    output["scale_factors"] = {}
    for index, name in enumerate(names):
        factors = calibration["scale_factors"][name]["levels"]
        median = float(source["q50"][index])
        low68, high68 = calibrated_bounds(
            median,
            float(source["q16"][index]),
            float(source["q84"][index]),
            float(factors["0.68"]["scale_factor"]),
        )
        low95, high95 = calibrated_bounds(
            median,
            float(source["q025"][index]),
            float(source["q975"][index]),
            float(factors["0.95"]["scale_factor"]),
        )
        output["calibrated"]["q16"].append(low68)
        output["calibrated"]["q84"].append(high68)
        output["calibrated"]["q025"].append(low95)
        output["calibrated"]["q975"].append(high95)
        output["scale_factors"][name] = {
            "coverage68": float(factors["0.68"]["scale_factor"]),
            "coverage95": float(factors["0.95"]["scale_factor"]),
        }
    return output


def provenance(
    settings_path: Path,
    settings: dict,
    recovery: dict,
    calibration: dict,
) -> dict:
    return {
        "settings_sha256": file_sha256(settings_path),
        "recovery_config_sha256": file_sha256(Path(settings["recovery_config"])),
        "hardness_calibration_sha256": file_sha256(Path(settings["output"])),
        "base_config_sha256": file_sha256(Path(settings["base_config"])),
        "likelihood_amendment_sha256": file_sha256(
            Path(settings["likelihood_amendment"])
        ),
        "selection_policy_sha256": file_sha256(Path(settings["selection_policy"])),
        "production_grid_sha256": file_sha256(
            Path(settings["confirmation"]["production_grid"])
        ),
        "production_manifest_sha256": file_sha256(
            Path(settings["confirmation"]["production_manifest"])
        ),
        "scalar_likelihood_sha256": file_sha256(Path("src/inference_v40.py")),
        "vector_likelihood_sha256": file_sha256(
            Path("src/inference_sampler_v40.py")
        ),
        "sampler_sha256": file_sha256(Path("src/inference_sampler_v37.py")),
        "recovery_helper_sha256": file_sha256(Path("src/recovery_v40.py")),
        "confirmation_code_sha256": file_sha256(Path("src/confirm_hardness_v401.py")),
        "calibration_source_recovery_sha256": calibration["provenance"][
            "recovery_summary_sha256"
        ],
    }


def case_path(root: Path, case_id: int) -> Path:
    return root / "cases" / f"confirmation_{case_id:04d}.json"


def run_case(settings_path: Path, case_id: int) -> None:
    settings, recovery, base, amendment, calibration, base_path = load_context(
        settings_path
    )
    cases = confirmation_cases(settings, recovery)
    if not 0 <= case_id < len(cases):
        raise ValueError(case_id)
    _, grid_row = cases[case_id]
    config = configure_candidate(base, amendment, recovery)
    artifacts = load_artifacts(config, base_path)
    seed = int(settings["confirmation"]["seed"]) + case_id
    rng = np.random.default_rng(seed)
    posterior, truth, pattern = synthesize_observation(
        grid_row, artifacts, config, recovery, rng
    )
    derived_names = list(config["inference"]["derived_source_outputs"])
    derived_truth = [float(grid_row[name]) for name in derived_names]
    started = time.perf_counter()
    record = {
        "schema_version": 1,
        "case_id": case_id,
        "model_id": str(grid_row.model_id),
        "status": "failed",
        "valid": False,
        "truth": truth.tolist(),
        "derived_names": derived_names,
        "derived_truth": derived_truth,
        "observation_pattern": pattern,
        "provenance": provenance(settings_path, settings, recovery, calibration),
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
                "hardness_intervals": apply_hardness_calibration(
                    result, calibration
                ),
            }
        )
    except Exception as error:
        record["failure_reason"] = f"{type(error).__name__}: {error}"
    record["elapsed_seconds"] = time.perf_counter() - started
    atomic_json(
        record,
        case_path(Path(settings["confirmation"]["output_root"]), case_id),
    )
    print(
        f"case={case_id} model={record['model_id']} status={record['status']} "
        f"valid={record['valid']}",
        flush=True,
    )
    if record["status"] != "success":
        raise SystemExit(2)


def collect_records(settings_path: Path):
    settings, recovery, _, _, calibration, _ = load_context(settings_path)
    expected_provenance = provenance(
        settings_path, settings, recovery, calibration
    )
    expected = int(settings["confirmation"]["models"])
    root = Path(settings["confirmation"]["output_root"])
    records = []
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
    return settings, recovery, calibration, records


def interval_metrics(
    truth: np.ndarray,
    q025: np.ndarray,
    q16: np.ndarray,
    q50: np.ndarray,
    q84: np.ndarray,
    q975: np.ndarray,
) -> dict:
    return {
        "median_bias": float(np.median(q50 - truth)),
        "coverage68": float(np.mean((truth >= q16) & (truth <= q84))),
        "coverage95": float(np.mean((truth >= q025) & (truth <= q975))),
        "median_width68": float(np.median(q84 - q16)),
        "median_width95": float(np.median(q975 - q025)),
    }


def summarize(settings_path: Path, fail_on_gate: bool = True) -> dict:
    settings, recovery, calibration, records = collect_records(settings_path)
    expected = int(settings["confirmation"]["models"])
    successful = [record for record in records if record["status"] == "success"]
    valid = [record for record in successful if record["valid"]]
    confirmation = settings["confirmation"]
    parameter_gates = {}
    hardness_gates = {}
    if valid:
        names = valid[0]["result"]["parameter_names"]
        truth = np.asarray([record["truth"] for record in valid], dtype=float)
        arrays = {
            label: np.asarray(
                [record["result"][label] for record in valid], dtype=float
            )
            for label in ("q025", "q16", "q50", "q84", "q975")
        }
        latent = set(
            recovery["gate"]["latent_source_coordinates_not_catalog_truth_gates"]
        )
        for index, name in enumerate(names):
            metrics = interval_metrics(
                truth[:, index],
                arrays["q025"][:, index],
                arrays["q16"][:, index],
                arrays["q50"][:, index],
                arrays["q84"][:, index],
                arrays["q975"][:, index],
            )
            maximum = float(
                recovery["gate"]["maximum_absolute_median_bias"][name]
            )
            required = name not in latent
            metrics.update(
                {
                    "maximum_absolute_median_bias": maximum,
                    "required_for_confirmation_gate": required,
                    "bias_passed": abs(metrics["median_bias"]) <= maximum,
                    "coverage68_passed": float(
                        confirmation["coverage68_bounds"][0]
                    )
                    <= metrics["coverage68"]
                    <= float(confirmation["coverage68_bounds"][1]),
                    "coverage95_passed": float(
                        confirmation["coverage95_bounds"][0]
                    )
                    <= metrics["coverage95"]
                    <= float(confirmation["coverage95_bounds"][1]),
                }
            )
            parameter_gates[name] = metrics

        derived_names = valid[0]["derived_names"]
        derived_truth = np.asarray(
            [record["derived_truth"] for record in valid], dtype=float
        )
        for index, name in enumerate(derived_names):
            raw = {
                label: np.asarray(
                    [record["hardness_intervals"]["raw"][label][index] for record in valid]
                )
                for label in ("q025", "q16", "q50", "q84", "q975")
            }
            calibrated = {
                label: np.asarray(
                    [record["hardness_intervals"]["calibrated"][label][index] for record in valid]
                )
                for label in ("q025", "q16", "q50", "q84", "q975")
            }
            raw_metrics = interval_metrics(
                derived_truth[:, index],
                raw["q025"], raw["q16"], raw["q50"], raw["q84"], raw["q975"],
            )
            calibrated_metrics = interval_metrics(
                derived_truth[:, index],
                calibrated["q025"], calibrated["q16"], calibrated["q50"],
                calibrated["q84"], calibrated["q975"],
            )
            maximum_bias = float(
                recovery["gate"][
                    "maximum_absolute_median_derived_hardness_bias"
                ][name]
            )
            ratios = {
                "coverage68": calibrated_metrics["median_width68"]
                / raw_metrics["median_width68"],
                "coverage95": calibrated_metrics["median_width95"]
                / raw_metrics["median_width95"],
            }
            maximum_ratio = float(
                confirmation[
                    "maximum_median_calibrated_to_raw_interval_width_ratio"
                ]
            )
            hardness_gates[name] = {
                "raw_intervals": raw_metrics,
                "calibrated_intervals": calibrated_metrics,
                "calibrated_to_raw_median_width_ratio": ratios,
                "maximum_allowed_width_ratio": maximum_ratio,
                "bias_passed": abs(calibrated_metrics["median_bias"])
                <= maximum_bias,
                "calibrated_coverage68_passed": float(
                    confirmation["coverage68_bounds"][0]
                )
                <= calibrated_metrics["coverage68"]
                <= float(confirmation["coverage68_bounds"][1]),
                "calibrated_coverage95_passed": float(
                    confirmation["coverage95_bounds"][0]
                )
                <= calibrated_metrics["coverage95"]
                <= float(confirmation["coverage95_bounds"][1]),
                "efficiency_passed": max(ratios.values()) <= maximum_ratio,
            }
    parameter_passed = bool(
        parameter_gates
        and all(
            value[criterion]
            for value in parameter_gates.values()
            if value["required_for_confirmation_gate"]
            for criterion in (
                "bias_passed",
                "coverage68_passed",
                "coverage95_passed",
            )
        )
    )
    hardness_passed = bool(
        hardness_gates
        and all(
            value[criterion]
            for value in hardness_gates.values()
            for criterion in (
                "bias_passed",
                "calibrated_coverage68_passed",
                "calibrated_coverage95_passed",
                "efficiency_passed",
            )
        )
    )
    valid_fraction = len(valid) / expected
    passed = bool(
        len(records) == expected
        and len(successful) == expected
        and valid_fraction >= float(confirmation["minimum_valid_fraction"])
        and parameter_passed
        and hardness_passed
    )
    output = {
        "schema_version": 1,
        "independent_hardness_confirmation_gate_passed": passed,
        "cases_expected": expected,
        "cases_completed": len(records),
        "cases_successful": len(successful),
        "cases_valid": len(valid),
        "valid_fraction": valid_fraction,
        "calibration_and_confirmation_model_overlap": 0,
        "parameter_gates": parameter_gates,
        "hardness_gates": hardness_gates,
        "interval_interpretation": {
            "raw_intervals": "Bayesian equal-tail posterior intervals",
            "calibrated_intervals": "split-conformal marginal-coverage intervals centered on the unchanged posterior median",
        },
        "provenance": provenance(
            settings_path, settings, recovery, calibration
        ),
    }
    root = Path(confirmation["output_root"])
    atomic_json(output, root / "hardness_confirmation_summary_v401.json")
    if fail_on_gate and not passed:
        raise SystemExit(2)
    return output


def orchestrate(settings_path: Path) -> None:
    settings, recovery, calibration, records = collect_records(settings_path)
    expected_provenance = provenance(
        settings_path, settings, recovery, calibration
    )
    total = int(settings["confirmation"]["models"])
    root = Path(settings["confirmation"]["output_root"])
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    reusable = {
        int(record["case_id"])
        for record in records
        if record.get("status") == "success"
        and record.get("provenance") == expected_provenance
    }
    queue = [case_id for case_id in range(total) if case_id not in reusable]
    workers = int(recovery["workers"])
    active = {}
    failures = []
    progress_path = root / "confirmation_progress_v401.json"
    started = time.perf_counter()
    try:
        while queue or active:
            while queue and len(active) < workers:
                case_id = queue.pop(0)
                stdout = (logs / f"confirmation_{case_id:04d}.out.log").open(
                    "a", encoding="utf-8"
                )
                stderr = (logs / f"confirmation_{case_id:04d}.err.log").open(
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
                threads = str(recovery["blas_threads_per_process"])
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
            "independent_hardness_confirmation_gate_passed": result[
                "independent_hardness_confirmation_gate_passed"
            ],
            "result": str(root / "hardness_confirmation_summary_v401.json"),
        },
        progress_path,
    )
    print(json.dumps(result, indent=2))
    if not result["independent_hardness_confirmation_gate_passed"]:
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "summarize", "status", "design"):
        child = subparsers.add_parser(name)
        child.add_argument("--config", default="config/hardness_calibration_v401.yaml")
    case = subparsers.add_parser("run-case")
    case.add_argument("--config", default="config/hardness_calibration_v401.yaml")
    case.add_argument("--case-id", type=int, required=True)
    args = parser.parse_args()
    settings_path = Path(args.config)
    if args.command == "run":
        orchestrate(settings_path)
    elif args.command == "run-case":
        run_case(settings_path, args.case_id)
    elif args.command == "summarize":
        print(json.dumps(summarize(settings_path), indent=2))
    elif args.command == "design":
        settings, recovery, _, _, _, _ = load_context(settings_path)
        cases = confirmation_cases(settings, recovery)
        print(
            json.dumps(
                {
                    "cases": len(cases),
                    "first_model": str(cases[0][1].model_id),
                    "last_model": str(cases[-1][1].model_id),
                    "unique_models": len({str(row.model_id) for _, row in cases}),
                },
                indent=2,
            )
        )
    else:
        settings, _, _, records = collect_records(settings_path)
        print(
            json.dumps(
                {
                    "expected": int(settings["confirmation"]["models"]),
                    "completed": len(records),
                    "valid": sum(bool(record.get("valid")) for record in records),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
