"""Resumable v4.0.2 out-of-family recovery using existing CLOUDY spectra."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from inference_v2 import TARGET_OBSERVATIONS
from inference_v3 import HB_WAVELENGTH, extinction_k, load_artifacts
from inference_sampler_v40 import VectorizedFluxPosteriorV40
from inference_v40 import build_flux_observation_v40, load_v40_amendment
from interval_calibration_v402 import apply_calibration, load_calibration
from production_grid_v2 import TARGET_NUMERATORS
from provenance_v3 import atomic_replace, file_sha256
from recovery_v40 import base_synthetic_row, infer_posterior
from sbc_v40 import configure_candidate
import systematic_recovery_v39 as legacy


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    atomic_replace(temporary, path)


def load_context(path: Path) -> tuple[dict, dict, dict, Path, dict]:
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    base_path = Path(settings["base_config"])
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    amendment = load_v40_amendment(Path(settings["likelihood_amendment"]))
    selection = yaml.safe_load(
        Path(settings["selection_policy"]).read_text(encoding="utf-8")
    )
    if selection["likelihood_decision"]["primary"] != settings["candidate"]:
        raise RuntimeError("Out-of-family candidate differs from the selected likelihood.")
    sbc = json.loads(Path(settings["sbc_summary"]).read_text(encoding="utf-8"))
    if sbc.get("sbc_gate_passed") is not True:
        raise RuntimeError("The v4 SBC gate is false.")
    same = json.loads(
        Path(settings["same_family_summary"]).read_text(encoding="utf-8")
    )
    # The raw v4 same-family gate is intentionally preserved as failed.  The
    # v4.0.2 artifact supersedes only its interval-coverage component; it may
    # not rescue missing, failed, biased, or nonconverged cases.
    if (
        int(same.get("cases_expected", -1)) != 256
        or int(same.get("cases_completed", -1)) != 256
        or int(same.get("cases_successful", -1)) != 256
        or float(same.get("valid_fraction", 0.0)) < 0.99
    ):
        raise RuntimeError("The v4 same-family completion/validity prerequisite failed.")
    calibration = load_calibration(Path(settings["interval_calibration"]))
    return settings, amendment, base, base_path, calibration


def input_paths(base: dict) -> dict[str, Path]:
    return legacy.input_paths(base)


def build_cases(base: dict, expected: int | None = None) -> list[dict]:
    cases = legacy.build_cases(base)
    if expected is not None and len(cases) != expected:
        raise RuntimeError(f"Expected {expected} out-of-family cases; found {len(cases)}.")
    return cases


def provenance(settings_path: Path, settings: dict, base: dict) -> dict:
    value = {
        "settings_sha256": file_sha256(settings_path),
        "base_config_sha256": file_sha256(Path(settings["base_config"])),
        "likelihood_amendment_sha256": file_sha256(
            Path(settings["likelihood_amendment"])
        ),
        "selection_policy_sha256": file_sha256(Path(settings["selection_policy"])),
        "sbc_summary_sha256": file_sha256(Path(settings["sbc_summary"])),
        "same_family_summary_sha256": file_sha256(
            Path(settings["same_family_summary"])
        ),
        "interval_calibration_sha256": file_sha256(
            Path(settings["interval_calibration"])
        ),
        "scalar_likelihood_sha256": file_sha256(Path("src/inference_v40.py")),
        "vector_likelihood_sha256": file_sha256(
            Path("src/inference_sampler_v40.py")
        ),
        "inference_summary_sha256": file_sha256(Path("src/recovery_v40.py")),
        "runner_sha256": file_sha256(Path("src/systematic_recovery_v402.py")),
    }
    for name, input_path in input_paths(base).items():
        value[f"{name}_sha256"] = file_sha256(input_path)
    return value


def truth_and_variant(task: dict, settings: dict) -> tuple[dict, str]:
    row, kind = pd.Series(task["row"]), task["case_kind"]
    prefix = "" if kind == "pilot" else "truth_"
    truth = {
        "oh12": float(row[f"{prefix}oh12"]),
        "logU": float(row[f"{prefix}logU"]),
        "logNO": float(row[f"{prefix}logNO"]),
        "lognH": float(row[f"{prefix}lognH"]),
        "source_logAgeYr": float(
            row.logAgeYr if kind == "pilot" else row.truth_source_logAgeYr
        ),
        "stellar_logZ_absolute": float(
            row.stellar_logZ_absolute
            if kind == "pilot"
            else row.truth_stellar_logZ_absolute
        ),
        "ebv": float(settings["synthetic_observation"]["ebv"]),
        "log_flux_scale": float(
            settings["synthetic_observation"]["log_flux_scale"]
        ),
    }
    variant = (
        str(row.variant_id)
        if kind in {"pilot", "extended_physics"}
        else f"{row.family}_f{float(row.secondary_hbeta_fraction):.2f}"
    )
    return truth, variant


def synthetic_posterior(task: dict, artifacts, config: dict, settings: dict, rng):
    row = pd.Series(task["row"])
    synthetic = settings["synthetic_observation"]
    ebv = float(synthetic["ebv"])
    log_amplitude = float(synthetic["log_flux_scale"])
    amplitude = 10.0**log_amplitude
    wavelengths = np.asarray(
        [HB_WAVELENGTH]
        + [TARGET_OBSERVATIONS[target][2] for target in artifacts.targets],
        dtype=float,
    )
    log_ratios = np.asarray(
        [float(row[target]) for target in artifacts.targets], dtype=float
    )
    intrinsic = np.asarray([1.0, *(10.0**log_ratios)], dtype=float)
    true_fluxes = amplitude * intrinsic * 10.0 ** (
        -0.4 * ebv * extinction_k(wavelengths, config)
    )
    tilt = 0.0
    if bool(synthetic["draw_wavelength_correlated_calibration_tilt"]):
        sigma = float(
            config["inference"].get("calibration_log_wavelength_tilt_sigma", 0.0)
        )
        tilt = float(rng.normal(0.0, sigma))
        x = np.log(wavelengths / HB_WAVELENGTH)
        true_fluxes *= np.exp(tilt * x - 0.5 * sigma**2 * x**2)

    template = base_synthetic_row(true_fluxes, artifacts.targets, config, settings)
    observation = build_flux_observation_v40(
        template,
        artifacts,
        int(config["inference"]["minimum_usable_lines"]),
        config,
    )
    observed = rng.multivariate_normal(observation.fluxes, observation.covariance)
    for _ in range(100):
        if observed[0] > 0:
            break
        observed = rng.multivariate_normal(observation.fluxes, observation.covariance)
    if observed[0] <= 0:
        raise RuntimeError("Could not generate positive observed Hbeta.")
    diagnostic = observation.diagnostic_fluxes.copy()
    if len(diagnostic):
        diagnostic += rng.normal(0.0, np.sqrt(observation.diagnostic_variances))
    generated = replace(
        observation,
        fluxes=np.asarray(observed, dtype=float),
        diagnostic_fluxes=np.asarray(diagnostic, dtype=float),
    )
    return VectorizedFluxPosteriorV40(generated, artifacts, config), {
        "calibration_tilt_slope": tilt,
        "likelihood_fluxes_including_Hbeta": len(generated.fluxes),
        "diagnostic_lines": list(generated.diagnostic_targets),
        "additional_nominal_structural_discrepancy_drawn": False,
    }


def case_seed(base_seed: int, case_id: str) -> int:
    offset = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:4], "big")
    return base_seed + offset


def case_path(root: Path, case_id: str) -> Path:
    return root / "cases" / f"{case_id}.json"


def run_case(settings_name: str, task: dict) -> dict:
    settings_path = Path(settings_name)
    settings, amendment, base, base_path, calibration = load_context(settings_path)
    config = configure_candidate(base, amendment, settings)
    artifacts = load_artifacts(config, base_path)
    case_id = str(task["case_id"])
    truth, variant = truth_and_variant(task, settings)
    seed = case_seed(int(settings["seed"]), case_id)
    rng = np.random.default_rng(seed)
    record = {
        "schema_version": 1,
        "case_id": case_id,
        "anchor_id": str(task["row"]["anchor_id"]),
        "variant_id": variant,
        "case_kind": task["case_kind"],
        "truth": truth,
        "status": "failed",
        "valid": False,
        "provenance": provenance(settings_path, settings, base),
    }
    started = time.perf_counter()
    try:
        posterior, pattern = synthetic_posterior(
            task, artifacts, config, settings, rng
        )
        result = infer_posterior(posterior, artifacts, config, seed + 1_000_000)
        record.update(
            status="success",
            valid=bool(result["valid"]),
            observation_pattern=pattern,
            result=result,
            calibrated_reported_intervals=apply_calibration(result, calibration),
        )
    except Exception as error:
        record["failure_reason"] = f"{type(error).__name__}: {error}"
    record["elapsed_seconds"] = time.perf_counter() - started
    atomic_json(record, case_path(Path(settings["output_root"]), case_id))
    return {
        "case_id": case_id,
        "status": record["status"],
        "valid": record["valid"],
        "elapsed_seconds": record["elapsed_seconds"],
    }


def reusable(path: Path, expected: dict, retry_invalid: bool) -> bool:
    if not path.is_file():
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(
        value.get("status") == "success"
        and value.get("provenance") == expected
        and (not retry_invalid or value.get("valid") is True)
    )


def collect_current(settings_path: Path) -> tuple[dict, dict, list[dict], list[dict]]:
    settings, _, base, _, _ = load_context(settings_path)
    cases = build_cases(base, int(settings["gate"]["expected_cases"]))
    expected = provenance(settings_path, settings, base)
    records = []
    for task in cases:
        path = case_path(Path(settings["output_root"]), str(task["case_id"]))
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if value.get("provenance") == expected:
            records.append(value)
    return settings, base, cases, records


def status(settings_path: Path) -> dict:
    settings, _, cases, records = collect_current(settings_path)
    return {
        "expected": len(cases),
        "completed": len(records),
        "successful": sum(row.get("status") == "success" for row in records),
        "valid": sum(
            row.get("status") == "success" and row.get("valid") is True
            for row in records
        ),
        "failed_or_invalid": sum(
            row.get("status") != "success" or row.get("valid") is not True
            for row in records
        ),
        "remaining": len(cases) - len(records),
        "output_root": settings["output_root"],
    }


def run(
    settings_path: Path,
    workers: int | None,
    max_cases: int | None,
    retry_invalid: bool,
) -> None:
    settings, _, base, _, _ = load_context(settings_path)
    cases = build_cases(base, int(settings["gate"]["expected_cases"]))
    expected = provenance(settings_path, settings, base)
    root = Path(settings["output_root"])
    pending = [
        task
        for task in cases
        if not reusable(case_path(root, str(task["case_id"])), expected, retry_invalid)
    ]
    if max_cases is not None:
        pending = pending[:max_cases]
    if not pending:
        print("No pending v4.0.2 out-of-family cases.", flush=True)
        return
    worker_count = int(workers or settings["workers"])
    progress_path = root / "progress_v402.json"
    started = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=worker_count,
        max_tasks_per_child=1,
    ) as executor:
        futures = {
            executor.submit(run_case, str(settings_path), task): task
            for task in pending
        }
        completed = 0
        for future in as_completed(futures):
            value = future.result()
            completed += 1
            current = status(settings_path)
            atomic_json(
                {
                    "status": "running",
                    **current,
                    "elapsed_seconds_this_invocation": time.perf_counter() - started,
                },
                progress_path,
            )
            print(
                f"out_of_family={value['case_id']} status={value['status']} "
                f"valid={value['valid']} elapsed={value['elapsed_seconds']:.1f}s "
                f"invocation={completed}/{len(pending)} total={current['completed']}/{current['expected']}",
                flush=True,
            )
    final = status(settings_path)
    atomic_json(
        {
            "status": "complete" if final["remaining"] == 0 else "partial",
            **final,
            "elapsed_seconds_this_invocation": time.perf_counter() - started,
        },
        progress_path,
    )


def summarize(settings_path: Path) -> dict:
    settings, _, cases, records = collect_current(settings_path)
    expected_ids = {str(task["case_id"]) for task in cases}
    actual_ids = {str(row["case_id"]) for row in records}
    if actual_ids != expected_ids or len(records) != len(cases):
        raise RuntimeError(
            f"Out-of-family recovery incomplete: {len(actual_ids & expected_ids)}/"
            f"{len(expected_ids)}; extra={sorted(actual_ids - expected_ids)[:5]}."
        )
    parameters = list(settings["gate"]["parameters"])
    rows = []
    for record in records:
        row = {
            key: record[key]
            for key in ("case_id", "variant_id", "anchor_id", "case_kind", "status", "valid")
        }
        if record["status"] == "success" and record["valid"] is True:
            order = record["result"]["parameter_names"]
            for name in parameters:
                row[f"bias_{name}"] = float(
                    record["result"]["q50"][order.index(name)]
                    - record["truth"][name]
                )
        rows.append(row)
    frame = pd.DataFrame(rows)
    root = Path(settings["output_root"])
    biases_path = root / "out_of_family_biases_v402.csv"
    frame.to_csv(biases_path, index=False)
    valid = frame[(frame.status == "success") & frame.valid].copy()
    variants = sorted(frame.variant_id.unique())
    adversarial = set(
        settings["gate"]["adversarial_variants_excluded_from_nominal_bias_gate"]
    )
    gates = {}
    for name in parameters:
        medians = valid.groupby("variant_id")[f"bias_{name}"].median()
        missing = sorted(set(variants) - set(medians.index))
        required = medians[~medians.index.isin(adversarial)]
        maximum = float(required.abs().max()) if len(required) and not missing else None
        allowed = float(
            settings["gate"]["maximum_absolute_required_variant_median_bias"][name]
        )
        gates[name] = {
            "maximum_absolute_required_variant_median_bias": maximum,
            "maximum_allowed": allowed,
            "missing_valid_variants": missing,
            "median_bias_by_variant": {
                key: float(value) for key, value in medians.items()
            },
            "passed": maximum is not None and maximum <= allowed and not missing,
        }
    count = len(records)
    successful = sum(row["status"] == "success" for row in records)
    valid_count = sum(
        row["status"] == "success" and row["valid"] is True for row in records
    )
    passed = bool(
        successful / count >= float(settings["gate"]["minimum_success_fraction"])
        and valid_count / count
        >= float(settings["gate"]["minimum_sampler_valid_fraction"])
        and all(value["passed"] for value in gates.values())
    )
    result = {
        "schema_version": 1,
        "out_of_family_recovery_gate_passed": passed,
        "cases_expected": count,
        "cases_successful": successful,
        "cases_sampler_valid": valid_count,
        "success_fraction": successful / count,
        "sampler_valid_fraction": valid_count / count,
        "parameter_gates": gates,
        "adversarial_variants_excluded_from_nominal_bias_gate": sorted(adversarial),
        "posterior_fits_were_recomputed_under_v4": True,
        "cloudy_line_predictions_were_reused": True,
        "calibrated_intervals_stored_but_not_used_to_hide_out_of_family_bias": True,
        "biases_sha256": file_sha256(biases_path),
        "provenance": records[0]["provenance"],
    }
    atomic_json(result, root / "out_of_family_summary_v402.json")
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "status", "summarize"])
    parser.add_argument("--config", default="config/out_of_family_v402.yaml")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--retry-invalid", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "run":
        run(path, args.workers, args.max_cases, args.retry_invalid)
    elif args.action == "status":
        while True:
            value = status(path)
            print(json.dumps(value, indent=2), flush=True)
            if not args.watch or value["remaining"] == 0:
                break
            time.sleep(max(args.interval, 5))
    else:
        summarize(path)


if __name__ == "__main__":
    main()
