"""Audited selection-forward simulation for O/H--U population claims."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import spearmanr

import inference_v3
from inference_v2 import TARGET_OBSERVATIONS
from production_grid_v2 import sha256_file
from runtime_v39 import activate_runtime, load_context, provenance
import selection_forward_v31 as legacy
from utils import get_extinction_curve, kauffmann_cut


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def stable_seed(identifier: str, base: int) -> int:
    offset = int.from_bytes(hashlib.sha256(identifier.encode()).digest()[:4], "big")
    return (int(base) + offset) % (2**32 - 1)


def simulate_scenario(
    config: dict,
    artifacts,
    templates: pd.DataFrame,
    rho: float,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    settings = config["v31_validation"]["robustness"]
    count = int(settings["selection_parent_draws_per_correlation"])
    rng = np.random.default_rng(seed)
    normals = rng.multivariate_normal(
        [0.0, 0.0], [[1.0, rho], [rho, 1.0]], size=count
    )
    uniforms = ndtr(normals)
    features = artifacts.features
    physical = np.empty((count, len(features)), dtype=float)
    for index, name in enumerate(features):
        low, high = map(float, config["grid"]["axes"][name])
        if name == "oh12":
            values = uniforms[:, 0]
        elif name == "logU":
            values = uniforms[:, 1]
        else:
            values = rng.random(count)
        physical[:, index] = low + (high - low) * values
    predictions = legacy.predict(artifacts, physical)
    template = templates.iloc[
        rng.integers(0, len(templates), size=count)
    ].reset_index(drop=True)
    lower, upper = np.quantile(templates.Hb_flux.to_numpy(float), [0.01, 0.99])
    amplitude = np.clip(template.Hb_flux.to_numpy(float), lower, upper)
    ebv = np.minimum(
        np.abs(
            rng.normal(
                0.0, float(config["inference"]["ebv_halfnormal_sigma"]), count
            )
        ),
        float(config["inference"]["ebv_bounds"][1]),
    )
    wavelengths = np.asarray(
        [4861.32] + [TARGET_OBSERVATIONS[name][2] for name in artifacts.targets]
    )
    attenuation = 10.0 ** (
        -0.4
        * ebv[:, None]
        * inference_v3.extinction_k(wavelengths, config)[None, :]
    )
    intrinsic = np.column_stack((np.ones(count), 10.0 ** predictions))
    true_flux = amplitude[:, None] * intrinsic * attenuation
    names = ["Hb"] + artifacts.targets
    scales = config["inference"]["formal_error_scale_by_line"]
    floor = float(config["inference"].get("calibration_fractional_floor", 0.0))
    observed = {}
    for index, name in enumerate(names):
        flux_column, error_column = (
            ("Hb_flux", "Hb_err")
            if name == "Hb"
            else TARGET_OBSERVATIONS[name][:2]
        )
        raw_error = template[error_column].to_numpy(float)
        effective_error = raw_error * float(scales.get(name, 1.0))
        simulated_sigma = np.sqrt(
            effective_error**2
            + (floor * np.maximum(np.abs(true_flux[:, index]), effective_error)) ** 2
        )
        observed[flux_column] = rng.normal(true_flux[:, index], simulated_sigma)
        # Preserve the formal catalog error because both the historical cut and
        # the inference likelihood consume the formal value; the latter applies
        # the independently calibrated repeat-spectrum multiplier.
        observed[error_column] = raw_error
    frame = pd.DataFrame(observed)
    for index, name in enumerate(features):
        frame[f"truth_{name}"] = physical[:, index]
    frame["truth_ebv"] = ebv
    frame["truth_log_flux_scale"] = np.log10(amplitude)
    frame["Ha_emission_EW_A"] = -template.Ha_EQW_catalog_A.to_numpy(float)

    quality = np.ones(count, dtype=bool)
    for prefix in ("Ha", "Hb", "OIII5007", "NII6584"):
        quality &= np.isfinite(frame[f"{prefix}_flux"])
        quality &= np.isfinite(frame[f"{prefix}_err"])
        quality &= frame[f"{prefix}_err"] > 0
        quality &= frame[f"{prefix}_flux"] / frame[f"{prefix}_err"] > 5.0
    quality &= (
        (frame.Ha_flux > 0)
        & (frame.Hb_flux > 0)
        & (frame.OIII5007_flux > 0)
        & (frame.NII6584_flux > 0)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        decrement = frame.Ha_flux / frame.Hb_flux
        legacy_ebv = (
            2.5
            / (get_extinction_curve(4861.3) - get_extinction_curve(6562.8))
            * np.log10(np.maximum(decrement / 2.86, 1.0))
        )
        x = np.log10(
            (
                frame.NII6584_flux
                * 10.0 ** (0.4 * legacy_ebv * get_extinction_curve(6583.4))
            )
            / (
                frame.Ha_flux
                * 10.0 ** (0.4 * legacy_ebv * get_extinction_curve(6562.8))
            )
        )
        y = np.log10(
            (
                frame.OIII5007_flux
                * 10.0 ** (0.4 * legacy_ebv * get_extinction_curve(5006.8))
            )
            / (
                frame.Hb_flux
                * 10.0 ** (0.4 * legacy_ebv * get_extinction_curve(4861.3))
            )
        )
    selected = (
        quality
        & np.isfinite(x)
        & np.isfinite(y)
        & (x < 0.05)
        & (y < kauffmann_cut(x))
        & (frame.Ha_emission_EW_A > 14.0)
    )
    frame["selected"] = selected
    frame["log_NII_Ha"] = x
    frame["log_OIII_Hb"] = y
    summary = {
        "requested_latent_gaussian_correlation": rho,
        "parent_spearman_oh12_logU": float(
            spearmanr(frame.truth_oh12, frame.truth_logU).statistic
        ),
        "selected_spearman_oh12_logU": float(
            spearmanr(
                frame.loc[selected, "truth_oh12"], frame.loc[selected, "truth_logU"]
            ).statistic
        )
        if selected.sum() > 2
        else None,
        "parent_rows": count,
        "selected_rows": int(selected.sum()),
        "selected_fraction": float(selected.mean()),
        "noise_generation": "formal errors multiplied by MPA/JHU repeat-spectrum factors plus the configured calibration floor",
    }
    return frame, summary


def prepare(config_path: Path, runtime_path: Path) -> dict:
    config, runtime = load_context(config_path, runtime_path)
    artifacts = inference_v3.load_artifacts(config, config_path)
    root = Path(runtime["outputs"]["selection_forward_root"])
    root.mkdir(parents=True, exist_ok=True)
    raw_path = Path(config["paths"]["raw_line_catalog"])
    templates = legacy.raw_templates(raw_path, artifacts.targets)
    summaries, files = [], {}
    correlations = config["v31_validation"]["robustness"]["selection_true_correlations"]
    for index, rho in enumerate(correlations):
        frame, summary = simulate_scenario(
            config, artifacts, templates, float(rho), 260916 + index
        )
        scenario = f"rho_{float(rho):+.1f}".replace("+", "p").replace("-", "m").replace(".", "p")
        selected = frame[frame.selected].copy()
        need = int(
            config["v31_validation"]["robustness"][
                "selection_inference_cases_per_correlation"
            ]
        )
        if len(selected) < need:
            raise RuntimeError(
                f"Selection scenario {scenario} retained {len(selected)} rows; need {need}."
            )
        chosen = selected.sample(n=need, random_state=260920 + index).reset_index(drop=True)
        chosen.insert(
            0, "case_id", [f"{scenario}_{value:03d}" for value in range(len(chosen))]
        )
        output = root / f"{scenario}_inference_cases.csv"
        legacy.atomic_csv(chosen, output)
        files[scenario] = {"path": str(output), "sha256": sha256_file(output)}
        summary["scenario"] = scenario
        summaries.append(summary)
    value = {
        "schema_version": 2,
        "scenarios": summaries,
        "templates": len(templates),
        "scenario_files": files,
        "population_model_caveat": "Controlled Gaussian-copula populations with uniform physical marginals are selection stress tests, not an astrophysical population prior.",
        "provenance": {
            **provenance(config, config_path, runtime_path, runtime),
            "raw_line_catalog_sha256": sha256_file(raw_path),
        },
    }
    atomic_json(value, root / "selection_prepare_summary_v39.json")
    return value


def case_provenance(
    config: dict,
    config_path: Path,
    runtime_path: Path,
    runtime: dict,
    input_path: Path,
    prepare_path: Path,
) -> dict:
    return {
        **provenance(config, config_path, runtime_path, runtime),
        "input_cases_sha256": sha256_file(input_path),
        "selection_prepare_summary_sha256": sha256_file(prepare_path),
    }


def run_case(task: dict, config_name: str, runtime_name: str) -> dict:
    config_path, runtime_path = Path(config_name), Path(runtime_name)
    config, runtime = load_context(config_path, runtime_path)
    activate_runtime()
    artifacts = inference_v3.load_artifacts(config, config_path)
    row = pd.Series(task["row"])
    case_id = str(row.case_id)
    record = {
        "schema_version": 2,
        "case_id": case_id,
        "truth_oh12": float(row.truth_oh12),
        "truth_logU": float(row.truth_logU),
        "provenance": task["provenance"],
    }
    started = time.perf_counter()
    try:
        result = inference_v3.infer_row(
            row,
            artifacts,
            config,
            stable_seed(case_id, 260930),
            1,
        )
        result.pop("samples")
        record.update(status="success", valid=bool(result["valid"]), result=result)
    except Exception as error:
        record.update(
            status="failed",
            valid=False,
            failure_reason=f"{type(error).__name__}: {error}",
        )
    record["elapsed_seconds"] = time.perf_counter() - started
    output = Path(runtime["outputs"]["selection_forward_root"]) / "posterior_cases" / f"{case_id}.json"
    atomic_json(record, output)
    return {
        "case_id": case_id,
        "status": record["status"],
        "valid": record["valid"],
        "elapsed_seconds": record["elapsed_seconds"],
    }


def tasks(
    config: dict,
    config_path: Path,
    runtime_path: Path,
    runtime: dict,
    retry_invalid: bool,
) -> list[dict]:
    root = Path(runtime["outputs"]["selection_forward_root"])
    prepare_path = root / "selection_prepare_summary_v39.json"
    if not prepare_path.is_file():
        raise FileNotFoundError("Run selection_forward_v39.py prepare first.")
    prepared = json.loads(prepare_path.read_text(encoding="utf-8"))
    pending = []
    for item in prepared["scenario_files"].values():
        input_path = Path(item["path"])
        expected = case_provenance(
            config, config_path, runtime_path, runtime, input_path, prepare_path
        )
        for _, row in pd.read_csv(input_path).iterrows():
            output = root / "posterior_cases" / f"{row.case_id}.json"
            reusable = False
            if output.is_file():
                try:
                    previous = json.loads(output.read_text(encoding="utf-8"))
                    reusable = (
                        previous.get("status") == "success"
                        and previous.get("provenance") == expected
                        and (not retry_invalid or previous.get("valid") is True)
                    )
                except (OSError, json.JSONDecodeError):
                    reusable = False
            if not reusable:
                pending.append({"row": row.to_dict(), "provenance": expected})
    return pending


def run(
    config_path: Path,
    runtime_path: Path,
    workers: int | None,
    max_cases: int | None,
    retry_invalid: bool,
) -> None:
    config, runtime = load_context(config_path, runtime_path)
    pending = tasks(config, config_path, runtime_path, runtime, retry_invalid)
    if max_cases is not None:
        pending = pending[:max_cases]
    if not pending:
        print("No pending selection-forward cases.", flush=True)
        return
    worker_count = int(workers or runtime["sampler_override"]["workers"])
    with ProcessPoolExecutor(
        max_workers=worker_count, max_tasks_per_child=1
    ) as executor:
        futures = {
            executor.submit(run_case, task, str(config_path), str(runtime_path)): task
            for task in pending
        }
        for future in as_completed(futures):
            value = future.result()
            print(
                f"selection={value['case_id']} status={value['status']} "
                f"valid={value['valid']} elapsed={value['elapsed_seconds']:.1f}s",
                flush=True,
            )


def bootstrap_spearman(
    x: np.ndarray, y: np.ndarray, seed: int, draws: int = 2000
) -> list[float]:
    if len(x) < 4:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        indices = rng.integers(0, len(x), len(x))
        value = spearmanr(x[indices], y[indices]).statistic
        if np.isfinite(value):
            estimates.append(value)
    return np.quantile(estimates, [0.025, 0.975]).astype(float).tolist()


def summarize(config_path: Path, runtime_path: Path) -> dict:
    config, runtime = load_context(config_path, runtime_path)
    root = Path(runtime["outputs"]["selection_forward_root"])
    prepare_path = root / "selection_prepare_summary_v39.json"
    prepared = json.loads(prepare_path.read_text(encoding="utf-8"))
    expected_ids, provenance_by_id = set(), {}
    for item in prepared["scenario_files"].values():
        input_path = Path(item["path"])
        expected = case_provenance(
            config, config_path, runtime_path, runtime, input_path, prepare_path
        )
        for case_id in pd.read_csv(input_path, usecols=["case_id"]).case_id:
            expected_ids.add(case_id)
            provenance_by_id[case_id] = expected
    case_paths = sorted((root / "posterior_cases").glob("*.json"))
    cases = [json.loads(path.read_text(encoding="utf-8")) for path in case_paths]
    actual_ids = {case.get("case_id") for case in cases}
    if actual_ids != expected_ids or len(cases) != len(expected_ids):
        raise RuntimeError(
            f"Selection-forward inference incomplete: {len(actual_ids & expected_ids)}/"
            f"{len(expected_ids)}; extra={sorted(actual_ids - expected_ids)[:5]}."
        )
    stale = [
        case["case_id"]
        for case in cases
        if case.get("provenance") != provenance_by_id.get(case["case_id"])
    ]
    if stale:
        raise RuntimeError(f"Stale selection-forward cases: {stale[:10]}")

    outputs = []
    minimum_valid = float(runtime["acceptance"]["selection_forward_minimum_valid_fraction"])
    for scenario_index, scenario in enumerate(prepared["scenarios"]):
        block = [
            case
            for case in cases
            if case["case_id"].startswith(scenario["scenario"])
        ]
        valid = [
            case
            for case in block
            if case["status"] == "success" and case["valid"] is True
        ]
        true_oh = np.asarray([case["truth_oh12"] for case in valid], dtype=float)
        true_u = np.asarray([case["truth_logU"] for case in valid], dtype=float)
        inferred = []
        for case in valid:
            order = case["result"]["parameter_names"]
            inferred.append(
                (
                    case["result"]["q50"][order.index("oh12")],
                    case["result"]["q50"][order.index("logU")],
                )
            )
        inferred = np.asarray(inferred, dtype=float)
        valid_fraction = len(valid) / len(block)
        finite = len(valid) >= 4 and np.isfinite(inferred).all()
        true_rho = float(spearmanr(true_oh, true_u).statistic) if finite else None
        inferred_rho = (
            float(spearmanr(inferred[:, 0], inferred[:, 1]).statistic)
            if finite
            else None
        )
        outputs.append(
            {
                **scenario,
                "inference_cases": len(block),
                "valid_inference_cases": len(valid),
                "sampler_valid_fraction": valid_fraction,
                "correlations_use_only_sampler_valid_cases": True,
                "inference_subsample_true_spearman": true_rho,
                "inference_subsample_true_spearman_bootstrap95": bootstrap_spearman(
                    true_oh, true_u, 39100 + scenario_index
                )
                if finite
                else None,
                "inferred_posterior_median_spearman": inferred_rho,
                "inferred_posterior_median_spearman_bootstrap95": bootstrap_spearman(
                    inferred[:, 0], inferred[:, 1], 39200 + scenario_index
                )
                if finite
                else None,
                "passed": bool(valid_fraction >= minimum_valid and finite),
            }
        )
    passed = all(value["passed"] for value in outputs)
    summary = {
        "schema_version": 2,
        "selection_forward_gate_passed": bool(passed),
        "exact_selection_waterfall_reproduced": [
            "four-line raw S/N>5",
            "Kauffmann BPT",
            "EW(Halpha)>14 A",
        ],
        "scenarios": outputs,
        "interpretation_rule": "Population O/H--U claims must be compared with the rho_parent -> rho_selected -> rho_inferred mapping and its uncertainty, not with the catalog correlation alone.",
        "population_model_caveat": prepared["population_model_caveat"],
        "provenance": prepared["provenance"],
    }
    output = root / "selection_forward_summary_v39.json"
    atomic_json(summary, output)
    print(json.dumps(summary, indent=2))
    if not passed:
        raise SystemExit(2)
    return summary


def status(config_path: Path, runtime_path: Path) -> dict:
    config, runtime = load_context(config_path, runtime_path)
    expected = len(config["v31_validation"]["robustness"]["selection_true_correlations"]) * int(
        config["v31_validation"]["robustness"]["selection_inference_cases_per_correlation"]
    )
    root = Path(runtime["outputs"]["selection_forward_root"]) / "posterior_cases"
    records = []
    for path in root.glob("*.json") if root.exists() else []:
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            pass
    prepare_path = Path(runtime["outputs"]["selection_forward_root"]) / "selection_prepare_summary_v39.json"
    expected_by_id = {}
    if prepare_path.is_file():
        prepared = json.loads(prepare_path.read_text(encoding="utf-8"))
        for item in prepared.get("scenario_files", {}).values():
            input_path = Path(item["path"])
            expected_provenance = case_provenance(
                config, config_path, runtime_path, runtime, input_path, prepare_path
            )
            for case_id in pd.read_csv(input_path, usecols=["case_id"]).case_id:
                expected_by_id[case_id] = expected_provenance
    current = [
        row
        for row in records
        if row.get("provenance") == expected_by_id.get(row.get("case_id"))
    ]
    return {
        "expected": expected,
        "completed": len(current),
        "stale_records_excluded": len(records) - len(current),
        "successful": sum(row.get("status") == "success" for row in current),
        "valid": sum(row.get("status") == "success" and row.get("valid") is True for row in current),
        "failed_or_invalid": sum(row.get("status") != "success" or row.get("valid") is not True for row in current),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "summarize", "status"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--runtime", default="config/runtime_v39.yaml")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--retry-invalid", action="store_true")
    args = parser.parse_args()
    config_path, runtime_path = Path(args.config), Path(args.runtime)
    if args.action == "prepare":
        print(json.dumps(prepare(config_path, runtime_path), indent=2))
    elif args.action == "run":
        run(config_path, runtime_path, args.workers, args.max_cases, args.retry_invalid)
    elif args.action == "summarize":
        summarize(config_path, runtime_path)
    else:
        print(json.dumps(status(config_path, runtime_path), indent=2))


if __name__ == "__main__":
    main()
