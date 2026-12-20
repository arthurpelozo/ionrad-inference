"""Exploratory v4.2.4 diagnosis of O/H branch selection in the v4.1.0 reference.

For every probability-sample galaxy the script locates the best solution inside
a low-O/H and a high-O/H interval of the frozen v4.1.0 posterior (same emulator,
likelihood, priors and observation table), decomposes the fit line by line and
compares both optima with what the v4.1.0 Nautilus run recorded.  An optional
action reruns Nautilus restricted to the high-O/H interval on a small subset to
check the posterior mass assigned to that branch.

Nothing here modifies v4.1.0, v4.2.2 or v4.2.3 products or authorizes
population reporting.  Results are exploratory diagnostics.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from scipy.special import erf
import yaml

from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


SCRIPT = Path(__file__)
PARAMETERS = [
    "oh12",
    "logU",
    "logNO",
    "lognH",
    "source_logAgeYr",
    "stellar_logZ_absolute",
    "delta_logSII",
    "ebv",
    "log_flux_scale",
]


def load_settings(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def set_threads(count: int) -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(count)


class Context:
    """Frozen v4.1.0 inputs, loaded exactly as the reference runner loads them."""

    def __init__(self, settings_path: Path):
        from inference_v3 import load_artifacts
        from run_reference_stage1000_v410 import load_context
        from screen_observation_model_v40 import required_columns

        self.settings_path = settings_path
        self.settings = load_settings(settings_path)
        (
            self.reference,
            base_path,
            base,
            self.config,
            self.amendment406,
            self.sigma,
            _scope,
            self.rows,
            _checks,
            self.reference_provenance,
        ) = load_context(Path(self.settings["reference_settings"]))
        self.artifacts = load_artifacts(self.config, base_path)
        self.observations = pd.read_csv(
            Path(self.amendment406["observation_table"]["output"]),
            usecols=required_columns(list(base["emulator"]["targets"])),
        )
        self.benchmark = pd.read_csv(self.settings["benchmark_table"])
        self.reference_root = Path(self.reference["output_root"])
        self.output_root = Path(self.settings["output_root"])
        self.provenance = {
            "settings_sha256": file_sha256(settings_path),
            "script_sha256": file_sha256(SCRIPT),
            "benchmark_table_sha256": file_sha256(Path(self.settings["benchmark_table"])),
            "reference": self.reference_provenance,
        }

    def panel(self) -> pd.DataFrame:
        rows = self.rows[self.rows.panel == self.settings["panel"]].copy()
        columns = [
            "analysis_order",
            "row_index",
            "source_row",
            "total_logMstar",
            "mpa_cl01_oh12_median",
            "pp04_n2_oh12",
            "pp04_o3n2_oh12",
            "n2_index",
            "o3n2_index",
        ]
        merged = rows.merge(
            self.benchmark[columns],
            on=["analysis_order", "row_index"],
            how="left",
            suffixes=("", "_benchmark"),
            validate="one_to_one",
        )
        if merged.source_row_benchmark.isna().any():
            raise RuntimeError("Probability rows missing from the v4.2.2 benchmark table.")
        if (merged.source_row.astype(int) != merged.source_row_benchmark.astype(int)).any():
            raise RuntimeError("Benchmark/stage source_row mismatch.")
        return merged.sort_values("analysis_order").reset_index(drop=True)

    def build(self, row):
        from inference_sampler_v406 import VectorizedFluxPosteriorV406
        from inference_v40 import build_flux_observation_v40
        from run_sii_exact_pilot_v406 import NestedTargetV406

        observed = self.observations.iloc[int(row.row_index)]
        if int(observed.source_row) != int(row.source_row):
            raise RuntimeError("Observation/source-row identity mismatch.")
        observation = build_flux_observation_v40(
            observed,
            self.artifacts,
            int(self.config["inference"]["minimum_usable_lines"]),
            self.config,
        )
        posterior = VectorizedFluxPosteriorV406(
            observation,
            self.artifacts,
            self.config,
            self.amendment406["sii_amplitude_nuisance"],
            self.sigma,
        )
        target = NestedTargetV406(posterior, self.amendment406["sii_amplitude_nuisance"])
        if posterior.parameter_names != PARAMETERS:
            raise RuntimeError(f"Unexpected parameter order {posterior.parameter_names}.")
        return observation, posterior, target

    def reference_case(self, order: int, row_index: int):
        from run_reference_stage1000_v410 import case_path, sample_path

        case = json.loads(case_path(self.reference_root, order, row_index).read_text(encoding="utf-8"))
        samples_file = sample_path(self.reference_root, order, row_index)
        if case.get("sample_file_sha256") != file_sha256(samples_file):
            raise RuntimeError(f"Saved sample hash mismatch for order {order}.")
        samples = np.load(samples_file)["samples"].astype(float)
        return case, samples


# ----------------------------------------------------------------------------
# Branch-restricted parameterization
# ----------------------------------------------------------------------------


def to_theta(target, unit, low: float, high: float) -> np.ndarray:
    unit = np.clip(np.atleast_2d(np.asarray(unit, dtype=float)), 0.0, 1.0)
    theta = np.asarray(target.prior_transform(unit), dtype=float)
    theta[:, 0] = low + unit[:, 0] * (high - low)
    return theta


def to_unit(target, theta, low: float, high: float) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    bounds = np.asarray(target.bounds, dtype=float)
    unit = (theta - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    unit[0] = (theta[0] - low) / (high - low)
    e = target.ebv_index
    probability = erf(theta[e] / (target.ebv_sigma * np.sqrt(2.0)))
    unit[e] = (probability - target.ebv_cdf_low) / (target.ebv_cdf_high - target.ebv_cdf_low)
    n = target.nuisance_index
    probability = 0.5 * (
        1.0 + erf((theta[n] - target.nuisance_mean) / (target.nuisance_sigma * np.sqrt(2.0)))
    )
    unit[n] = (probability - target.nuisance_cdf_low) / (
        target.nuisance_cdf_high - target.nuisance_cdf_low
    )
    return np.clip(unit, 0.0, 1.0)


def evaluate(target, theta, kind: str) -> np.ndarray:
    theta = np.atleast_2d(np.asarray(theta, dtype=float))
    if kind == "log_posterior":
        return np.asarray(target.posterior(theta), dtype=float)
    if kind == "log_likelihood":
        return np.asarray(target.log_likelihood(theta), dtype=float)
    raise ValueError(kind)


def edges(theta: np.ndarray, bounds: np.ndarray, branch: tuple[float, float], fraction: float) -> list[str]:
    flagged = []
    for index, name in enumerate(PARAMETERS):
        low, high = bounds[index]
        tolerance = fraction * (high - low)
        if theta[index] <= low + tolerance:
            flagged.append(f"{name}:grid_lower")
        elif theta[index] >= high - tolerance:
            flagged.append(f"{name}:grid_upper")
    tolerance = fraction * (bounds[0, 1] - bounds[0, 0])
    if branch[0] > bounds[0, 0] and theta[0] <= branch[0] + tolerance:
        flagged.append("oh12:branch_limit_low")
    if branch[1] < bounds[0, 1] and theta[0] >= branch[1] - tolerance:
        flagged.append("oh12:branch_limit_high")
    return flagged


def line_terms(posterior, theta: np.ndarray) -> dict:
    model = posterior.model_fluxes(theta)
    covariance = posterior._nominal_covariance(theta, model)
    residual = posterior.observation.fluxes - model
    precision = np.linalg.inv(covariance)
    weighted = precision @ residual
    diagonal = np.diag(precision)
    conditional = -0.5 * (weighted**2 / diagonal + np.log(2.0 * np.pi / diagonal))
    marginal = residual / np.sqrt(np.diag(covariance))
    _, logdet = np.linalg.slogdet(covariance)
    names = ["Hb", *posterior.observation.targets]
    all_names, standardized = posterior.posterior_predictive_residuals(theta)
    diagnostic = {
        name: float(value)
        for name, value in zip(all_names, standardized)
        if name not in names
    }
    hb_model = float(model[0])
    return {
        "quadratic": float(residual @ weighted),
        "logdet": float(logdet),
        "lines": {
            name: {
                "model_over_model_hb": float(model[index] / hb_model),
                "marginal_z": float(marginal[index]),
                "conditional_log_density": float(conditional[index]),
            }
            for index, name in enumerate(names)
        },
        "diagnostic_only_marginal_z": diagnostic,
    }


def branch_optimum(target, posterior, branch, starts, seed: int, options: dict) -> dict:
    low, high = map(float, branch)
    dimension = target.ndim

    def batch_negative(columns: np.ndarray) -> np.ndarray:
        values = evaluate(target, to_theta(target, columns.T, low, high), "log_posterior")
        return np.where(np.isfinite(values), -values, 1.0e30)

    def scalar_negative(unit: np.ndarray, kind: str) -> float:
        value = float(evaluate(target, to_theta(target, unit, low, high), kind)[0])
        return -value if np.isfinite(value) else 1.0e30

    x0 = None
    start_units = [to_unit(target, theta, low, high) for theta in starts]
    if start_units:
        values = [scalar_negative(unit, "log_posterior") for unit in start_units]
        x0 = start_units[int(np.argmin(values))]
    started = time.perf_counter()
    result = differential_evolution(
        batch_negative,
        bounds=[(0.0, 1.0)] * dimension,
        popsize=int(options["popsize"]),
        maxiter=int(options["maxiter"]),
        tol=float(options["tolerance"]),
        seed=seed,
        init="latinhypercube",
        polish=False,
        vectorized=True,
        updating="deferred",
        x0=x0,
    )
    powell = {
        "xtol": 1.0e-6,
        "ftol": 1.0e-9,
        "maxfev": int(options["powell_maxfev"]),
    }
    polished = minimize(
        scalar_negative,
        result.x,
        args=("log_posterior",),
        method="Powell",
        bounds=[(0.0, 1.0)] * dimension,
        options=powell,
    )
    unit_map = polished.x if polished.fun <= result.fun else result.x
    theta_map = to_theta(target, unit_map, low, high)[0]
    likelihood = minimize(
        scalar_negative,
        unit_map,
        args=("log_likelihood",),
        method="Powell",
        bounds=[(0.0, 1.0)] * dimension,
        options=powell,
    )
    theta_mle = to_theta(target, likelihood.x, low, high)[0]
    log_post_map = float(evaluate(target, theta_map, "log_posterior")[0])
    log_like_map = float(evaluate(target, theta_map, "log_likelihood")[0])
    log_like_mle = float(evaluate(target, theta_mle, "log_likelihood")[0])
    if log_like_mle < log_like_map:
        theta_mle, log_like_mle = theta_map, log_like_map
    bounds = np.asarray(posterior.bounds, dtype=float)
    fraction = float(options["edge_tolerance_fraction"])
    return {
        "oh12_interval": [low, high],
        "map": {
            "theta": dict(zip(PARAMETERS, map(float, theta_map))),
            "log_posterior": log_post_map,
            "log_likelihood": log_like_map,
            "prior_kernel": log_post_map - log_like_map,
            "edges": edges(theta_map, bounds, (low, high), fraction),
            "line_terms": line_terms(posterior, theta_map),
        },
        "max_likelihood": {
            "theta": dict(zip(PARAMETERS, map(float, theta_mle))),
            "log_likelihood": log_like_mle,
            "edges": edges(theta_mle, bounds, (low, high), fraction),
        },
        "optimizer": {
            "differential_evolution_evaluations": int(result.nfev),
            "differential_evolution_success": bool(result.success),
            "powell_evaluations": int(polished.nfev) + int(likelihood.nfev),
            "seconds": time.perf_counter() - started,
            "saved_sample_start_used": x0 is not None,
        },
    }


def sample_summary(samples: np.ndarray) -> dict:
    oh12 = samples[:, 0]
    quantiles = {
        name: np.percentile(samples[:, index], [16, 50, 84]).tolist()
        for index, name in enumerate(PARAMETERS[:3])
    }
    return {
        "draws": int(len(samples)),
        "oh12_q16_q50_q84": quantiles["oh12"],
        "logU_q16_q50_q84": quantiles["logU"],
        "logNO_q16_q50_q84": quantiles["logNO"],
        "fraction_oh12_ge_8p4": float(np.mean(oh12 >= 8.4)),
        "fraction_oh12_ge_8p3": float(np.mean(oh12 >= 8.3)),
        "fraction_oh12_le_8p2": float(np.mean(oh12 <= 8.2)),
        "maximum_oh12": float(np.max(oh12)),
    }


def observed_summary(observation) -> dict:
    fluxes = observation.fluxes
    errors = np.sqrt(np.diag(observation.covariance))
    names = ["Hb", *observation.targets]
    return {
        name: {"flux_over_hb": float(fluxes[index] / fluxes[0]), "scaled_snr": float(fluxes[index] / errors[index])}
        for index, name in enumerate(names)
    }


# ----------------------------------------------------------------------------
# Actions
# ----------------------------------------------------------------------------


def case_file(root: Path, order: int) -> Path:
    return root / "cases" / f"case_{order:04d}.json"


def analyze_case(context: Context, row, seed: int) -> dict:
    started = time.perf_counter()
    order, row_index = int(row.analysis_order), int(row.row_index)
    record = {
        "schema_version": 1,
        "scientific_role": context.settings["scientific_role"],
        "analysis_order": order,
        "row_index": row_index,
        "source_row": int(row.source_row),
        "plate": int(row.plate),
        "mjd": int(row.mjd),
        "fiber": int(row.fiber),
        "object_group_id": int(row.object_group_id),
        "total_logMstar": None if pd.isna(row.total_logMstar) else float(row.total_logMstar),
        "comparators": {
            "mpa_cl01_oh12_median": None if pd.isna(row.mpa_cl01_oh12_median) else float(row.mpa_cl01_oh12_median),
            "pp04_n2_oh12": None if pd.isna(row.pp04_n2_oh12) else float(row.pp04_n2_oh12),
            "pp04_o3n2_oh12": None if pd.isna(row.pp04_o3n2_oh12) else float(row.pp04_o3n2_oh12),
            "n2_index": None if pd.isna(row.n2_index) else float(row.n2_index),
            "o3n2_index": None if pd.isna(row.o3n2_index) else float(row.o3n2_index),
        },
        "status": "failed",
        "provenance": context.provenance,
    }
    try:
        observation, posterior, target = context.build(row)
        case, samples = context.reference_case(order, row_index)
        if int(case["source_row"]) != int(row.source_row) or int(case["analysis_order"]) != order:
            raise RuntimeError("Reference case identity mismatch.")
        log_post_samples = np.asarray(posterior(samples), dtype=float)
        options = context.settings["optimizer"]
        branches = {}
        for offset, (name, interval) in enumerate(context.settings["branches"].items()):
            low, high = map(float, interval)
            inside = (samples[:, 0] >= low) & (samples[:, 0] <= high)
            starts = []
            if options.get("saved_sample_starts") and inside.any():
                starts.append(samples[np.argmax(np.where(inside, log_post_samples, -np.inf))])
            branches[name] = branch_optimum(
                target, posterior, interval, starts, seed + 1009 * offset, options
            )
        best_optimizer_like = max(branch["max_likelihood"]["log_likelihood"] for branch in branches.values())
        nautilus_max = float(case["diagnostics"]["maximum_log_likelihood"])
        record.update(
            status="success",
            fitted_lines=["Hb", *observation.targets],
            observed=observed_summary(observation),
            reference={
                "valid": bool(case.get("valid")),
                "nautilus_maximum_log_likelihood": nautilus_max,
                "nautilus_log_evidence": float(case["diagnostics"]["log_evidence"]),
                "ppc_p_value": float(case["posterior_predictive"]["posterior_predictive_p_value"]),
                "samples": sample_summary(samples),
            },
            branches=branches,
            comparison={
                "delta_log_posterior_map_high_minus_low": branches["high"]["map"]["log_posterior"] - branches["low"]["map"]["log_posterior"],
                "delta_max_log_likelihood_high_minus_low": branches["high"]["max_likelihood"]["log_likelihood"] - branches["low"]["max_likelihood"]["log_likelihood"],
                "optimizer_max_log_likelihood": best_optimizer_like,
                "optimizer_minus_nautilus_max_log_likelihood": best_optimizer_like - nautilus_max,
            },
        )
    except Exception as error:  # fail closed, keep the record
        record["failure_reason"] = f"{type(error).__name__}: {error}"
    record["elapsed_seconds"] = time.perf_counter() - started
    return record


def existing_success(path: Path, provenance: dict) -> bool:
    if not path.is_file():
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return value.get("status") == "success" and value.get("provenance") == provenance


def run_shard(settings_path: str, shard: int, shards: int, limit: int | None) -> dict:
    settings = load_settings(Path(settings_path))
    set_threads(int(settings["execution"]["blas_threads_per_process"]))
    context = Context(Path(settings_path))
    panel = context.panel()
    if limit is not None:
        panel = panel.iloc[:limit]
    selected = panel.iloc[shard::shards]
    root = context.output_root
    heartbeat = root / f"heartbeat_{shard:02d}.json"
    started = time.perf_counter()
    done = failed = 0
    pending = [row for row in selected.itertuples(index=False) if not existing_success(case_file(root, int(row.analysis_order)), context.provenance)]
    for row in pending:
        seed = int(settings["optimizer"]["seed"]) + 7919 * int(row.analysis_order)
        record = analyze_case(context, row, seed)
        atomic_json(record, case_file(root, int(row.analysis_order)))
        done += 1
        failed += record["status"] != "success"
        atomic_json(
            {
                "status": "running",
                "shard": shard,
                "completed": done,
                "pending_at_start": len(pending),
                "failed": failed,
                "elapsed_seconds": time.perf_counter() - started,
                "last_analysis_order": int(row.analysis_order),
            },
            heartbeat,
        )
    result = {
        "status": "complete",
        "shard": shard,
        "completed": done,
        "pending_at_start": len(pending),
        "failed": failed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json(result, heartbeat)
    return result


def run(settings_path: Path, workers: int | None, limit: int | None) -> None:
    settings = load_settings(settings_path)
    count = int(workers or settings["execution"]["workers"])
    root = Path(settings["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    progress = root / "progress_v424.json"
    started = time.perf_counter()
    atomic_json({"status": "running", "workers": count, "limit": limit}, progress)
    results = []
    with ProcessPoolExecutor(max_workers=count, max_tasks_per_child=1) as executor:
        futures = {
            executor.submit(run_shard, str(settings_path), shard, count, limit): shard
            for shard in range(count)
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result), flush=True)
    atomic_json(
        {
            "status": "complete",
            "workers": count,
            "limit": limit,
            "shards": results,
            "elapsed_seconds": time.perf_counter() - started,
        },
        progress,
    )


# ----------------------------------------------------------------------------
# Restricted-branch evidence on a small subset
# ----------------------------------------------------------------------------


def evidence_subset(context: Context) -> pd.DataFrame:
    rules = context.settings["evidence_subset"]
    panel = context.panel()
    rng = np.random.default_rng(int(rules["seed"]))
    chosen = []
    for stratum in rules["strata"]:
        pool = panel[
            (panel.total_logMstar > float(stratum["log_mstar_min"]))
            & (panel.total_logMstar <= float(stratum["log_mstar_max"]))
        ].sort_values("analysis_order")
        picked = rng.choice(len(pool), size=int(stratum["count"]), replace=False)
        part = pool.iloc[np.sort(picked)].copy()
        part["stratum"] = stratum["name"]
        chosen.append(part)
    return pd.concat(chosen).reset_index(drop=True)


def evidence_one(settings_path: str, order: int) -> dict:
    from benchmark_samplers_v404 import run_nautilus

    settings = load_settings(Path(settings_path))
    set_threads(int(settings["execution"]["blas_threads_per_process"]))
    context = Context(Path(settings_path))
    subset = evidence_subset(context)
    row = next(r for r in subset.itertuples(index=False) if int(r.analysis_order) == order)
    started = time.perf_counter()
    _, posterior, target = context.build(row)
    case, samples = context.reference_case(int(row.analysis_order), int(row.row_index))
    low, high = map(float, settings["branches"][settings["evidence_subset"]["restricted_branch"]])
    full_low, full_high = map(float, posterior.bounds[0])
    target.bounds = np.asarray(target.bounds, dtype=float).copy()
    target.bounds[0] = [low, high]
    seed = int(settings["evidence_subset"]["seed"]) + 104729 * order
    _, _, diagnostics = run_nautilus(
        target, context.reference, seed, False, settings["evidence_subset"]["nautilus_profile"]
    )
    prior_fraction = (high - low) / (full_high - full_low)
    log_z_total = float(case["diagnostics"]["log_evidence"])
    log_ratio = np.log(prior_fraction) + diagnostics["log_evidence"] - log_z_total
    record = {
        "schema_version": 1,
        "analysis_order": order,
        "row_index": int(row.row_index),
        "source_row": int(row.source_row),
        "stratum": str(row.stratum),
        "total_logMstar": float(row.total_logMstar),
        "restricted_oh12_interval": [low, high],
        "prior_fraction": prior_fraction,
        "restricted_diagnostics": diagnostics,
        "v410_log_evidence": log_z_total,
        "estimated_posterior_mass_high": float(np.exp(log_ratio)),
        "v410_sample_fraction_oh12_ge_8p4": float(np.mean(samples[:, 0] >= 8.4)),
        "elapsed_seconds": time.perf_counter() - started,
        "provenance": context.provenance,
    }
    atomic_json(record, context.output_root / "evidence" / f"evidence_{order:04d}.json")
    return record


def evidence(settings_path: Path) -> None:
    settings = load_settings(settings_path)
    context = Context(settings_path)
    subset = evidence_subset(context)
    root = context.output_root / "evidence"
    root.mkdir(parents=True, exist_ok=True)
    subset.to_csv(root / "evidence_subset_v424.csv", index=False)
    pending = [
        int(order)
        for order in subset.analysis_order
        if not (root / f"evidence_{int(order):04d}.json").is_file()
    ]
    print(f"evidence subset {subset.analysis_order.tolist()} pending {pending}", flush=True)
    workers = int(settings["evidence_subset"]["workers"])
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as executor:
        futures = {executor.submit(evidence_one, str(settings_path), order): order for order in pending}
        for future in as_completed(futures):
            record = future.result()
            print(
                f"order={record['analysis_order']} P_high={record['estimated_posterior_mass_high']:.4f} "
                f"sample_fraction={record['v410_sample_fraction_oh12_ge_8p4']:.4f} "
                f"seconds={record['elapsed_seconds']:.0f}",
                flush=True,
            )


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------


def te_references(mass: np.ndarray, settings: dict) -> dict:
    refs = settings["reporting"]["te_mass_metallicity_references"]
    am = refs["andrews_martini_2013"]
    cu = refs["curti_2020"]
    return {
        "andrews_martini_2013": am["asymptotic_oh12"]
        - np.log10(1.0 + (10.0 ** am["log_turnover_mass"] / 10.0**mass) ** am["gamma"]),
        "curti_2020": cu["z0"]
        - (cu["gamma"] / cu["beta"]) * np.log10(1.0 + (10.0**mass / 10.0 ** cu["log_m0"]) ** (-cu["beta"])),
    }


def flatten(record: dict) -> dict:
    row = {
        "analysis_order": record["analysis_order"],
        "row_index": record["row_index"],
        "source_row": record["source_row"],
        "status": record["status"],
        "total_logMstar": record["total_logMstar"],
        **{key: value for key, value in record["comparators"].items()},
    }
    if record["status"] != "success":
        row["failure_reason"] = record.get("failure_reason")
        return row
    reference = record["reference"]
    row.update(
        nautilus_max_log_likelihood=reference["nautilus_maximum_log_likelihood"],
        ppc_p_value=reference["ppc_p_value"],
        oh12_q16=reference["samples"]["oh12_q16_q50_q84"][0],
        oh12_q50=reference["samples"]["oh12_q16_q50_q84"][1],
        oh12_q84=reference["samples"]["oh12_q16_q50_q84"][2],
        logNO_q50=reference["samples"]["logNO_q16_q50_q84"][1],
        logU_q50=reference["samples"]["logU_q16_q50_q84"][1],
        sample_fraction_oh12_ge_8p4=reference["samples"]["fraction_oh12_ge_8p4"],
        sample_fraction_oh12_ge_8p3=reference["samples"]["fraction_oh12_ge_8p3"],
        observed_OIII4363_snr=record["observed"].get("OIII4363_Hb", {}).get("scaled_snr"),
        observed_OIII4363_over_hb=record["observed"].get("OIII4363_Hb", {}).get("flux_over_hb"),
        **record["comparison"],
    )
    for name, branch in record["branches"].items():
        theta = branch["map"]["theta"]
        for parameter in PARAMETERS:
            row[f"{name}_map_{parameter}"] = theta[parameter]
        row[f"{name}_map_log_posterior"] = branch["map"]["log_posterior"]
        row[f"{name}_map_log_likelihood"] = branch["map"]["log_likelihood"]
        row[f"{name}_map_prior_kernel"] = branch["map"]["prior_kernel"]
        row[f"{name}_map_quadratic"] = branch["map"]["line_terms"]["quadratic"]
        row[f"{name}_map_logdet"] = branch["map"]["line_terms"]["logdet"]
        row[f"{name}_map_edges"] = ";".join(branch["map"]["edges"])
        row[f"{name}_max_log_likelihood"] = branch["max_likelihood"]["log_likelihood"]
        for line, terms in branch["map"]["line_terms"]["lines"].items():
            row[f"{name}_z_{line}"] = terms["marginal_z"]
            row[f"{name}_cond_{line}"] = terms["conditional_log_density"]
    return row


def summarize(settings_path: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    settings = load_settings(settings_path)
    root = Path(settings["output_root"])
    files = sorted((root / "cases").glob("case_*.json"))
    records = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    frame = pd.DataFrame([flatten(record) for record in records]).sort_values("analysis_order")
    frame.to_csv(root / "branch_diagnosis_rows_v424.csv", index=False)
    ok = frame[frame.status == "success"].copy()
    lines = sorted({column[len("low_cond_"):] for column in ok.columns if column.startswith("low_cond_")})
    for line in lines:
        ok[f"cond_low_minus_high_{line}"] = ok[f"low_cond_{line}"] - ok[f"high_cond_{line}"]
    mass_ok = ok[ok.total_logMstar > 6].copy()
    refs = te_references(mass_ok.total_logMstar.to_numpy(), settings)
    mass_ok["te_am13"] = refs["andrews_martini_2013"]
    mass_ok["te_c20"] = refs["curti_2020"]
    bins = settings["reporting"]["mass_bins"]
    mass_ok["mass_bin"] = pd.cut(mass_ok.total_logMstar, bins)
    by_bin = []
    for interval, group in mass_ok.groupby("mass_bin", observed=True):
        high_at_edge = group.high_map_edges.fillna("").str.contains("oh12:grid_upper")
        high_at_limit = group.high_map_edges.fillna("").str.contains("oh12:branch_limit_low")
        by_bin.append(
            {
                "mass_bin": str(interval),
                "n": int(len(group)),
                "median_ionrad_oh12_q50": float(group.oh12_q50.median()),
                "median_high_branch_map_oh12": float(group.high_map_oh12.median()),
                "median_low_branch_map_oh12": float(group.low_map_oh12.median()),
                "median_te_am13": float(group.te_am13.median()),
                "median_mpa_t04": float(group.mpa_cl01_oh12_median[group.mpa_cl01_oh12_median > 0].median()),
                "median_delta_log_posterior_high_minus_low": float(group.delta_log_posterior_map_high_minus_low.median()),
                "median_delta_max_log_likelihood_high_minus_low": float(group.delta_max_log_likelihood_high_minus_low.median()),
                "fraction_high_map_better": float(np.mean(group.delta_log_posterior_map_high_minus_low > 0)),
                "fraction_high_within_1_of_low": float(np.mean(group.delta_log_posterior_map_high_minus_low > -1.0)),
                "fraction_high_map_at_grid_upper_oh12": float(np.mean(high_at_edge)),
                "fraction_high_map_at_branch_lower_limit": float(np.mean(high_at_limit)),
                "median_sample_fraction_oh12_ge_8p4": float(group.sample_fraction_oh12_ge_8p4.median()),
                "median_high_map_logNO": float(group.high_map_logNO.median()),
                "median_low_map_logNO": float(group.low_map_logNO.median()),
                "median_cond_low_minus_high_by_line": {
                    line: float(group[f"cond_low_minus_high_{line}"].median()) for line in lines
                },
            }
        )
    massive = mass_ok[mass_ok.total_logMstar > 10.0]
    summary = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "cases": int(len(frame)),
        "successful": int(len(ok)),
        "failed": int((frame.status != "success").sum()),
        "with_valid_mass": int(len(mass_ok)),
        "optimizer_check": {
            "median_optimizer_minus_nautilus_max_log_likelihood": float(ok.optimizer_minus_nautilus_max_log_likelihood.median()),
            "fraction_optimizer_at_least_nautilus_minus_0p1": float(np.mean(ok.optimizer_minus_nautilus_max_log_likelihood >= -0.1)),
            "minimum_optimizer_minus_nautilus": float(ok.optimizer_minus_nautilus_max_log_likelihood.min()),
        },
        "spearman_with_mass": {
            "ionrad_oh12_q50": float(spearmanr(mass_ok.total_logMstar, mass_ok.oh12_q50).statistic),
            "high_branch_map_oh12": float(spearmanr(mass_ok.total_logMstar, mass_ok.high_map_oh12).statistic),
            "delta_log_posterior_high_minus_low": float(spearmanr(mass_ok.total_logMstar, mass_ok.delta_log_posterior_map_high_minus_low).statistic),
            "sample_fraction_oh12_ge_8p4": float(spearmanr(mass_ok.total_logMstar, mass_ok.sample_fraction_oh12_ge_8p4).statistic),
        },
        "massive_log_mstar_gt_10": {
            "n": int(len(massive)),
            "median_delta_log_posterior_high_minus_low": float(massive.delta_log_posterior_map_high_minus_low.median()),
            "median_delta_max_log_likelihood_high_minus_low": float(massive.delta_max_log_likelihood_high_minus_low.median()),
            "fraction_high_map_better": float(np.mean(massive.delta_log_posterior_map_high_minus_low > 0)),
            "fraction_abs_delta_log_posterior_lt_1": float(np.mean(massive.delta_log_posterior_map_high_minus_low.abs() < 1.0)),
            "fraction_high_map_at_grid_upper_oh12": float(np.mean(massive.high_map_edges.fillna("").str.contains("oh12:grid_upper"))),
            "median_sample_fraction_oh12_ge_8p4": float(massive.sample_fraction_oh12_ge_8p4.median()),
            "fraction_sample_fraction_oh12_ge_8p4_below_0p16": float(np.mean(massive.sample_fraction_oh12_ge_8p4 < 0.16)),
        },
        "by_mass_bin": by_bin,
        "interpretation_constraints": settings["interpretation_constraints"],
    }
    evidence_files = sorted((root / "evidence").glob("evidence_*.json"))
    if evidence_files:
        summary["restricted_high_branch_evidence"] = [
            {
                key: value
                for key, value in json.loads(path.read_text(encoding="utf-8")).items()
                if key in {
                    "analysis_order",
                    "stratum",
                    "total_logMstar",
                    "estimated_posterior_mass_high",
                    "v410_sample_fraction_oh12_ge_8p4",
                    "elapsed_seconds",
                }
            }
            for path in evidence_files
        ]
    summary["rows_sha256"] = file_sha256(root / "branch_diagnosis_rows_v424.csv")
    summary["provenance"] = {
        "settings_sha256": file_sha256(settings_path),
        "script_sha256": file_sha256(SCRIPT),
    }

    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    grid = np.linspace(8.3, 11.5, 100)
    curves = te_references(grid, settings)
    ax = axes[0, 0]
    ax.scatter(mass_ok.total_logMstar, mass_ok.oh12_q50, s=6, alpha=0.5, color="#b24a3b", label="IonRad v4.1.0 posterior median")
    ax.scatter(mass_ok.total_logMstar, mass_ok.high_map_oh12, s=6, alpha=0.5, color="#3b6fb2", label="best fit inside high-O/H interval")
    ax.plot(grid, curves["andrews_martini_2013"], color="black", lw=1.5, label="Te MZR, Andrews & Martini 2013")
    ax.plot(grid, curves["curti_2020"], color="black", lw=1.0, ls="--", label="Te MZR, Curti et al. 2020")
    ax.axhline(9.0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("log M* (MPA/JHU total)")
    ax.set_ylabel("12 + log(O/H)")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Posterior median vs high-branch optimum")
    ax = axes[0, 1]
    ax.scatter(mass_ok.total_logMstar, mass_ok.delta_log_posterior_map_high_minus_low.clip(-15, 15), s=6, alpha=0.5, color="#444444")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("log M*")
    ax.set_ylabel("log p(MAP high) - log p(MAP low), clipped at +-15")
    ax.set_title("Peak fit: high minus low O/H branch")
    ax = axes[1, 0]
    ax.scatter(mass_ok.total_logMstar, mass_ok.sample_fraction_oh12_ge_8p4, s=6, alpha=0.5, color="#444444")
    ax.set_xlabel("log M*")
    ax.set_ylabel("v4.1.0 posterior fraction with oh12 >= 8.4")
    ax.set_title("Posterior mass on the high-O/H branch")
    ax = axes[1, 1]
    heavy = mass_ok[mass_ok.total_logMstar > 10.0]
    medians = [heavy[f"cond_low_minus_high_{line}"].median() for line in lines]
    order = np.argsort(medians)
    ax.barh(np.array(lines)[order], np.array(medians)[order], color="#666666")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("median conditional log density, low minus high (log M* > 10)")
    ax.set_title("Which lines prefer the low branch (>0)")
    figure.tight_layout()
    figure.savefig(root / "branch_diagnosis_v424.png", dpi=150)
    plt.close(figure)
    summary["figure"] = str(root / "branch_diagnosis_v424.png")
    atomic_json(summary, root / "branch_diagnosis_summary_v424.json")
    print(json.dumps({key: summary[key] for key in ("cases", "successful", "failed", "optimizer_check", "spearman_with_mass", "massive_log_mstar_gt_10")}, indent=2))
    return summary


def status(settings_path: Path) -> dict:
    settings = load_settings(settings_path)
    root = Path(settings["output_root"])
    files = list((root / "cases").glob("case_*.json"))
    heartbeats = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(root.glob("heartbeat_*.json"))
    }
    value = {"case_files": len(files), "heartbeats": heartbeats}
    print(json.dumps(value, indent=2))
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "evidence", "summarize", "status"))
    parser.add_argument("--config", default="config/branch_diagnosis_v424.yaml")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--limit", type=int, help="only the first N probability cases (smoke test)")
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "run":
        run(path, args.workers, args.limit)
    elif args.action == "evidence":
        evidence(path)
    elif args.action == "summarize":
        summarize(path)
    else:
        status(path)


if __name__ == "__main__":
    main()
