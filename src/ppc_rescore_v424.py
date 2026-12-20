"""Re-score the posterior predictive check at adequate resolution (v4.2.4, handoff P0.4).

The recorded check (src/run_sii_exact_pilot_v406.py, posterior_predictive_summary)
drew 64 posterior points, one Gaussian replicate each, and reported
(1 + #{Q_rep >= Q_obs}) / 65.  Its floor, 1/65 = 0.0154, lies above the 0.01 lower
limit of the frozen interval, so a lower-tail failure could never be flagged.

For Gaussian replicates with the covariance used in Q, Q_rep is exactly
chi-square with n = number of fitted fluxes, so the predictive p-value is
mean_theta chi2.sf(Q_obs(theta), n).  This script evaluates that average over
400 saved posterior draws per case, cross-checks it with 4000 replicates drawn the
recorded way, and reports line-level residuals.  It reads the frozen v4.1.0 and
v4.2.3 products and writes only under its own output root.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2, spearmanr
import yaml

from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


SCRIPT = Path(__file__)
SHARED_PROVENANCE_KEYS = ("base_config_sha256", "likelihood_v405_sha256", "likelihood_v406_sha256")


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


class Context:
    def __init__(self, settings_path: Path, load_model: bool = True):
        from run_reference_stage1000_v410 import case_path, load_context

        self.settings_path = settings_path
        self.settings = load_yaml(settings_path)
        (
            self.reference,
            base_path,
            base,
            self.config,
            self.amendment406,
            self.sigma,
            _scope,
            rows,
            _checks,
            _provenance,
        ) = load_context(Path(self.settings["reference_settings"]))
        reference_root = Path(self.reference["output_root"])
        auroral = load_yaml(self.settings["auroral_settings"])
        auroral_root = Path(auroral["output_root"])
        if auroral.get("candidate") != self.reference.get("candidate"):
            raise RuntimeError("Auroral and reference candidates differ.")
        probability = rows[rows.panel == "probability_sample"].sort_values("analysis_order")
        design = pd.read_csv(self.settings["auroral_design_rows"]).sort_values("analysis_order")
        self.cases = [
            ("probability", int(r.analysis_order), int(r.row_index), int(r.source_row), case_path(reference_root, int(r.analysis_order), int(r.row_index)), None, None)
            for r in probability.itertuples(index=False)
        ] + [
            ("auroral", int(r.analysis_order), int(r.row_index), int(r.source_row), case_path(auroral_root, int(r.analysis_order), int(r.row_index)), str(r.selection_cell), float(r.scaled_SN_OIII4363))
            for r in design.itertuples(index=False)
        ]
        self.output_root = Path(self.settings["output_root"])
        self.provenance = {
            "settings_sha256": file_sha256(settings_path),
            "script_sha256": file_sha256(SCRIPT),
        }
        if load_model:
            from inference_v3 import load_artifacts
            from screen_observation_model_v40 import required_columns

            self.artifacts = load_artifacts(self.config, base_path)
            self.observations = pd.read_csv(
                Path(self.amendment406["observation_table"]["output"]),
                usecols=required_columns(list(base["emulator"]["targets"])),
            )

    def build(self, row_index: int, source_row: int):
        from inference_sampler_v406 import VectorizedFluxPosteriorV406
        from inference_v40 import build_flux_observation_v40

        observed = self.observations.iloc[row_index]
        if int(observed.source_row) != source_row:
            raise RuntimeError("Observation/source-row identity mismatch.")
        observation = build_flux_observation_v40(
            observed, self.artifacts, int(self.config["inference"]["minimum_usable_lines"]), self.config
        )
        return VectorizedFluxPosteriorV406(
            observation, self.artifacts, self.config, self.amendment406["sii_amplitude_nuisance"], self.sigma
        )


def case_output(root: Path, panel: str, order: int) -> Path:
    return root / "cases" / f"{panel}_{order:04d}.json"


def rescore(context: Context, case: tuple) -> dict:
    panel, order, row_index, source_row, path, cell, snr4363 = case
    method = context.settings["method"]
    started = time.perf_counter()
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in SHARED_PROVENANCE_KEYS:
        if panel == "auroral" and record["provenance"].get(key) != context.reference_case_provenance.get(key):
            raise RuntimeError(f"Auroral case {order} differs from the reference in {key}.")
    sample_file = Path(str(record["sample_file"]).replace("\\", "/"))
    if file_sha256(sample_file) != record["sample_file_sha256"]:
        raise RuntimeError(f"Sample hash mismatch for {panel} {order}.")
    samples = np.load(sample_file)["samples"].astype(float)
    posterior = context.build(row_index, source_row)
    observed = posterior.observation.fluxes
    n = len(observed)
    names = ["Hb", *posterior.observation.targets]
    offset = 0 if panel == "probability" else 500_000
    rng = np.random.default_rng(int(method["seed"]) + offset + order)
    chosen = rng.choice(len(samples), size=int(method["posterior_draws_per_case"]), replace=False)
    quadratics, models, covariances = [], [], []
    marginal, conditional, diagnostic = [], [], []
    diagnostic_names = None
    for theta in samples[chosen]:
        model = posterior.model_fluxes(theta)
        covariance = posterior._nominal_covariance(theta, model)
        residual = observed - model
        factor = cho_factor(covariance, lower=True, check_finite=False)
        weighted = cho_solve(factor, residual, check_finite=False)
        precision_diagonal = np.diag(cho_solve(factor, np.eye(n), check_finite=False))
        quadratics.append(float(residual @ weighted))
        models.append(model)
        covariances.append(covariance)
        marginal.append(residual / np.sqrt(np.diag(covariance)))
        conditional.append(weighted / np.sqrt(precision_diagonal))
        all_names, standardized = posterior.posterior_predictive_residuals(theta)
        diagnostic_names = [name for name in all_names if name not in names]
        diagnostic.append([value for name, value in zip(all_names, standardized) if name not in names])
    quadratics = np.asarray(quadratics)
    survival = chi2.sf(quadratics, n)
    p_analytic = float(np.mean(survival))

    # Replicates drawn the recorded way, with adequate resolution
    replicates = int(method["monte_carlo_replicates"])
    which = rng.integers(0, len(quadratics), replicates)
    exceed = 0
    for index in which:
        replicate = rng.multivariate_normal(models[index], covariances[index])
        delta = replicate - models[index]
        q_rep = float(delta @ np.linalg.solve(covariances[index], delta))
        exceed += q_rep >= quadratics[index]
    p_monte_carlo = (1 + exceed) / (replicates + 1)
    # The recorded 64-replicate estimator, re-run on the same draws, to show the floor effect
    which = rng.integers(0, len(quadratics), 64)
    exceed64 = 0
    for index in which:
        replicate = rng.multivariate_normal(models[index], covariances[index])
        delta = replicate - models[index]
        exceed64 += float(delta @ np.linalg.solve(covariances[index], delta)) >= quadratics[index]

    marginal = np.median(np.asarray(marginal), axis=0)
    conditional = np.median(np.asarray(conditional), axis=0)
    diagnostic = np.median(np.asarray(diagnostic, float), axis=0) if diagnostic_names else np.array([])
    recorded = record["posterior_predictive"]
    worst = int(np.argmax(np.abs(conditional)))
    hb_snr = float(observed[0] / np.sqrt(posterior.observation.covariance[0, 0]))
    return {
        "schema_version": 1,
        "panel": panel,
        "analysis_order": order,
        "row_index": row_index,
        "source_row": source_row,
        "selection_cell": cell,
        "scaled_SN_OIII4363_design": snr4363,
        "scaled_SN_Hb": hb_snr,
        "fitted_fluxes": n,
        "recorded_p_value_64": float(recorded["posterior_predictive_p_value"]),
        "recorded_median_reduced_quadratic": float(recorded["median_reduced_observed_quadratic"]),
        "recorded_median_standardized_residual_by_line": recorded["median_standardized_residual_by_line"],
        "p_value_analytic": p_analytic,
        "p_value_analytic_draw_sd": float(np.std(survival)),
        "p_value_monte_carlo": p_monte_carlo,
        "p_value_64_rerun": (1 + exceed64) / 65,
        "median_quadratic": float(np.median(quadratics)),
        "median_reduced_quadratic": float(np.median(quadratics) / n),
        "chi2_n_0p99_quantile": float(chi2.ppf(0.99, n)),
        "median_marginal_z": dict(zip(names, map(float, marginal))),
        "median_conditional_z": dict(zip(names, map(float, conditional))),
        "median_diagnostic_only_z": dict(zip(diagnostic_names or [], map(float, diagnostic))),
        "worst_conditional_line": names[worst],
        "worst_conditional_z": float(conditional[worst]),
        "seconds": time.perf_counter() - started,
        "provenance": context.provenance,
    }


def run_shard(settings_path: str, shard: int, shards: int) -> dict:
    context = Context(Path(settings_path))
    reference_case = json.loads(Path(context.cases[0][4]).read_text(encoding="utf-8"))
    context.reference_case_provenance = reference_case["provenance"]
    done = failed = 0
    started = time.perf_counter()
    for case in context.cases[shard::shards]:
        target = case_output(context.output_root, case[0], case[1])
        if target.is_file():
            try:
                if json.loads(target.read_text(encoding="utf-8")).get("provenance") == context.provenance:
                    continue
            except (OSError, json.JSONDecodeError):
                pass
        try:
            result = rescore(context, case)
        except Exception as error:
            result = {"panel": case[0], "analysis_order": case[1], "status": "failed", "failure_reason": f"{type(error).__name__}: {error}", "provenance": context.provenance}
            failed += 1
        atomic_json(result, target)
        done += 1
        atomic_json({"shard": shard, "completed": done, "failed": failed, "elapsed_seconds": time.perf_counter() - started}, context.output_root / f"heartbeat_{shard:02d}.json")
    return {"shard": shard, "completed": done, "failed": failed, "elapsed_seconds": time.perf_counter() - started}


def run(settings_path: Path, workers: int | None) -> None:
    settings = load_yaml(settings_path)
    count = int(workers or settings["execution"]["workers"])
    Path(settings["output_root"]).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=count, max_tasks_per_child=1) as executor:
        futures = [executor.submit(run_shard, str(settings_path), shard, count) for shard in range(count)]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)


def summarize(settings_path: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    context = Context(settings_path, load_model=False)
    settings = context.settings
    root = context.output_root
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "cases").glob("*.json"))]
    failed = [r for r in records if r.get("status") == "failed"]
    records = [r for r in records if r.get("status") != "failed"]
    rows = []
    for r in records:
        row = {key: r[key] for key in (
            "panel", "analysis_order", "row_index", "source_row", "selection_cell", "scaled_SN_OIII4363_design",
            "scaled_SN_Hb", "fitted_fluxes", "recorded_p_value_64", "p_value_analytic", "p_value_analytic_draw_sd",
            "p_value_monte_carlo", "p_value_64_rerun", "recorded_median_reduced_quadratic", "median_reduced_quadratic",
            "worst_conditional_line", "worst_conditional_z",
        )}
        row.update({f"cond_z_{k}": v for k, v in r["median_conditional_z"].items()})
        row.update({f"marg_z_{k}": v for k, v in r["median_marginal_z"].items()})
        row.update({f"diag_z_{k}": v for k, v in r["median_diagnostic_only_z"].items()})
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values(["panel", "analysis_order"]).reset_index(drop=True)
    floor = 1.0 / 65.0 + float(settings["method"]["floor_tolerance"])
    frame["recorded_at_floor"] = frame.recorded_p_value_64 <= floor
    frame.to_csv(root / "ppc_rescore_rows_v424.csv", index=False)
    low, high = map(float, settings["frozen_criterion"]["posterior_predictive_reference_interval"])
    minimum = float(settings["frozen_criterion"]["minimum_probability_fraction_inside_PPC_interval"])

    def panel_block(group: pd.DataFrame) -> dict:
        inside_recorded = group.recorded_p_value_64.between(low, high)
        inside_analytic = group.p_value_analytic.between(low, high)
        return {
            "cases": int(len(group)),
            "recorded_at_floor": int(group.recorded_at_floor.sum()),
            "recorded_below_0p01": int((group.recorded_p_value_64 < low).sum()),
            "recorded_above_0p99": int((group.recorded_p_value_64 > high).sum()),
            "analytic_below_0p01": int((group.p_value_analytic < low).sum()),
            "analytic_below_0p001": int((group.p_value_analytic < 1e-3).sum()),
            "analytic_above_0p99": int((group.p_value_analytic > high).sum()),
            "fraction_inside_recorded": float(inside_recorded.mean()),
            "fraction_inside_analytic": float(inside_analytic.mean()),
            "fraction_inside_monte_carlo": float(group.p_value_monte_carlo.between(low, high).mean()),
            "analytic_vs_monte_carlo_max_abs_difference": float((group.p_value_analytic - group.p_value_monte_carlo).abs().max()),
            "analytic_vs_recorded_spearman": float(spearmanr(group.p_value_analytic, group.recorded_p_value_64).statistic),
            "rebuild_check_median_reduced_quadratic_ratio": float((group.median_reduced_quadratic / group.recorded_median_reduced_quadratic).median()),
        }

    panels = {panel: panel_block(group) for panel, group in frame.groupby("panel")}
    probability = panels.get("probability", {})
    criterion = {
        "recorded_64_replicates": {
            "fraction_inside": probability.get("fraction_inside_recorded"),
            "passes": bool(probability.get("fraction_inside_recorded", 0) >= minimum),
        },
        "analytic_rescored": {
            "fraction_inside": probability.get("fraction_inside_analytic"),
            "passes": bool(probability.get("fraction_inside_analytic", 0) >= minimum),
        },
        "minimum": minimum,
        "interval": [low, high],
    }

    floor_cases = frame[frame.recorded_at_floor]
    controls = []
    for _, case in floor_cases.iterrows():
        pool = frame[(frame.panel == case.panel) & ~frame.recorded_at_floor]
        if case.panel == "auroral":
            pool = pool[pool.selection_cell == case.selection_cell]
            distance = (np.log10(pool.scaled_SN_OIII4363_design) - np.log10(case.scaled_SN_OIII4363_design)).abs()
        else:
            distance = (np.log10(pool.scaled_SN_Hb) - np.log10(case.scaled_SN_Hb)).abs()
        for _, control in pool.loc[distance.nsmallest(int(settings["matched_controls"]["per_floor_case"])).index].iterrows():
            controls.append({"floor_case": int(case.analysis_order), "panel": case.panel, "control": int(control.analysis_order),
                             "control_recorded_p": float(control.recorded_p_value_64), "control_p_analytic": float(control.p_value_analytic),
                             "control_worst_line": control.worst_conditional_line, "control_worst_z": float(control.worst_conditional_z)})
    floor_table = floor_cases[[
        "panel", "analysis_order", "selection_cell", "scaled_SN_OIII4363_design", "scaled_SN_Hb", "fitted_fluxes",
        "recorded_p_value_64", "p_value_analytic", "p_value_monte_carlo", "p_value_64_rerun",
        "median_reduced_quadratic", "worst_conditional_line", "worst_conditional_z",
    ]]

    lines = sorted({c[len("cond_z_"):] for c in frame.columns if c.startswith("cond_z_")})
    diagnostics = sorted({c[len("diag_z_"):] for c in frame.columns if c.startswith("diag_z_")})
    line_table = {}
    for panel, group in frame.groupby("panel"):
        block = {}
        for line in lines:
            values = group[f"cond_z_{line}"].dropna()
            marg = group[f"marg_z_{line}"].dropna()
            block[line] = {
                "cases_fitted": int(len(values)),
                "median_conditional_z": float(values.median()),
                "fraction_abs_conditional_z_gt_2": float((values.abs() > 2).mean()),
                "fraction_abs_conditional_z_gt_3": float((values.abs() > 3).mean()),
                "median_marginal_z": float(marg.median()),
                "worst_line_count": int((group.worst_conditional_line == line).sum()),
                "worst_line_count_among_analytic_p_below_0p01": int(((group.worst_conditional_line == line) & (group.p_value_analytic < low)).sum()),
            }
        for line in diagnostics:
            values = group[f"diag_z_{line}"].dropna()
            block[f"{line} (diagnostic only)"] = {
                "cases": int(len(values)),
                "median_marginal_z": float(values.median()),
                "fraction_abs_marginal_z_gt_3": float((values.abs() > 3).mean()),
            }
        line_table[panel] = block

    summary = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "cases_rescored": int(len(frame)),
        "cases_failed": failed,
        "panels": panels,
        "frozen_criterion_both_outcomes": criterion,
        "floor_cases": floor_table.to_dict(orient="records"),
        "matched_controls": controls,
        "line_residuals": line_table,
        "interpretation_constraints": settings["interpretation_constraints"],
        "provenance": context.provenance,
    }
    summary["rows_sha256"] = file_sha256(root / "ppc_rescore_rows_v424.csv")

    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    colors = {"probability": "#3b6fb2", "auroral": "#b2443b"}
    ax = axes[0]
    for panel, group in frame.groupby("panel"):
        ax.scatter(group.recorded_p_value_64, group.p_value_analytic.clip(lower=1e-12), s=8, alpha=0.6, color=colors[panel], label=f"{panel} ({len(group)})")
    ax.set_yscale("log")
    ax.axhline(0.01, color="black", lw=0.8, ls="--")
    ax.axvline(1 / 65, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("recorded p (64 replicates); floor 1/65 dotted")
    ax.set_ylabel("analytic p = mean chi2.sf(Q_obs, n)")
    ax.legend(fontsize=8)
    ax.set_title("PPC re-scored")
    ax = axes[1]
    for panel, group in frame.groupby("panel"):
        ax.scatter(group.p_value_analytic.clip(lower=1e-12), group.p_value_monte_carlo, s=8, alpha=0.6, color=colors[panel])
    ax.plot([1e-4, 1], [1e-4, 1], color="black", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("analytic p")
    ax.set_ylabel("Monte Carlo p, 4000 replicates")
    ax.set_title("Cross-check")
    ax = axes[2]
    width = 0.38
    x = np.arange(len(lines))
    for shift, (panel, group) in zip((-width / 2, width / 2), frame.groupby("panel")):
        values = [float((group[f"cond_z_{line}"].dropna().abs() > 2).mean()) for line in lines]
        ax.bar(x + shift, values, width, color=colors[panel], label=panel)
    ax.set_xticks(x)
    ax.set_xticklabels([line.replace("_Hb", "") for line in lines], rotation=60, fontsize=8)
    ax.set_ylabel("fraction of cases with |median conditional z| > 2")
    ax.set_title("Line-level residuals")
    ax.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(root / "ppc_rescore_v424.png", dpi=150)
    plt.close(figure)
    atomic_json(json.loads(json.dumps(summary, default=float)), root / "ppc_rescore_summary_v424.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "summarize", "pilot"))
    parser.add_argument("--config", default="config/ppc_rescore_v424.yaml")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    path = Path(args.config)
    if args.action == "run":
        run(path, args.workers)
    elif args.action == "pilot":
        context = Context(path)
        context.reference_case_provenance = json.loads(Path(context.cases[0][4]).read_text(encoding="utf-8"))["provenance"]
        for case in [c for c in context.cases if (c[0], c[1]) in {("auroral", 18), ("auroral", 0)}]:
            result = rescore(context, case)
            print(json.dumps({k: result[k] for k in ("panel", "analysis_order", "fitted_fluxes", "recorded_p_value_64", "p_value_analytic", "p_value_monte_carlo", "p_value_64_rerun", "recorded_median_reduced_quadratic", "median_reduced_quadratic", "worst_conditional_line", "worst_conditional_z", "seconds")}))
    else:
        summary = summarize(path)
        print(json.dumps({k: summary[k] for k in ("cases_rescored", "panels", "frozen_criterion_both_outcomes", "floor_cases")}, indent=1, default=str))


if __name__ == "__main__":
    main()
