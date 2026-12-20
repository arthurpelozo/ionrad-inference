"""Exploratory N/O-O/H prior reweighting of saved exact posterior samples (v4.2.4).

The reference posteriors use a flat prior in logNO that does not depend on O/H.
Each saved equal-weight sample theta_i of a case is given the weight

    w_i = p_new(logNO_i | oh12_i) / p_flat(logNO_i),

where p_new is a normal distribution around a published N/O-O/H relation,
truncated to the sampled logNO range and normalized at each O/H.  The marginal
prior on O/H therefore stays flat, and any change in O/H comes from the N/O
information alone.  No likelihood is evaluated and no sampler runs.

Usage (from the project root):
    .venv/Scripts/python.exe src/nitrogen_prior_reweighting_v424.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm, spearmanr
import yaml

from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


SCRIPT = Path(__file__)
OH12, LOGNO = 0, 2  # columns of the saved samples, checked against every case record in load_samples
QUANTILES = (0.16, 0.50, 0.84)
COMPARATORS = {"t04": "mpa_cl01_oh12_median", "pp04_n2": "pp04_n2_oh12", "pp04_o3n2": "pp04_o3n2_oh12"}


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# Prior and weights
# ----------------------------------------------------------------------------


def dust_offsets(base: dict, convention: str) -> tuple[float, float]:
    """Offsets (dex) that turn gas-phase O/H and N/O into the scale of the relation.

    Grid input: total metals = gas-phase scale + metal_scale_compensation, and
    nitrogen carries a further nitrogen_compensation, so total N/O = gas N/O +
    nitrogen_compensation (src/production_grid_v3.py, model_input).
    """
    if convention == "grid_total":
        dust = base["grid"]["dust"]
        return float(dust["metal_scale_compensation_dex"]), float(dust["nitrogen_compensation_dex"])
    if convention == "as_published":
        return 0.0, 0.0
    raise ValueError(f"Unknown abundance convention {convention!r}.")


def nitrogen_relation(oh12: np.ndarray, relation: dict, oh_offset: float, no_offset: float) -> np.ndarray:
    """Gas-phase log(N/O) expected at gas-phase 12 + log(O/H)."""
    log_oh_total = np.asarray(oh12, float) - 12.0 + oh_offset
    log_no_total = np.logaddexp(
        relation["log_primary"] * np.log(10.0), (log_oh_total + relation["log_secondary_offset"]) * np.log(10.0)
    ) / np.log(10.0)
    return log_no_total - no_offset


def log_weights(
    oh12: np.ndarray, logno: np.ndarray, centre: np.ndarray, scatter_dex: float, logno_range: tuple[float, float]
) -> np.ndarray:
    """log of p_new / p_flat; p_new is normalized over the sampled logNO range at each O/H."""
    low, high = logno_range
    if np.any((logno < low) | (logno > high)):
        raise ValueError("A saved sample lies outside the configured logNO range.")
    log_mass = np.log(norm.cdf((high - centre) / scatter_dex) - norm.cdf((low - centre) / scatter_dex))
    return norm.logpdf(logno, loc=centre, scale=scatter_dex) - log_mass + np.log(high - low)


def normalize(log_weight: np.ndarray) -> np.ndarray:
    return np.exp(log_weight - logsumexp(log_weight))


def describe(samples: np.ndarray, weights: np.ndarray, high_branch_oh12: float) -> dict:
    """Weighted quantiles, high-branch fraction with its Monte Carlo error, and importance ESS."""
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Weights must be normalized.")
    inside = samples[:, OH12] >= high_branch_oh12
    fraction = float(weights[inside].sum())
    row = {
        "ess": float(1.0 / np.sum(weights**2)),
        "fraction_high": fraction,
        "fraction_high_mc_error": float(np.sqrt(np.sum(weights**2 * (inside - fraction) ** 2))),
    }
    for name, column in (("oh12", OH12), ("logNO", LOGNO)):
        values = np.quantile(samples[:, column], QUANTILES, weights=weights, method="inverted_cdf")
        row.update({f"{name}_q{int(round(100 * q))}": float(v) for q, v in zip(QUANTILES, values)})
    return row


# ----------------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------------


def load_panels(settings: dict) -> tuple[pd.DataFrame, dict]:
    """Case list for both panels, after checking that the recorded logNO prior is flat."""
    from run_reference_stage1000_v410 import case_path, load_context, sample_path

    reference, _base_path, base, config, _amendment, _sigma, _scope, rows, _checks, _provenance = load_context(
        Path(settings["reference_settings"])
    )
    if config["inference"].get("prior_sensitivity_normal"):
        raise RuntimeError("The reference prior is not flat in logNO; the weights below would be wrong.")
    auroral = load_yaml(settings["auroral_settings"])
    if auroral["candidate"] != reference["candidate"]:
        raise RuntimeError("Auroral and reference candidates differ.")
    probability = rows[rows.panel == "probability_sample"]
    design = pd.read_csv(settings["auroral_design_rows"])
    cases = []
    for panel, frame, root in (
        ("probability", probability, Path(reference["output_root"])),
        ("auroral", design, Path(auroral["output_root"])),
    ):
        for row in frame.sort_values("analysis_order").itertuples(index=False):
            order, index = int(row.analysis_order), int(row.row_index)
            cases.append(
                {
                    "panel": panel,
                    "analysis_order": order,
                    "row_index": index,
                    "source_row": int(row.source_row),
                    "case": str(case_path(root, order, index)),
                    "samples": str(sample_path(root, order, index)),
                }
            )
    return pd.DataFrame(cases), base


def load_samples(case) -> np.ndarray:
    """Saved equal-weight samples, checked against the hash and parameter order in the case record."""
    record = json.loads(Path(case.case).read_text(encoding="utf-8"))
    if record["sample_file_sha256"].upper() != file_sha256(Path(case.samples)):
        raise RuntimeError(f"{case.samples} differs from the hash in its case record.")
    names = record["posterior"]["parameter_names"]
    if names[OH12] != "oh12" or names[LOGNO] != "logNO":
        raise RuntimeError(f"Unexpected parameter order {names} in {case.case}.")
    samples = np.load(case.samples)["samples"].astype(float)
    if samples.shape != (len(samples), len(names)) or not np.isfinite(samples).all():
        raise RuntimeError(f"Unexpected sample array in {case.samples}.")
    return samples


def reweight_cases(cases: pd.DataFrame, base: dict, settings: dict) -> pd.DataFrame:
    logno_range = tuple(map(float, base["grid"]["axes"]["logNO"]))
    high = float(settings["reliability"]["high_branch_oh12"])
    output = []
    for case in cases.itertuples(index=False):
        samples = load_samples(case)
        identity = {"panel": case.panel, "analysis_order": case.analysis_order, "row_index": case.row_index, "source_row": case.source_row}
        flat = np.full(len(samples), 1.0 / len(samples))
        output.append({**identity, "convention": "flat_prior", "scatter_dex": np.nan, **describe(samples, flat, high)})
        for convention in settings["prior"]["conventions"]:
            offsets = dust_offsets(base, convention)
            centre = nitrogen_relation(samples[:, OH12], settings["relation"], *offsets)
            for scatter in settings["prior"]["scatter_dex"]:
                weight = normalize(log_weights(samples[:, OH12], samples[:, LOGNO], centre, float(scatter), logno_range))
                output.append({**identity, "convention": convention, "scatter_dex": float(scatter), **describe(samples, weight, high)})
    return pd.DataFrame(output)


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------


def mass_summary(frame: pd.DataFrame, settings: dict, branch: dict) -> dict:
    """O/H against stellar mass and against the strong-line comparators for one prior."""
    from diagnose_branch_v424 import te_references

    limit = float(settings["reliability"]["minimum_importance_ess"])
    use = frame[frame.total_logMstar > 6.0].copy()
    use["am13"] = te_references(use.total_logMstar.to_numpy(), branch)["andrews_martini_2013"]
    use["bin"] = pd.cut(use.total_logMstar, branch["reporting"]["mass_bins"])
    reliable = use[use.ess >= limit]
    comparators = {}
    for name, column in COMPARATORS.items():
        valid = frame[frame[column] > 0.0]
        comparators[name] = {
            "n": int(len(valid)),
            "median_comparator_minus_ionrad": float((valid[column] - valid.oh12_q50).median()),
            "spearman": float(spearmanr(valid[column], valid.oh12_q50).statistic),
        }
    return {
        "n_with_mass": int(len(use)),
        "median_ess": float(use.ess.median()),
        "fraction_ess_at_least_minimum": float(np.mean(use.ess >= limit)),
        "spearman_mass_oh12": float(spearmanr(use.total_logMstar, use.oh12_q50).statistic),
        "spearman_mass_oh12_reliable_ess_only": float(spearmanr(reliable.total_logMstar, reliable.oh12_q50).statistic),
        "n_reliable_ess": int(len(reliable)),
        "comparators": comparators,
        "by_mass_bin": [
            {
                "mass_bin": str(interval),
                "n": int(len(group)),
                "median_oh12_q50": float(group.oh12_q50.median()),
                "median_logNO_q50": float(group.logNO_q50.median()),
                "median_fraction_high": float(group.fraction_high.median()),
                "fraction_of_cases_with_fraction_high_above_half": float(np.mean(group.fraction_high > 0.5)),
                "median_am13": float(group.am13.median()),
                "median_t04": float(group.loc[group.mpa_cl01_oh12_median > 0, "mpa_cl01_oh12_median"].median()),
                "median_ess": float(group.ess.median()),
                "fraction_ess_at_least_minimum": float(np.mean(group.ess >= limit)),
            }
            for interval, group in use.groupby("bin", observed=True)
        ],
    }


def peak_check(rows: pd.DataFrame, base: dict, settings: dict) -> list[dict]:
    """Effect of each prior on log p(high optimum) - log p(low optimum) from the branch diagnosis.

    Independent of how many saved samples reach the high branch.  The optima were found under the
    flat prior and are not re-optimized, so the loss computed for each branch is an upper limit.
    """
    logno_range = tuple(map(float, base["grid"]["axes"]["logNO"]))
    massive = rows[rows.total_logMstar > float(settings["reliability"]["massive_log_mstar"])]
    output = []
    for convention in settings["prior"]["conventions"]:
        offsets = dust_offsets(base, convention)
        centre = {b: nitrogen_relation(massive[f"{b}_map_oh12"], settings["relation"], *offsets) for b in ("low", "high")}
        for scatter in map(float, settings["prior"]["scatter_dex"]):
            change = {
                b: log_weights(massive[f"{b}_map_oh12"].to_numpy(), massive[f"{b}_map_logNO"].to_numpy(), centre[b], scatter, logno_range)
                for b in ("low", "high")
            }
            total = massive.delta_log_posterior_map_high_minus_low.to_numpy() + change["high"] - change["low"]
            output.append(
                {
                    "convention": convention,
                    "scatter_dex": scatter,
                    "n": int(len(massive)),
                    "median_low_logNO_minus_relation": float(np.median(massive.low_map_logNO - centre["low"])),
                    "median_high_logNO_minus_relation": float(np.median(massive.high_map_logNO - centre["high"])),
                    "median_delta_log_posterior_flat_prior": float(massive.delta_log_posterior_map_high_minus_low.median()),
                    "median_delta_log_posterior_new_prior": float(np.median(total)),
                    "fraction_high_optimum_better_new_prior": float(np.mean(total > 0)),
                }
            )
    return output


def direct_summary(frame: pd.DataFrame, direct: pd.DataFrame, settings: dict, direct_settings: dict) -> dict:
    """The v4.2.3 comparison with direct-Te abundances, recomputed for one prior."""
    from direct_te_validation_v423 import comparison_summary

    kept = [c for c in direct.columns if not c.startswith(("ionrad_oh12", "ionrad_logNO"))]
    renamed = frame.rename(columns={f"{p}_q{q}": f"ionrad_{p}_q{q}" for p in ("oh12", "logNO") for q in (16, 50, 84)})
    merged = direct[kept].merge(
        renamed[["analysis_order", "row_index", "ess", *[c for c in renamed if c.startswith("ionrad_")]]],
        on=["analysis_order", "row_index"],
        validate="one_to_one",
    )
    if len(merged) != len(direct):
        raise RuntimeError("Auroral cases and the direct-Te table do not match.")
    seed = int(settings["bootstrap_seed"])
    valid = merged[merged.direct_valid]
    return {
        "median_ess": float(valid.ess.median()),
        "fraction_ess_at_least_minimum": float(np.mean(valid.ess >= float(settings["reliability"]["minimum_importance_ess"]))),
        "oh12": comparison_summary(merged, "oh12", direct_settings, seed),
        "logNO": comparison_summary(merged, "logNO", direct_settings, seed),
    }


def make_figure(
    flat: pd.DataFrame, new: pd.DataFrame, auroral: pd.DataFrame, settings: dict, branch: dict, upper: float, path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from diagnose_branch_v424 import te_references

    blue, orange, ink, muted, line = "#257de0", "#f47230", "#191919", "#666666", "#d9d9d9"
    limit = float(settings["reliability"]["minimum_importance_ess"])
    scatter = float(settings["prior"]["primary_scatter_dex"])
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1, 1, 0.92]})
    grid = np.linspace(8.2, 11.6, 200)
    curve = te_references(grid, branch)["andrews_martini_2013"]
    for ax, frame, colour, title in (
        (axes[0], flat, blue, "Flat prior on N/O (recorded v4.1.0)"),
        (axes[1], new, orange, f"N/O tied to O/H within {scatter:g} dex"),
    ):
        use = frame[frame.total_logMstar > 6.0]
        good, poor = use[use.ess >= limit], use[use.ess < limit]
        ax.scatter(good.total_logMstar, good.oh12_q50, s=13, color=colour, alpha=0.55, linewidths=0)
        if len(poor):
            ax.scatter(
                poor.total_logMstar, poor.oh12_q50, s=13, facecolors="none", edgecolors=muted, linewidths=0.6,
                label=f"fewer than {limit:g} effective samples (n = {len(poor)})",
            )
            ax.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=ink, borderaxespad=0.2, handletextpad=0.2)
        ax.plot(grid, curve, color=ink, lw=2)
        ax.axhline(upper, color=muted, lw=1, ls=":")
        rho = f"{spearmanr(use.total_logMstar, use.oh12_q50).statistic:+.2f}".replace("-", "\N{MINUS SIGN}")
        ax.set(xlim=(8.1, 11.7), ylim=(7.25, 9.12), xlabel=r"log M$_\bigstar$ (MPA/JHU)", title=f"{title}\nSpearman {rho}, n = {len(use)}")
    axes[0].annotate("direct method,\nAndrews & Martini 2013", (11.62, 8.73), ha="right", va="top", fontsize=8, color=ink)
    axes[0].annotate(f"grid limit ({upper:.1f})", (11.62, upper + 0.015), ha="right", va="bottom", fontsize=8, color=muted)
    axes[0].set_ylabel("12 + log(O/H), posterior median")
    ax = axes[2]
    for prior, colour, marker, label in (("flat", blue, "o", "flat N/O prior"), ("new", orange, "s", f"N/O tied, {scatter:g} dex")):
        ax.scatter(auroral.direct_oh12_q50, auroral[f"{prior}_oh12_q50"], s=20, color=colour, marker=marker, alpha=0.7, linewidths=0, label=label)
    ax.plot([7.2, 9.0], [7.2, 9.0], color=ink, lw=1.2)
    ax.set(xlim=(7.25, 8.6), ylim=(7.25, 9.12), xlabel="12 + log(O/H), direct T$_e$", title=f"Galaxies with [O III] 4363\nn = {len(auroral)}, line = equality")
    ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=ink)
    for ax in axes:
        ax.grid(color=line, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_fontsize(10.5)
        ax.tick_params(colors=muted, labelsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def run(settings_path: Path) -> dict:
    settings = load_yaml(settings_path)
    root = Path(settings["output_root"])
    if (root / "nitrogen_prior_summary_v424.json").exists():
        raise RuntimeError(f"{root} already holds a finished run; use a fresh output root.")
    cases, base = load_panels(settings)
    table = reweight_cases(cases, base, settings)

    benchmark = pd.read_csv(settings["benchmark_table"])
    branch = load_yaml(settings["branch_settings"])
    direct = pd.read_csv(settings["direct_table"])
    direct_settings = load_yaml(settings["direct_settings"])
    probability = table[table.panel == "probability"].merge(
        benchmark[["analysis_order", "row_index", "source_row", "oh12_q50", "total_logMstar", *COMPARATORS.values()]].rename(
            columns={"oh12_q50": "recorded_oh12_q50"}
        ),
        on=["analysis_order", "row_index", "source_row"],
        how="left",
        validate="many_to_one",
    )
    if probability.recorded_oh12_q50.isna().any():
        raise RuntimeError("Probability cases missing from the benchmark table.")
    auroral = table[table.panel == "auroral"]

    variants = [("flat_prior", np.nan)] + [
        (convention, float(scatter)) for convention in settings["prior"]["conventions"] for scatter in settings["prior"]["scatter_dex"]
    ]

    def select(frame: pd.DataFrame, variant: tuple) -> pd.DataFrame:
        convention, scatter = variant
        same = frame.scatter_dex.isna() if np.isnan(scatter) else frame.scatter_dex == scatter
        return frame[(frame.convention == convention) & same]

    results = []
    for variant in variants:
        results.append(
            {
                "convention": variant[0],
                "scatter_dex": None if np.isnan(variant[1]) else variant[1],
                "probability_panel": mass_summary(select(probability, variant), settings, branch),
                "auroral_panel": direct_summary(select(auroral, variant), direct, settings, direct_settings),
            }
        )
    flat = select(probability, variants[0])
    primary = (settings["prior"]["primary_convention"], float(settings["prior"]["primary_scatter_dex"]))
    if primary not in variants:
        raise RuntimeError("The primary prior is not among the scanned variants.")

    root.mkdir(parents=True, exist_ok=True)
    rows_path = root / "nitrogen_prior_rows_v424.csv.gz"
    table.round(6).to_csv(rows_path, index=False, compression={"method": "gzip", "mtime": 0})
    pairs = direct[direct.direct_valid][["analysis_order", "direct_oh12_q50"]]
    for name, variant in (("flat", variants[0]), ("new", primary)):
        pairs = pairs.merge(select(auroral, variant)[["analysis_order", "oh12_q50"]].rename(columns={"oh12_q50": f"{name}_oh12_q50"}), on="analysis_order")
    figure_path = root / "nitrogen_prior_v424.png"
    make_figure(flat, select(probability, primary), pairs, settings, branch, float(base["grid"]["axes"]["oh12"][1]), figure_path)
    summary = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "cases": {"probability": int((cases.panel == "probability").sum()), "auroral": int((cases.panel == "auroral").sum())},
        "primary": {"convention": primary[0], "scatter_dex": primary[1]},
        "maximum_absolute_difference_from_recorded_oh12_q50": float((flat.oh12_q50 - flat.recorded_oh12_q50).abs().max()),
        "results": results,
        "peak_check_massive_galaxies": peak_check(pd.read_csv(settings["branch_rows"]), base, settings),
        "interpretation_constraints": settings["interpretation_constraints"],
        "artifacts": {"rows": rows_path.as_posix(), "figure": figure_path.as_posix()},
        "rows_sha256": file_sha256(rows_path),
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "script_sha256": file_sha256(SCRIPT),
            "inputs_sha256": {
                key: file_sha256(Path(settings[key]))
                for key in ("reference_settings", "auroral_settings", "auroral_design_rows", "benchmark_table", "branch_settings", "branch_rows", "direct_table", "direct_settings")
            },
        },
    }
    atomic_json(summary, root / "nitrogen_prior_summary_v424.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/nitrogen_prior_v424.yaml")
    summary = run(Path(parser.parse_args().config))
    print(json.dumps(summary["results"], indent=1))


if __name__ == "__main__":
    main()
