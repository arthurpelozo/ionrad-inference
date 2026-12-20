#!/usr/bin/env python
"""Prospective direct-Te validation on the v4.2.3 auroral coverage panel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyneb as pn
import yaml
from scipy import stats

from inference_v3 import extinction_k


WAVELENGTHS = {
    "OII3726": 3726.03,
    "OII3729": 3728.82,
    "OIII4363": 4363.21,
    "Hb": 4861.33,
    "OIII4959": 4958.91,
    "OIII5007": 5006.84,
    "NII6548": 6548.05,
    "Ha": 6562.80,
    "NII6584": 6583.45,
    "SII6717": 6716.44,
    "SII6731": 6730.82,
}

OBSERVED_LINES = [
    "OII3726",
    "OII3729",
    "OIII4363",
    "Hb",
    "OIII5007",
    "Ha",
    "NII6584",
    "SII6717",
    "SII6731",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def scaled_error(base: dict, line: str, formal_error: float) -> float:
    scale_key = "Hb" if line == "Hb" else f"{line}_Hb"
    scale = float(base["inference"]["formal_error_scale_by_line"][scale_key])
    return float(formal_error) * scale


def scaled_sn(frame: pd.DataFrame, base: dict, line: str) -> pd.Series:
    scale_key = "Hb" if line == "Hb" else f"{line}_Hb"
    scale = float(base["inference"]["formal_error_scale_by_line"][scale_key])
    return frame[f"{line}_flux"] / (scale * frame[f"{line}_err"])


def load_panel(settings: dict) -> tuple[pd.DataFrame, dict, dict]:
    exact_path = Path(settings["inputs"]["exact_summaries"])
    stage_path = Path(settings["inputs"]["stage_rows"])
    stage_metadata_path = Path(settings["inputs"]["stage_metadata"])
    exact_metadata_path = Path(settings["inputs"]["exact_summary_metadata"])
    exact = pd.read_csv(exact_path)
    stage = pd.read_csv(stage_path)
    stage_metadata = json.loads(stage_metadata_path.read_text(encoding="utf-8"))
    exact_metadata = json.loads(exact_metadata_path.read_text(encoding="utf-8"))

    checks = {
        "exact_72": len(exact) == 72,
        "stage_72": len(stage) == 72,
        "all_exact_valid": bool(exact["valid"].all()),
        "prospective_blind_selection": stage_metadata.get(
            "selection_blind_to_new_ionrad_outputs"
        )
        is True,
        "not_population_reporting": stage_metadata.get(
            "population_reporting_allowed"
        )
        is False,
        "exact_rows_hash": exact_metadata.get("rows_sha256") == sha256(exact_path),
        "stage_rows_hash": stage_metadata.get("provenance", {}).get(
            "selected_rows_sha256"
        )
        == sha256(stage_path),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"Direct-Te panel prerequisites failed: {failed}")

    identity = ["analysis_order", "row_index", "source_row", "plate", "mjd", "fiber"]
    frame = exact.merge(
        stage[identity + ["selection_cell", "scaled_SN_OIII4363"]],
        on=identity,
        how="left",
        validate="one_to_one",
        suffixes=("", "_design"),
    )
    usecols = ["source_row"]
    for line in OBSERVED_LINES:
        usecols.extend([f"{line}_flux", f"{line}_err"])
    obs = pd.read_csv(settings["inputs"]["observation_table"], usecols=usecols)
    frame = frame.merge(obs, on="source_row", how="left", validate="one_to_one")
    if len(frame) != 72 or frame["selection_cell"].isna().any():
        raise RuntimeError("Direct-Te identity join failed")
    base = yaml.safe_load(
        Path(settings["inputs"]["base_config"]).read_text(encoding="utf-8")
    )
    return frame, base, checks


def quantiles(values: list[float] | np.ndarray) -> tuple[float, float, float]:
    return tuple(float(x) for x in np.quantile(np.asarray(values, float), [0.16, 0.50, 0.84]))


def balmer_ebv(ha: float, hb: float, intrinsic: float, k_ha: float, k_hb: float) -> float:
    if not all(np.isfinite([ha, hb, intrinsic])) or min(ha, hb, intrinsic) <= 0:
        return np.nan
    value = 2.5 * np.log10((ha / hb) / intrinsic) / (k_hb - k_ha)
    return float(max(0.0, value))


def dereddened_ratio(
    flux: float, hb: float, ebv: float, k_line: float, k_hb: float
) -> float:
    return float((flux / hb) * 10.0 ** (0.4 * ebv * (k_line - k_hb)))


def solve_draw(
    flux: dict[str, float],
    intrinsic_balmer: float,
    base: dict,
    settings: dict,
    atoms: dict,
) -> dict | None:
    method = settings["method"]
    required = [flux[name] for name in OBSERVED_LINES]
    if not np.all(np.isfinite(required)) or np.any(np.asarray(required) <= 0):
        return None

    k = atoms["k"]
    ebv = balmer_ebv(flux["Ha"], flux["Hb"], intrinsic_balmer, k["Ha"], k["Hb"])
    if not np.isfinite(ebv):
        return None
    ratios = {
        line: dereddened_ratio(flux[line], flux["Hb"], ebv, k[line], k["Hb"])
        for line in OBSERVED_LINES
        if line != "Hb"
    }
    ratios["OIII4959"] = ratios["OIII5007"] / float(
        method["OIII5007_to_OIII4959_ratio"]
    )
    ratios["NII6548"] = ratios["NII6584"] / float(
        method["NII6584_to_NII6548_ratio"]
    )

    ne_low, ne_high = map(float, method["allowed_density_cm3"])
    te_low, te_high = map(float, method["allowed_temperature_K"])
    ne = float(method["default_electron_density_cm3"])
    sii_ratio = ratios["SII6717"] / ratios["SII6731"]
    candidate_ne = atoms["S2"].getTemDen(
        sii_ratio, tem=10000.0, to_eval="L(6716)/L(6731)"
    )
    if np.isfinite(candidate_ne) and ne_low <= candidate_ne <= ne_high:
        ne = float(candidate_ne)

    o3_ratio = (ratios["OIII4959"] + ratios["OIII5007"]) / ratios["OIII4363"]
    te_o3 = atoms["O3"].getTemDen(
        o3_ratio, den=ne, to_eval="(L(4959)+L(5007))/L(4363)"
    )
    if not np.isfinite(te_o3) or not te_low <= te_o3 <= te_high:
        return None
    candidate_ne = atoms["S2"].getTemDen(
        sii_ratio, tem=float(te_o3), to_eval="L(6716)/L(6731)"
    )
    if np.isfinite(candidate_ne) and ne_low <= candidate_ne <= ne_high:
        ne = float(candidate_ne)

    te_o2 = 0.7 * float(te_o3) + 3000.0
    low_te_low, low_te_high = map(float, method["allowed_low_zone_temperature_K"])
    if not low_te_low <= te_o2 <= low_te_high:
        return None

    o3_int = 100.0 * (ratios["OIII4959"] + ratios["OIII5007"])
    o2_int = 100.0 * (ratios["OII3726"] + ratios["OII3729"])
    n2_int = 100.0 * (ratios["NII6548"] + ratios["NII6584"])
    opp = atoms["O3"].getIonAbundance(
        o3_int,
        tem=float(te_o3),
        den=ne,
        to_eval="L(4959)+L(5007)",
        Hbeta=100.0,
    )
    op = atoms["O2"].getIonAbundance(
        o2_int,
        tem=te_o2,
        den=ne,
        to_eval="L(3726)+L(3729)",
        Hbeta=100.0,
    )
    np_ = atoms["N2"].getIonAbundance(
        n2_int,
        tem=te_o2,
        den=ne,
        to_eval="L(6548)+L(6584)",
        Hbeta=100.0,
    )
    if not np.all(np.isfinite([opp, op, np_])) or min(opp, op, np_) <= 0:
        return None
    total = float(opp + op)

    sensitivity = {}
    for offset in map(float, method["low_zone_sensitivity_offsets_K"]):
        alternate_te = te_o2 + offset
        if not low_te_low <= alternate_te <= low_te_high:
            sensitivity[offset] = np.nan
            continue
        alternate_op = atoms["O2"].getIonAbundance(
            o2_int,
            tem=alternate_te,
            den=ne,
            to_eval="L(3726)+L(3729)",
            Hbeta=100.0,
        )
        sensitivity[offset] = (
            float(12.0 + np.log10(float(opp + alternate_op)))
            if np.isfinite(alternate_op) and alternate_op > 0
            else np.nan
        )
    return {
        "ebv": ebv,
        "te_o3": float(te_o3),
        "te_o2": float(te_o2),
        "ne": ne,
        "oh12": float(12.0 + np.log10(total)),
        "logNO": float(np.log10(float(np_ / op))),
        "low_zone_sensitivity": sensitivity,
    }


def analyze_object(
    row: pd.Series, base: dict, settings: dict, seed: int, atoms: dict
) -> dict:
    rng = np.random.default_rng(seed)
    draws = int(settings["method"]["monte_carlo_draws"])
    flux_draws = {}
    for line in OBSERVED_LINES:
        center = float(row[f"{line}_flux"])
        sigma = scaled_error(base, line, float(row[f"{line}_err"]))
        flux_draws[line] = rng.normal(center, sigma, draws)

    outputs = {name: [] for name in ("oh12", "logNO", "ebv", "te_o3", "te_o2", "ne")}
    offsets = [float(value) for value in settings["method"]["low_zone_sensitivity_offsets_K"]]
    sensitivity = {offset: [] for offset in offsets}
    intrinsic_values = []
    initial_intrinsic = float(settings["method"]["initial_case_b_Ha_to_Hb"])
    for draw in range(draws):
        flux = {line: float(flux_draws[line][draw]) for line in OBSERVED_LINES}
        solved = solve_draw(flux, initial_intrinsic, base, settings, atoms)
        if solved is None:
            continue
        intrinsic = initial_intrinsic
        if bool(settings["method"]["iterate_case_b_ratio_from_pyneb"]):
            ha_emissivity = atoms["H1"].getEmissivity(
                tem=solved["te_o3"], den=solved["ne"], label="3_2"
            )
            hb_emissivity = atoms["H1"].getEmissivity(
                tem=solved["te_o3"], den=solved["ne"], label="4_2"
            )
            candidate_intrinsic = float(ha_emissivity / hb_emissivity)
            if np.isfinite(candidate_intrinsic) and 2.6 <= candidate_intrinsic <= 3.2:
                intrinsic = candidate_intrinsic
                solved = solve_draw(flux, intrinsic, base, settings, atoms)
                if solved is None:
                    continue
        intrinsic_values.append(intrinsic)
        for name in outputs:
            outputs[name].append(solved[name])
        for offset in offsets:
            value = solved["low_zone_sensitivity"][offset]
            if np.isfinite(value):
                sensitivity[offset].append(value)

    valid_fraction = len(outputs["oh12"]) / draws
    result = {
        "analysis_order": int(row["analysis_order"]),
        "row_index": int(row["row_index"]),
        "source_row": int(row["source_row"]),
        "plate": int(row["plate"]),
        "mjd": int(row["mjd"]),
        "fiber": int(row["fiber"]),
        "selection_cell": str(row["selection_cell"]),
        "scaled_SN_OIII4363": float(scaled_sn(pd.DataFrame([row]), base, "OIII4363").iloc[0]),
        "mc_draws": draws,
        "mc_valid_draws": len(outputs["oh12"]),
        "mc_valid_fraction": valid_fraction,
        "direct_valid": bool(
            valid_fraction
            >= float(settings["method"]["minimum_valid_draw_fraction"])
        ),
    }
    for parameter in ("oh12", "logNO", "ebv"):
        for quantile in ("q16", "q50", "q84"):
            result[f"ionrad_{parameter}_{quantile}"] = float(row[f"{parameter}_{quantile}"])
    if outputs["oh12"]:
        for name, values in outputs.items():
            result[f"direct_{name}_q16"], result[f"direct_{name}_q50"], result[f"direct_{name}_q84"] = quantiles(values)
        result["case_b_Ha_Hb_q16"], result["case_b_Ha_Hb_q50"], result["case_b_Ha_Hb_q84"] = quantiles(intrinsic_values)
        for offset in offsets:
            label = "minus" if offset < 0 else "plus"
            q16, q50, q84 = quantiles(sensitivity[offset])
            result[f"direct_oh12_t2_{label}{abs(int(offset))}K_q16"] = q16
            result[f"direct_oh12_t2_{label}{abs(int(offset))}K_q50"] = q50
            result[f"direct_oh12_t2_{label}{abs(int(offset))}K_q84"] = q84
    return result


def bootstrap_median_ci(values: np.ndarray, draws: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    medians = np.median(
        rng.choice(values, size=(int(draws), len(values)), replace=True), axis=1
    )
    return [float(value) for value in np.quantile(medians, [0.025, 0.975])]


def comparison_summary(
    frame: pd.DataFrame, parameter: str, settings: dict, seed: int
) -> dict:
    direct = pd.to_numeric(frame[f"direct_{parameter}_q50"], errors="coerce")
    ionrad = pd.to_numeric(frame[f"ionrad_{parameter}_q50"], errors="coerce")
    use = frame["direct_valid"] & np.isfinite(direct) & np.isfinite(ionrad)
    d = direct[use].to_numpy(float)
    i = ionrad[use].to_numpy(float)
    residual = i - d
    rho, pvalue = stats.spearmanr(d, i) if len(d) >= 3 else (np.nan, np.nan)
    direct_inside = (
        (direct[use] >= frame.loc[use, f"ionrad_{parameter}_q16"])
        & (direct[use] <= frame.loc[use, f"ionrad_{parameter}_q84"])
    )
    ionrad_inside = (
        (ionrad[use] >= frame.loc[use, f"direct_{parameter}_q16"])
        & (ionrad[use] <= frame.loc[use, f"direct_{parameter}_q84"])
    )
    return {
        "n": int(len(d)),
        "ionrad_minus_direct_mean": float(np.mean(residual)),
        "ionrad_minus_direct_median": float(np.median(residual)),
        "median_bias_bootstrap_95_interval": bootstrap_median_ci(
            residual,
            int(settings["method"]["bootstrap_object_resamples"]),
            seed,
        ),
        "residual_mad": float(np.median(np.abs(residual - np.median(residual)))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "absolute_residual_le_0p2_fraction": float(np.mean(np.abs(residual) <= 0.2)),
        "direct_q50_inside_ionrad_68_fraction": float(direct_inside.mean()),
        "ionrad_q50_inside_direct_68_fraction": float(ionrad_inside.mean()),
        "spearman_rho": float(rho),
        "spearman_pvalue": float(pvalue),
    }


def subset_summaries(frame: pd.DataFrame, settings: dict) -> dict:
    output = {}
    for threshold in settings["diagnostic_subsets"][
        "scaled_OIII4363_signal_to_noise_thresholds"
    ]:
        subset = frame.loc[
            frame["direct_valid"]
            & (frame["scaled_SN_OIII4363"] >= float(threshold))
        ]
        output[f"scaled_SN_OIII4363_ge_{float(threshold):g}"] = {
            "cases": int(len(subset)),
            "oh12": comparison_summary(
                subset, "oh12", settings, int(settings["method"]["seed"]) + 100 + int(threshold)
            )
            if len(subset)
            else {"n": 0},
            "logNO": comparison_summary(
                subset, "logNO", settings, int(settings["method"]["seed"]) + 200 + int(threshold)
            )
            if len(subset)
            else {"n": 0},
        }
    return output


def make_figure(frame: pd.DataFrame, output: Path) -> None:
    d = frame.loc[frame["direct_valid"]].copy()
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    panels = [
        ("oh12", "12+log(O/H)", (7.0, 9.3)),
        ("logNO", "log(N/O)", (-2.1, -0.3)),
        ("ebv", "E(B-V) [mag]", (0.0, 0.9)),
    ]
    for ax, (parameter, label, limits) in zip(axes.flat[:3], panels, strict=True):
        ax.errorbar(
            d[f"direct_{parameter}_q50"],
            d[f"ionrad_{parameter}_q50"],
            xerr=[
                d[f"direct_{parameter}_q50"] - d[f"direct_{parameter}_q16"],
                d[f"direct_{parameter}_q84"] - d[f"direct_{parameter}_q50"],
            ],
            yerr=[
                d[f"ionrad_{parameter}_q50"] - d[f"ionrad_{parameter}_q16"],
                d[f"ionrad_{parameter}_q84"] - d[f"ionrad_{parameter}_q50"],
            ],
            fmt="o",
            ms=3.5,
            alpha=0.55,
            color="#3366cc",
            ecolor="#aab7df",
        )
        ax.plot(limits, limits, "k--", lw=1)
        ax.set(
            xlim=limits,
            ylim=limits,
            xlabel=f"Direct diagnostic: {label}",
            ylabel=f"IonRad posterior: {label}",
        )
        ax.grid(alpha=0.2)

    ax = axes[1, 1]
    residual = d["ionrad_oh12_q50"] - d["direct_oh12_q50"]
    scatter = ax.scatter(
        d["scaled_SN_OIII4363"],
        residual,
        c=d["direct_te_o3_q50"],
        cmap="plasma",
        s=32,
        alpha=0.8,
    )
    ax.axhline(0, color="black", linestyle="--", lw=1)
    ax.set(
        xscale="log",
        xlabel="Scaled S/N([O III] 4363)",
        ylabel="IonRad minus direct O/H [dex]",
    )
    ax.grid(alpha=0.2)
    fig.colorbar(scatter, ax=ax, label=r"Direct $T_e$([O III]) [K]")
    fig.suptitle("Prospective auroral validation: 72-object coverage panel")
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/direct_te_validation_v423.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    panel, base, checks = load_panel(settings)

    k_values = extinction_k(np.asarray(list(WAVELENGTHS.values()), float), base)
    atoms = {
        "O3": pn.Atom("O", 3),
        "O2": pn.Atom("O", 2),
        "N2": pn.Atom("N", 2),
        "S2": pn.Atom("S", 2),
        "H1": pn.RecAtom("H", 1),
        "k": dict(zip(WAVELENGTHS, k_values, strict=True)),
    }
    records = [
        analyze_object(
            row,
            base,
            settings,
            int(settings["method"]["seed"]) + index,
            atoms,
        )
        for index, (_, row) in enumerate(panel.iterrows())
    ]
    frame = pd.DataFrame(records)
    output_root = Path(settings["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    table_path = output_root / "direct_te_validation_v423.csv"
    figure_path = output_root / "direct_te_validation_v423.png"
    json_path = output_root / "direct_te_validation_v423.json"
    frame.to_csv(table_path, index=False)
    make_figure(frame, figure_path)

    comparisons = {
        parameter: comparison_summary(
            frame, parameter, settings, int(settings["method"]["seed"]) + offset
        )
        for parameter, offset in (("oh12", 1000), ("logNO", 2000), ("ebv", 3000))
    }
    thresholds = settings["decision_thresholds"]
    direct_valid = int(frame["direct_valid"].sum())
    gates = {
        "minimum_direct_valid_cases": direct_valid
        >= int(thresholds["minimum_direct_valid_cases"]),
        "oh12_median_bias": abs(comparisons["oh12"]["ionrad_minus_direct_median"])
        <= float(thresholds["maximum_absolute_median_bias_dex"]["oh12"]),
        "logNO_median_bias": abs(comparisons["logNO"]["ionrad_minus_direct_median"])
        <= float(thresholds["maximum_absolute_median_bias_dex"]["logNO"]),
        "oh12_interval_overlap": comparisons["oh12"][
            "direct_q50_inside_ionrad_68_fraction"
        ]
        >= float(thresholds["minimum_direct_q50_inside_ionrad_68_fraction"]),
        "logNO_interval_overlap": comparisons["logNO"][
            "direct_q50_inside_ionrad_68_fraction"
        ]
        >= float(thresholds["minimum_direct_q50_inside_ionrad_68_fraction"]),
        "ebv_median_bias": abs(comparisons["ebv"]["ionrad_minus_direct_median"])
        <= float(
            thresholds["maximum_absolute_balmer_minus_ionrad_ebv_median_mag"]
        ),
    }
    summary = {
        "schema_version": 1,
        "scientific_role": settings["scientific_role"],
        "status": "prospective_direct_te_validation_complete",
        "panel_cases": int(len(frame)),
        "direct_valid_cases": direct_valid,
        "prerequisite_checks": checks,
        "comparisons": comparisons,
        "signal_to_noise_subsets": subset_summaries(frame, settings),
        "gates": gates,
        "validation_passed": bool(all(gates.values())),
        "population_reporting_allowed": False,
        "full_catalog_authorized": False,
        "method": settings["method"],
        "interpretation_constraints": settings["interpretation_constraints"],
        "literature_basis": settings["literature_basis"],
        "artifacts": {"table": str(table_path), "figure": str(figure_path)},
        "provenance": {
            "config_sha256": sha256(config_path),
            "script_sha256": sha256(Path(__file__)),
            "exact_summaries_sha256": sha256(
                Path(settings["inputs"]["exact_summaries"])
            ),
            "stage_rows_sha256": sha256(Path(settings["inputs"]["stage_rows"])),
            "observation_table_sha256": sha256(
                Path(settings["inputs"]["observation_table"])
            ),
            "base_config_sha256": sha256(Path(settings["inputs"]["base_config"])),
            "requirements_validation_sha256": sha256(
                Path("requirements-validation-v423.txt")
            ),
            "pyneb_version": pn.__version__,
        },
    }
    atomic_json(summary, json_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
