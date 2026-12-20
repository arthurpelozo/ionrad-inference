"""Build nested, unique-target survey stages with explicit sampling weights.

Stage 100 is a deterministic stress panel and is not population-representative.
Stage 1000 contains the same 100 certainty stress targets plus a 900-target
probability sample from the remaining unique targets.  Population summaries
must use the stored inverse-inclusion weights.  The same construction expands
to stage 10000 and remains nested by design.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from production_grid_v2 import sha256_file
from provenance_v3 import file_sha256, verify_manifest
from utils import kauffmann_cut


PRIMARY_LINES = ("Ha", "Hb", "OIII5007", "NII6584")
WEAK_LINES = (
    "Hg", "Hd", "OIII4363", "OII3726", "OII3729", "SII6717",
    "SII6731", "OI6300", "HeI5876", "ArIII7135", "NeIII3869",
)


def stable_uniform(value: int, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{int(value)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def signal_to_noise(frame: pd.DataFrame, line: str) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return frame[f"{line}_flux"].to_numpy(float) / frame[f"{line}_err"].to_numpy(float)


def add_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["minimum_primary_raw_sn"] = np.nanmin(
        np.column_stack([signal_to_noise(result, line) for line in PRIMARY_LINES]), axis=1
    )
    result["bpt_boundary_distance"] = (
        kauffmann_cut(result.log_NII_Ha.to_numpy(float))
        - result.log_OIII_Hb.to_numpy(float)
    )
    result["balmer_decrement"] = result.Ha_flux.to_numpy(float) / result.Hb_flux.to_numpy(float)
    for line in WEAK_LINES:
        result[f"sn_{line}"] = signal_to_noise(result, line)
    sii_valid = (
        (result.sn_SII6717 >= 3.0)
        & (result.sn_SII6731 >= 3.0)
        & (result.SII6717_flux > 0)
        & (result.SII6731_flux > 0)
    )
    result["sii_ratio"] = (
        result.SII6717_flux / result.SII6731_flux
    ).where(sii_valid)
    result["minimum_weak_line_sn"] = result[
        [f"sn_{line}" for line in WEAK_LINES]
    ].min(axis=1)
    return result


def ranked_candidates(
    frame: pd.DataFrame,
    score: str,
    ascending: bool,
    seed: int,
    mask: pd.Series | np.ndarray | None = None,
) -> list[int]:
    block = frame if mask is None else frame.loc[np.asarray(mask, dtype=bool)]
    block = block[np.isfinite(block[score])].copy()
    block["_tie"] = [stable_uniform(value, seed) for value in block.row_index]
    return block.sort_values([score, "_tie"], ascending=[ascending, True], kind="stable").row_index.astype(int).tolist()


def robust_distance(frame: pd.DataFrame) -> np.ndarray:
    mass = frame.total_logMstar.where(
        np.isfinite(frame.total_logMstar) & frame.total_logMstar.between(0.0, 15.0)
    )
    values = pd.DataFrame(
        {
            "bpt_x": frame.log_NII_Ha,
            "bpt_y": frame.log_OIII_Hb,
            "log_ew": np.log10(frame.Ha_emission_EW_A.clip(lower=1e-6)),
            "log_primary_sn": np.log10(frame.minimum_primary_raw_sn.clip(lower=1e-6)),
            "redshift": frame.redshift,
            "mass": mass,
            "balmer": np.log10(frame.balmer_decrement.clip(lower=1e-6)),
        }
    )
    standardized = []
    for column in values:
        vector = values[column].to_numpy(float)
        median = np.nanmedian(vector)
        mad = 1.4826 * np.nanmedian(np.abs(vector - median))
        scale = mad if np.isfinite(mad) and mad > 0 else np.nanstd(vector)
        standardized.append(np.nan_to_num((vector - median) / max(scale, 1e-8)))
    return np.sqrt(np.sum(np.column_stack(standardized) ** 2, axis=1))


def clean_context_variable(name: str, values: pd.Series | np.ndarray) -> np.ndarray:
    """Mask MPA/JHU undefined/sentinel context values before balance checks.

    These variables do not enter the emission-line likelihood. They are used
    only to audit whether the probability panel resembles the parent sample.
    """
    output = np.asarray(values, dtype=float).copy()
    valid = np.isfinite(output)
    if name in {"total_logMstar", "fiber_logMstar"}:
        valid &= (output > 0.0) & (output < 15.0)
    elif name == "total_logSFR":
        valid &= (output > -5.0) & (output < 5.0)
    output[~valid] = np.nan
    return output


def stress_panel(frame: pd.DataFrame, settings: dict) -> pd.DataFrame:
    quota = int(settings["stress_category_quota"])
    seed = int(settings["deterministic_seed"])
    categories = [
        ("ew_near_14A_cut", "Ha_emission_EW_A", True, None),
        ("bpt_near_kauffmann_boundary", "bpt_boundary_distance", True, frame.bpt_boundary_distance >= 0),
        ("primary_sn_near_5_cut", "minimum_primary_raw_sn", True, None),
        ("high_balmer_decrement", "balmer_decrement", False, None),
        ("high_OIII4363_sn", "sn_OIII4363", False, None),
        ("high_HeI5876_sn", "sn_HeI5876", False, None),
        ("high_ArIII7135_sn", "sn_ArIII7135", False, None),
        ("high_NeIII3869_sn", "sn_NeIII3869", False, None),
        ("high_OI6300_sn", "sn_OI6300", False, None),
        ("low_SII_doublet_ratio", "sii_ratio", True, None),
        ("high_SII_doublet_ratio", "sii_ratio", False, None),
        ("extreme_negative_weak_line_sn", "minimum_weak_line_sn", True, None),
    ]
    requested = list(settings["stress_categories"])
    if requested != [value[0] for value in categories]:
        raise RuntimeError("Implemented stress categories differ from the audited amendment.")
    selected: dict[int, str] = {}
    for index, (name, score, ascending, mask) in enumerate(categories):
        candidates = ranked_candidates(frame, score, ascending, seed + index + 1, mask)
        added = 0
        for row_index in candidates:
            if row_index in selected:
                continue
            selected[row_index] = name
            added += 1
            if added == quota:
                break
        if added != quota:
            raise RuntimeError(f"Stress category {name} supplied only {added}/{quota} unique rows.")

    target = int(settings["stress_objects"])
    if len(selected) > target:
        raise RuntimeError("Stress-category quotas exceed the configured panel size.")
    if len(selected) < target:
        distance = robust_distance(frame)
        order = np.lexsort(
            (
                np.asarray([stable_uniform(value, seed + 1000) for value in frame.row_index]),
                -distance,
            )
        )
        for position in order:
            row_index = int(frame.iloc[position].row_index)
            if row_index not in selected:
                selected[row_index] = "multivariate_observable_extreme"
            if len(selected) == target:
                break
    output = frame.set_index("row_index").loc[list(selected)].reset_index()
    output["panel"] = "certainty_stress"
    output["stress_reason"] = [selected[int(value)] for value in output.row_index]
    return output


def weighted_ks(population: np.ndarray, sample: np.ndarray, weights: np.ndarray) -> float:
    population = np.asarray(population, dtype=float)
    sample = np.asarray(sample, dtype=float)
    weights = np.asarray(weights, dtype=float)
    pfinite = np.isfinite(population)
    sfinite = np.isfinite(sample) & np.isfinite(weights) & (weights > 0)
    population, sample, weights = population[pfinite], sample[sfinite], weights[sfinite]
    if len(population) < 2 or len(sample) < 2:
        return float("inf")
    population = np.sort(population)
    order = np.argsort(sample)
    sample, weights = sample[order], weights[order]
    cumulative = np.cumsum(weights) / weights.sum()
    sample_cdf = np.where(
        np.searchsorted(sample, population, side="right") > 0,
        cumulative[np.maximum(np.searchsorted(sample, population, side="right") - 1, 0)],
        0.0,
    )
    population_cdf = np.arange(1, len(population) + 1) / len(population)
    return float(np.max(np.abs(sample_cdf - population_cdf)))


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    return float(np.average(values[finite], weights=weights[finite]))


def balance_report(population: pd.DataFrame, stage: pd.DataFrame, settings: dict) -> dict:
    indexed = population.set_index("row_index")
    sample = indexed.loc[stage.row_index].reset_index()
    weights = stage.population_weight.to_numpy(float)
    continuous = {
        "log_NII_Ha": population.log_NII_Ha.to_numpy(float),
        "log_OIII_Hb": population.log_OIII_Hb.to_numpy(float),
        "log_Ha_EW": np.log10(population.Ha_emission_EW_A.to_numpy(float)),
        "log_minimum_primary_SN": np.log10(population.minimum_primary_raw_sn.to_numpy(float)),
        "redshift": population.redshift.to_numpy(float),
        "total_logMstar": clean_context_variable("total_logMstar", population.total_logMstar),
        "fiber_logMstar": clean_context_variable("fiber_logMstar", population.fiber_logMstar),
        "total_logSFR": clean_context_variable("total_logSFR", population.total_logSFR),
        "spectrum_median_sn": population.spectrum_median_sn.to_numpy(float),
        "log_balmer_decrement": np.log10(population.balmer_decrement.to_numpy(float)),
    }
    sample_continuous = {
        "log_NII_Ha": sample.log_NII_Ha.to_numpy(float),
        "log_OIII_Hb": sample.log_OIII_Hb.to_numpy(float),
        "log_Ha_EW": np.log10(sample.Ha_emission_EW_A.to_numpy(float)),
        "log_minimum_primary_SN": np.log10(sample.minimum_primary_raw_sn.to_numpy(float)),
        "redshift": sample.redshift.to_numpy(float),
        "total_logMstar": clean_context_variable("total_logMstar", sample.total_logMstar),
        "fiber_logMstar": clean_context_variable("fiber_logMstar", sample.fiber_logMstar),
        "total_logSFR": clean_context_variable("total_logSFR", sample.total_logSFR),
        "spectrum_median_sn": sample.spectrum_median_sn.to_numpy(float),
        "log_balmer_decrement": np.log10(sample.balmer_decrement.to_numpy(float)),
    }
    by_variable = {}
    for name, values in continuous.items():
        finite = np.isfinite(values)
        mean, std = float(np.mean(values[finite])), float(np.std(values[finite], ddof=1))
        sample_mean = weighted_mean(sample_continuous[name], weights)
        population_valid_fraction = float(np.mean(finite))
        sample_valid_fraction = weighted_mean(
            np.isfinite(sample_continuous[name]).astype(float), weights
        )
        by_variable[name] = {
            "population_mean": mean,
            "weighted_sample_mean": sample_mean,
            "absolute_standardized_mean_difference": abs(sample_mean - mean) / max(std, 1e-12),
            "weighted_ks_distance": weighted_ks(values, sample_continuous[name], weights),
            "population_valid_fraction": population_valid_fraction,
            "weighted_sample_valid_fraction": sample_valid_fraction,
            "absolute_valid_fraction_difference": abs(
                sample_valid_fraction - population_valid_fraction
            ),
        }

    detection = {}
    for line in ("OIII4363", "HeI5876", "ArIII7135", "NeIII3869", "OI6300", "SII6717", "SII6731"):
        pflag = population[f"sn_{line}"].to_numpy(float) >= 3.0
        sflag = sample[f"sn_{line}"].to_numpy(float) >= 3.0
        pfraction = float(np.mean(pflag))
        sfraction = weighted_mean(sflag.astype(float), weights)
        detection[line] = {
            "population_fraction": pfraction,
            "weighted_sample_fraction": sfraction,
            "absolute_difference": abs(sfraction - pfraction),
        }

    max_smd = max(value["absolute_standardized_mean_difference"] for value in by_variable.values())
    max_ks = max(value["weighted_ks_distance"] for value in by_variable.values())
    max_context_valid = max(
        value["absolute_valid_fraction_difference"] for value in by_variable.values()
    )
    max_detection = max(value["absolute_difference"] for value in detection.values())
    passed = (
        max_smd <= float(settings["maximum_absolute_standardized_mean_difference"])
        and max_ks <= float(settings["maximum_weighted_ks_distance"])
        and max_detection <= float(settings["maximum_absolute_detection_fraction_difference"])
        and max_context_valid
        <= float(settings["maximum_absolute_context_valid_fraction_difference"])
    )
    return {
        "passed": bool(passed),
        "thresholds": settings,
        "maximum_absolute_standardized_mean_difference": max_smd,
        "maximum_weighted_ks_distance": max_ks,
        "maximum_absolute_detection_fraction_difference": max_detection,
        "maximum_absolute_context_valid_fraction_difference": max_context_valid,
        "continuous": by_variable,
        "line_detection_fractions": detection,
    }


def atomic_json(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--survey-amendment", default="config/survey_v39.yaml")
    args = parser.parse_args()
    config_path, amendment_path = Path(args.config), Path(args.survey_amendment)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    amendment = yaml.safe_load(amendment_path.read_text(encoding="utf-8"))
    if Path(amendment["base_config"]) != config_path:
        raise RuntimeError("Survey amendment points to another base configuration.")
    code_manifest = Path(config["paths"]["code_manifest"])
    ok, detail = verify_manifest(code_manifest)
    if not ok:
        raise RuntimeError(f"Base v3 code freeze failed: {detail}")
    canonical_path = Path(amendment["canonical_primary_rows"])
    if sha256_file(canonical_path) != amendment["canonical_primary_rows_sha256"]:
        raise RuntimeError("Canonical unique-target row list differs from the audited checksum.")

    canonical = pd.read_csv(canonical_path)
    observation_path = Path(config["paths"]["selected_catalog"])
    needed = [
        "source_row", "plate", "mjd", "fiber", "primary_HII_EW",
        "log_NII_Ha", "log_OIII_Hb", "Ha_emission_EW_A", "redshift",
        "total_logMstar", "fiber_logMstar", "total_logSFR", "spectrum_median_sn",
    ] + [f"{line}_{suffix}" for line in (*PRIMARY_LINES, *WEAK_LINES) for suffix in ("flux", "err")]
    observations = pd.read_csv(observation_path, usecols=needed)
    selected = observations.iloc[canonical.row_index.to_numpy(int)].copy()
    selected.insert(0, "row_index", canonical.row_index.to_numpy(np.int64))
    for column in ("object_group_id", "repeat_count"):
        selected[column] = canonical[column].to_numpy()
    if not np.array_equal(selected.source_row.to_numpy(int), canonical.source_row.to_numpy(int)):
        raise RuntimeError("Canonical row indices no longer match the frozen observation table.")
    selected = add_diagnostics(selected)

    design = amendment["stage_design"]
    stress = stress_panel(selected, design)
    stress_rows = set(stress.row_index.astype(int))
    remainder = selected.loc[~selected.row_index.isin(stress_rows)].copy()
    seed = int(design["deterministic_seed"])
    remainder["_probability_key"] = [stable_uniform(value, seed) for value in remainder.row_index]
    remainder = remainder.sort_values(["_probability_key", "row_index"], kind="stable")
    remainder["panel"] = "probability_sample"
    remainder["stress_reason"] = ""
    order = pd.concat((stress, remainder), ignore_index=True)
    order.insert(0, "analysis_order", np.arange(len(order), dtype=np.int64))

    survey_root = Path(amendment["survey_root"])
    survey_root.mkdir(parents=True, exist_ok=True)
    order_columns = [
        "analysis_order", "row_index", "source_row", "plate", "mjd", "fiber",
        "object_group_id", "repeat_count", "panel", "stress_reason",
    ]
    order_path = survey_root / "unique_target_analysis_order.csv.gz"
    order[order_columns].to_csv(
        order_path, index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )

    summaries = {}
    total, stress_count = len(order), len(stress)
    for label in design["stages"]:
        count = total if str(label) == "full" else min(int(label), total)
        stage_name = "full" if count == total else str(count)
        stage = order.iloc[:count].copy()
        probability_count = int((stage.panel == "probability_sample").sum())
        if stage_name == "100":
            stage["inclusion_probability"] = 1.0
            stage["population_weight"] = 1.0
            population_reporting = False
        elif stage_name == "full":
            stage["inclusion_probability"] = 1.0
            stage["population_weight"] = 1.0
            population_reporting = True
        else:
            probability = probability_count / (total - stress_count)
            stage["inclusion_probability"] = np.where(stage.panel == "certainty_stress", 1.0, probability)
            stage["population_weight"] = 1.0 / stage.inclusion_probability
            population_reporting = int(stage_name) >= int(design["population_reporting_minimum_stage"])
        root = survey_root / f"stage_{stage_name}"
        root.mkdir(parents=True, exist_ok=True)
        rows_path = root / "rows.csv"
        stage[order_columns + ["inclusion_probability", "population_weight"]].to_csv(rows_path, index=False)
        metadata = {
            "schema_version": 1,
            "stage": stage_name,
            "rows": len(stage),
            "unique_physical_targets": True,
            "nested_stage": True,
            "stress_panel_rows": int((stage.panel == "certainty_stress").sum()),
            "probability_panel_rows": probability_count,
            "population_reporting_allowed_by_design": population_reporting,
            "population_estimator": design["population_estimator"],
            "rows_sha256": sha256_file(rows_path),
            "analysis_order_sha256": sha256_file(order_path),
            "canonical_rows_sha256": sha256_file(canonical_path),
            "base_config_sha256": sha256_file(config_path),
            "base_code_manifest_sha256": file_sha256(code_manifest),
            "survey_amendment_sha256": sha256_file(amendment_path),
        }
        atomic_json(metadata, root / "stage_metadata.json")
        summaries[stage_name] = metadata

    stage1000 = pd.read_csv(survey_root / "stage_1000/rows.csv")
    balance = balance_report(selected, stage1000, amendment["balance_gate"])
    balance.update(
        {
            "population_rows": total,
            "stage_rows": len(stage1000),
            "certainty_stress_rows": int((stage1000.panel == "certainty_stress").sum()),
            "probability_sample_rows": int((stage1000.panel == "probability_sample").sum()),
            "weighted_total": float(stage1000.population_weight.sum()),
        }
    )
    atomic_json(balance, survey_root / "stage_1000/sample_balance_report.json")
    design_summary = {
        "schema_version": 1,
        "design_gate_passed": bool(balance["passed"]),
        "canonical_unique_targets": total,
        "stress_panel_rows": stress_count,
        "nested_stages": summaries,
        "stage_1000_balance_report": str(survey_root / "stage_1000/sample_balance_report.json"),
        "stage_1000_balance_report_sha256": sha256_file(survey_root / "stage_1000/sample_balance_report.json"),
        "analysis_order": str(order_path),
        "analysis_order_sha256": sha256_file(order_path),
    }
    atomic_json(design_summary, survey_root / "SURVEY_DESIGN_V39.json")
    print(json.dumps({"design": design_summary, "balance": balance}, indent=2))
    if not balance["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
