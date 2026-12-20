"""Read-only v4.2.4 audit of the completed v4.2.3 auroral direct-Te validation.

provenance (handoff P0.1): recompute every recorded input hash, the 72
posterior-sample hashes, identities across design, exact and direct rows and the
observation table, the denominators, the recorded statistics and the gates.  Any
mismatch is reported as a finding, never repaired.

audit (handoff P0.2): per-case attrition and residual table, summaries by
selection cell and scaled [O III] 4363 S/N with all 72 cases in the
denominators, v4.2.2-style comparators on the overlapping valid domain, and a
residual-versus-excitation/S-N figure.

Nothing under the v4.2.3 roots is modified.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import yaml

from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


SCRIPT = Path(__file__)
IDENTITY = ["analysis_order", "row_index", "source_row", "plate", "mjd", "fiber"]
PARAMETERS = ("oh12", "logNO", "ebv")


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def hash_check(name: str, recorded, path) -> dict:
    path = Path(path)
    current = file_sha256(path) if path.is_file() else None
    return {
        "name": name,
        "path": str(path).replace("\\", "/"),
        "recorded": recorded,
        "current": current,
        "match": bool(current and recorded and current.upper() == str(recorded).upper()),
    }


def close(a, b, tolerance: float) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tolerance) for x, y in zip(a, b))
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return True
    return abs(a - b) <= tolerance * max(1.0, abs(a), abs(b))


class Inputs:
    def __init__(self, settings_path: Path):
        self.settings_path = settings_path
        self.settings = load_yaml(settings_path)
        paths = self.settings["inputs"]
        self.paths = {key: Path(value) for key, value in paths.items()}
        self.direct_settings = load_yaml(self.paths["direct_settings"])
        self.exact_settings = load_yaml(self.paths["exact_settings"])
        self.design_settings = load_yaml(self.paths["design_settings"])
        self.reference_settings = load_yaml(self.paths["reference_settings"])
        self.benchmark_settings = load_yaml(self.paths["benchmark_settings"])
        self.direct = pd.read_csv(self.paths["direct_table"])
        self.direct_result = load_json(self.paths["direct_result"])
        self.exact = pd.read_csv(self.paths["exact_rows"])
        self.exact_summary = load_json(self.paths["exact_summary"])
        self.design = pd.read_csv(self.paths["design_rows"])
        self.design_metadata = load_json(self.paths["design_metadata"])
        self.cases = {
            int(load_json(path)["analysis_order"]): load_json(path)
            for path in sorted(self.paths["exact_cases"].glob("case_*.json"))
        }
        observation_path = Path(self.direct_settings["inputs"]["observation_table"])
        rows = self.design.row_index.astype(int).to_numpy()
        table = pd.read_csv(observation_path)
        self.observations = table.iloc[rows].reset_index(drop=True)
        self.observations.insert(0, "row_index", rows)
        self.observation_rows = len(table)
        self.root = Path(self.settings["output_root"])


# ----------------------------------------------------------------------------
# P0.1 provenance
# ----------------------------------------------------------------------------


def amendment_observation_path(inputs: Inputs) -> Path:
    for key in ("likelihood_amendment_v406", "likelihood_amendment_v405"):
        amendment = load_yaml(Path(inputs.exact_settings[key]))
        table = amendment.get("observation_table")
        if isinstance(table, dict) and table.get("output"):
            return Path(table["output"])
    return Path(inputs.direct_settings["inputs"]["observation_table"])


def provenance(inputs: Inputs) -> dict:
    settings = inputs.settings
    claims = settings["handoff_claims"]
    tolerance = float(settings["audit"]["comparison_tolerance_relative"])
    findings: list[str] = []

    snapshots = [
        hash_check("direct_table_snapshot", claims["direct_table_sha256"], inputs.paths["direct_table"]),
        hash_check("direct_result_snapshot", claims["direct_result_sha256"], inputs.paths["direct_result"]),
    ]

    recorded = inputs.direct_result["provenance"]
    d_inputs = inputs.direct_settings["inputs"]
    direct_hashes = [
        hash_check("config", recorded["config_sha256"], inputs.paths["direct_settings"]),
        hash_check("script", recorded["script_sha256"], "src/direct_te_validation_v423_vectorized.py"),
        hash_check("scalar_reference_script", recorded["scalar_reference_script_sha256"], "src/direct_te_validation_v423.py"),
        hash_check("exact_summaries", recorded["exact_summaries_sha256"], d_inputs["exact_summaries"]),
        hash_check("stage_rows", recorded["stage_rows_sha256"], d_inputs["stage_rows"]),
        hash_check("observation_table", recorded["observation_table_sha256"], d_inputs["observation_table"]),
        hash_check("base_config", recorded["base_config_sha256"], d_inputs["base_config"]),
        hash_check("requirements_validation", recorded["requirements_validation_sha256"], "requirements-validation-v423.txt"),
    ]
    pyneb = {"recorded": recorded.get("pyneb_version"), "installed": version("pyneb")}
    pyneb["match"] = pyneb["recorded"] == pyneb["installed"]

    recorded = inputs.exact_summary["provenance"]
    e = inputs.exact_settings
    exact_hashes = [
        hash_check("settings", recorded["settings_sha256"], inputs.paths["exact_settings"]),
        hash_check("base_config", recorded["base_config_sha256"], e["base_config"]),
        hash_check("likelihood_v405", recorded["likelihood_v405_sha256"], e["likelihood_amendment_v405"]),
        hash_check("likelihood_v406", recorded["likelihood_v406_sha256"], e["likelihood_amendment_v406"]),
        hash_check("stage_rows", recorded["stage_rows_sha256"], e["stage_rows"]),
        hash_check("stage_metadata", recorded["stage_metadata_sha256"], e["stage_metadata"]),
        hash_check("observation_table", recorded["observation_table_sha256"], amendment_observation_path(inputs)),
        hash_check("scalar_likelihood", recorded["scalar_likelihood_sha256"], "src/inference_v406.py"),
        hash_check("vector_likelihood", recorded["vector_likelihood_sha256"], "src/inference_sampler_v406.py"),
        hash_check("core_runner", recorded["core_runner_sha256"], "src/run_reference_stage1000_v410.py"),
        hash_check("runner", recorded["runner_sha256"], "src/run_auroral_validation_v423.py"),
        hash_check("rows_output", inputs.exact_summary["rows_sha256"], inputs.paths["exact_rows"]),
    ]
    candidate_match = recorded.get("candidate") == e.get("candidate")

    recorded = inputs.design_metadata["provenance"]
    g = inputs.design_settings
    design_hashes = [
        hash_check("config", recorded["config_sha256"], inputs.paths["design_settings"]),
        hash_check("base_config", recorded["base_config_sha256"], g["inputs"]["base_config"]),
        hash_check("canonical_targets", recorded["canonical_targets_sha256"], g["inputs"]["canonical_targets"]),
        hash_check("observation_table_raw_v3", recorded["observation_table_sha256"], g["inputs"]["observation_table"]),
        hash_check("previous_exact_stage", recorded["previous_exact_stage_sha256"], g["inputs"]["previous_exact_stage"]),
        hash_check("selected_rows", recorded["selected_rows_sha256"], g["outputs"]["selected_rows"]),
    ]
    for group, checks in (
        ("snapshot", snapshots),
        ("direct", direct_hashes),
        ("exact", exact_hashes),
        ("design", design_hashes),
    ):
        for check in checks:
            if not check["match"]:
                findings.append(f"{group} hash mismatch: {check['name']} ({check['path']})")
    if not pyneb["match"]:
        findings.append(f"PyNeb version recorded {pyneb['recorded']} but installed {pyneb['installed']}")
    if not candidate_match:
        findings.append("exact candidate differs from exact settings")

    # Case records and posterior samples
    exact_provenance = inputs.exact_summary["provenance"]
    case_checks = []
    for order in sorted(inputs.exact.analysis_order.astype(int)):
        case = inputs.cases.get(order)
        if case is None:
            case_checks.append({"analysis_order": order, "present": False})
            findings.append(f"case record missing for order {order}")
            continue
        sample_path = Path(str(case["sample_file"]).replace("\\", "/"))
        current = file_sha256(sample_path) if sample_path.is_file() else None
        samples = np.load(sample_path)["samples"] if current else None
        check = {
            "analysis_order": order,
            "present": True,
            "status_success": case.get("status") == "success",
            "valid": bool(case.get("valid")),
            "provenance_equals_exact_summary": case.get("provenance") == exact_provenance,
            "sample_hash_match": bool(current and current.upper() == str(case.get("sample_file_sha256")).upper()),
            "sample_shape": None if samples is None else list(samples.shape),
            "samples_finite": None if samples is None else bool(np.isfinite(samples).all()),
        }
        case_checks.append(check)
        for key in ("status_success", "valid", "provenance_equals_exact_summary", "sample_hash_match", "samples_finite"):
            if not check[key]:
                findings.append(f"case {order}: {key} failed")
        if check["sample_shape"] != [2000, 9]:
            findings.append(f"case {order}: sample shape {check['sample_shape']}")

    # Identities
    design = inputs.design[IDENTITY].astype(np.int64).sort_values("analysis_order").reset_index(drop=True)
    exact = inputs.exact[IDENTITY].astype(np.int64).sort_values("analysis_order").reset_index(drop=True)
    direct = inputs.direct[IDENTITY].astype(np.int64).sort_values("analysis_order").reset_index(drop=True)
    cases = pd.DataFrame(
        [{key: int(inputs.cases[o][key]) for key in IDENTITY} for o in sorted(inputs.cases)]
    )
    obs = inputs.observations
    observation_identity = (
        (obs.source_row.astype(np.int64).to_numpy() == inputs.design.source_row.astype(np.int64).to_numpy())
        & (obs.plate.astype(np.int64).to_numpy() == inputs.design.plate.astype(np.int64).to_numpy())
        & (obs.mjd.astype(np.int64).to_numpy() == inputs.design.mjd.astype(np.int64).to_numpy())
        & (obs.fiber.astype(np.int64).to_numpy() == inputs.design.fiber.astype(np.int64).to_numpy())
    )
    identity = {
        "design_rows": int(len(design)),
        "exact_rows": int(len(exact)),
        "direct_rows": int(len(direct)),
        "case_records": int(len(cases)),
        "design_equals_exact": bool(design.equals(exact)),
        "design_equals_direct": bool(design.equals(direct)),
        "design_equals_case_records": bool(design.equals(cases)),
        "observation_table_identity_matches": int(observation_identity.sum()),
        "unique_source_rows": int(inputs.design.source_row.nunique()),
        "unique_object_groups": int(inputs.design.object_group_id.nunique()),
    }
    for key in ("design_equals_exact", "design_equals_direct", "design_equals_case_records"):
        if not identity[key]:
            findings.append(f"identity mismatch: {key}")
    if identity["observation_table_identity_matches"] != len(design):
        findings.append("observation-table identity mismatch")

    reference_rows = pd.read_csv(inputs.reference_settings["stage_rows"])
    overlap = {
        "reference_rows": int(len(reference_rows)),
        "shared_source_rows": int(len(set(reference_rows.source_row) & set(inputs.design.source_row))),
        "shared_object_groups": int(len(set(reference_rows.object_group_id) & set(inputs.design.object_group_id))),
    }
    if overlap["shared_source_rows"] or overlap["shared_object_groups"]:
        findings.append("auroral panel overlaps the v4.1.0 reference stage")

    # Denominators and named case lists
    merged = inputs.design[["analysis_order", "selection_cell", "scaled_SN_OIII4363"]].merge(
        inputs.direct[["analysis_order", "direct_valid", "mc_valid_draws", "ionrad_oh12_q50", "direct_oh12_q50"]],
        on="analysis_order",
    ).merge(inputs.exact[["analysis_order", "status", "valid", "ppc_p_value"]], on="analysis_order")
    failures = merged[~merged.direct_valid.astype(bool)]
    failure_draws = {int(o): int(v) for o, v in zip(failures.analysis_order, failures.mc_valid_draws)}
    floor = 1.0 / (int(settings["audit"]["ppc_draws"]) + 1)
    ppc_floor = sorted(int(o) for o in merged.analysis_order[merged.ppc_p_value <= floor + 1e-12])
    valid = merged[merged.direct_valid.astype(bool)]
    residual = valid.ionrad_oh12_q50 - valid.direct_oh12_q50
    large = valid[residual.abs() > float(settings["audit"]["large_offset_dex"])]
    obs = inputs.observations.copy()
    obs["analysis_order"] = inputs.design.analysis_order.to_numpy()
    negative_sii = sorted(
        int(o)
        for o in obs.analysis_order[(obs.SII6717_err <= 0) | (obs.SII6731_err <= 0)]
    )
    denominators = {
        "design_cases": int(len(inputs.design)),
        "exact_successful": int((inputs.exact.status == "success").sum()),
        "exact_valid": int(inputs.exact.valid.astype(bool).sum()),
        "direct_valid": int(inputs.direct.direct_valid.astype(bool).sum()),
        "direct_failures_valid_draws": failure_draws,
        "direct_failure_cells": sorted(set(failures.selection_cell)),
        "ppc_floor_orders": ppc_floor,
        "ppc_floor_value": floor,
        "large_oh12_offset_orders": sorted(int(o) for o in large.analysis_order),
        "large_oh12_offsets_all_positive": bool((residual[residual.abs() > 0.2] > 0).all()),
        "large_oh12_offsets_max_scaled_snr": float(large.scaled_SN_OIII4363.max()),
        "negative_sii_error_orders": negative_sii,
        "direct_valid_oh12_q50_range": [float(valid.direct_oh12_q50.min()), float(valid.direct_oh12_q50.max())],
        "by_cell": {
            cell: {
                "design": int(len(group)),
                "exact_valid": int(group.valid.astype(bool).sum()),
                "direct_valid": int(group.direct_valid.astype(bool).sum()),
            }
            for cell, group in merged.groupby("selection_cell")
        },
    }
    claim_checks = {
        "design_cases": denominators["design_cases"] == claims["design_cases"],
        "exact_valid_cases": denominators["exact_valid"] == claims["exact_valid_cases"],
        "direct_valid_cases": denominators["direct_valid"] == claims["direct_valid_cases"],
        "direct_failures_valid_draws": failure_draws == {int(k): int(v) for k, v in claims["direct_failures_valid_draws"].items()},
        "ppc_floor_orders": ppc_floor == sorted(claims["ppc_floor_orders"]),
        "large_oh12_offset_orders": denominators["large_oh12_offset_orders"] == sorted(claims["large_oh12_offset_orders"]),
        "negative_sii_error_orders": negative_sii == sorted(claims["negative_sii_error_orders"]),
    }

    # Recompute the recorded statistics and gates from the saved table
    recomputed = {}
    statistic_checks = {}
    direct_frame = inputs.direct.copy()
    direct_frame["direct_valid"] = direct_frame.direct_valid.astype(bool)
    seed = int(inputs.direct_settings["method"]["seed"])
    for parameter, offset in (("oh12", 1000), ("logNO", 2000), ("ebv", 3000)):
        value = comparison_summary(direct_frame, parameter, inputs.direct_settings, seed + offset)
        recomputed[parameter] = value
        recorded_value = inputs.direct_result["comparisons"][parameter]
        statistic_checks[parameter] = {
            key: close(value[key], recorded_value.get(key), tolerance) for key in value
        }
        for key, ok in statistic_checks[parameter].items():
            if not ok:
                findings.append(f"recorded statistic differs: {parameter}.{key}")
    thresholds = inputs.direct_settings["decision_thresholds"]
    gates = {
        "minimum_direct_valid_cases": denominators["direct_valid"] >= int(thresholds["minimum_direct_valid_cases"]),
        "oh12_median_bias": abs(recomputed["oh12"]["ionrad_minus_direct_median"]) <= float(thresholds["maximum_absolute_median_bias_dex"]["oh12"]),
        "logNO_median_bias": abs(recomputed["logNO"]["ionrad_minus_direct_median"]) <= float(thresholds["maximum_absolute_median_bias_dex"]["logNO"]),
        "oh12_interval_overlap": recomputed["oh12"]["direct_q50_inside_ionrad_68_fraction"] >= float(thresholds["minimum_direct_q50_inside_ionrad_68_fraction"]),
        "logNO_interval_overlap": recomputed["logNO"]["direct_q50_inside_ionrad_68_fraction"] >= float(thresholds["minimum_direct_q50_inside_ionrad_68_fraction"]),
        "ebv_median_bias": abs(recomputed["ebv"]["ionrad_minus_direct_median"]) <= float(thresholds["maximum_absolute_balmer_minus_ionrad_ebv_median_mag"]),
    }
    gates_match = gates == inputs.direct_result["gates"]
    if not gates_match:
        findings.append("recomputed gates differ from the recorded gates")
    n = recomputed["oh12"]["n"]
    minimum = float(thresholds["minimum_direct_q50_inside_ionrad_68_fraction"])
    margins = {
        parameter: {
            "inside": int(round(recomputed[parameter]["direct_q50_inside_ionrad_68_fraction"] * n)),
            "n": n,
            "minimum_inside_to_pass": int(np.ceil(minimum * n)),
        }
        for parameter in ("oh12", "logNO")
    }
    for parameter, value in margins.items():
        value["cases_that_can_flip_before_failure"] = value["inside"] - value["minimum_inside_to_pass"]
    containment_claims = {
        parameter: [margins.get(parameter, {}).get("inside"), n] == list(claims[f"{parameter}_containment"])
        for parameter in ("oh12", "logNO")
    }
    ebv_inside = int(round(recomputed["ebv"]["direct_q50_inside_ionrad_68_fraction"] * n))
    containment_claims["ebv"] = [ebv_inside, n] == list(claims["ebv_containment"])
    claim_checks.update({f"containment_{k}": v for k, v in containment_claims.items()})
    for key, ok in claim_checks.items():
        if not ok:
            findings.append(f"handoff claim not reproduced: {key}")

    # Recorded status metadata (reported, not rewritten)
    state = load_json(inputs.paths["pipeline_state"])
    status_metadata = {
        "direct_result_status": inputs.direct_result.get("status"),
        "direct_validation_passed": inputs.direct_result.get("validation_passed"),
        "direct_prerequisite_checks_all_true": bool(all(inputs.direct_result["prerequisite_checks"].values())),
        "exact_all_cases_valid": inputs.exact_summary.get("all_cases_valid"),
        "exact_settings_status_field": inputs.exact_settings.get("status"),
        "design_metadata_status": inputs.design_metadata.get("status"),
        "population_reporting_allowed": {
            "direct": inputs.direct_result.get("population_reporting_allowed"),
            "exact": inputs.exact_summary.get("population_reporting_allowed"),
            "design": inputs.design_metadata.get("population_reporting_allowed"),
        },
        "full_catalog_authorized": {
            "direct": inputs.direct_result.get("full_catalog_authorized"),
            "exact": inputs.exact_summary.get("full_catalog_authorized"),
            "design": inputs.design_metadata.get("full_catalog_authorized"),
        },
        "pipeline_state": {key: state.get(key) for key in ("state", "phase", "updated_local", "last_completed_phase")},
    }
    stale = []
    if status_metadata["exact_settings_status_field"] == "prepared_not_started" and status_metadata["exact_all_cases_valid"]:
        stale.append("config/auroral_exact_v423.yaml still reads status prepared_not_started although 72/72 exact fits completed")
    if str(state.get("state", "")).startswith("v422"):
        stale.append("runs/ionrad_v3_20260910/PIPELINE_STATE.json still describes the v4.2.2 blocker; v4.2.3 completion is not recorded there")
    status_metadata["stale_records_left_unchanged"] = stale
    holds = [*status_metadata["population_reporting_allowed"].values(), *status_metadata["full_catalog_authorized"].values()]
    if any(holds):
        findings.append("a v4.2.3 product authorizes population reporting or the full catalogue")

    result = {
        "schema_version": 1,
        "scientific_role": inputs.settings["scientific_role"],
        "action": "provenance_P0.1",
        "findings": findings,
        "all_checks_passed": not findings,
        "snapshots": snapshots,
        "direct_result_input_hashes": direct_hashes,
        "pyneb": pyneb,
        "exact_summary_input_hashes": exact_hashes,
        "exact_candidate_matches_settings": candidate_match,
        "design_metadata_input_hashes": design_hashes,
        "case_records": {
            "checked": len(case_checks),
            "all_present": all(c.get("present") for c in case_checks),
            "all_success_and_valid": all(c.get("status_success") and c.get("valid") for c in case_checks),
            "all_provenance_equal_exact_summary": all(c.get("provenance_equals_exact_summary") for c in case_checks),
            "all_sample_hashes_match": all(c.get("sample_hash_match") for c in case_checks),
            "all_samples_2000x9_finite": all(c.get("sample_shape") == [2000, 9] and c.get("samples_finite") for c in case_checks),
        },
        "identity": identity,
        "overlap_with_reference_stage": overlap,
        "denominators": denominators,
        "handoff_claim_checks": claim_checks,
        "recomputed_statistics_match_recorded": statistic_checks,
        "recomputed_gates": gates,
        "recomputed_gates_match_recorded": gates_match,
        "containment_gate_margins": margins,
        "status_metadata": status_metadata,
        "provenance_of_this_audit": {
            "settings_sha256": file_sha256(inputs.settings_path),
            "script_sha256": file_sha256(SCRIPT),
        },
    }
    atomic_json(result, inputs.root / "provenance_check_v424.json")
    return result


def bootstrap_median_ci(values: np.ndarray, draws: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(values, size=(int(draws), len(values)), replace=True), axis=1)
    return [float(value) for value in np.quantile(medians, [0.025, 0.975])]


def comparison_summary(frame: pd.DataFrame, parameter: str, settings: dict, seed: int) -> dict:
    """Independent re-implementation of the recorded v4.2.3 comparison statistics."""
    direct = pd.to_numeric(frame[f"direct_{parameter}_q50"], errors="coerce")
    ionrad = pd.to_numeric(frame[f"ionrad_{parameter}_q50"], errors="coerce")
    use = frame["direct_valid"] & np.isfinite(direct) & np.isfinite(ionrad)
    d = direct[use].to_numpy(float)
    i = ionrad[use].to_numpy(float)
    residual = i - d
    rho, pvalue = stats.spearmanr(d, i)
    direct_inside = (direct[use] >= frame.loc[use, f"ionrad_{parameter}_q16"]) & (
        direct[use] <= frame.loc[use, f"ionrad_{parameter}_q84"]
    )
    ionrad_inside = (ionrad[use] >= frame.loc[use, f"direct_{parameter}_q16"]) & (
        ionrad[use] <= frame.loc[use, f"direct_{parameter}_q84"]
    )
    return {
        "n": int(len(d)),
        "ionrad_minus_direct_mean": float(np.mean(residual)),
        "ionrad_minus_direct_median": float(np.median(residual)),
        "median_bias_bootstrap_95_interval": bootstrap_median_ci(
            residual, int(settings["method"]["bootstrap_object_resamples"]), seed
        ),
        "residual_mad": float(np.median(np.abs(residual - np.median(residual)))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "absolute_residual_le_0p2_fraction": float(np.mean(np.abs(residual) <= 0.2)),
        "direct_q50_inside_ionrad_68_fraction": float(direct_inside.mean()),
        "ionrad_q50_inside_direct_68_fraction": float(ionrad_inside.mean()),
        "spearman_rho": float(rho),
        "spearman_pvalue": float(pvalue),
    }


# ----------------------------------------------------------------------------
# P0.2 stratified audit
# ----------------------------------------------------------------------------


def case_table(inputs: Inputs) -> pd.DataFrame:
    settings = inputs.settings
    base = load_yaml(Path(inputs.direct_settings["inputs"]["base_config"]))
    scales = base["inference"]["formal_error_scale_by_line"]
    frame = inputs.design[
        IDENTITY
        + [
            "object_group_id",
            "selection_cell",
            "scaled_SN_OIII4363",
            "log_OIII5007_Hb",
            "log_NII6584_Ha",
            "log_OIII5007_OII_sum",
            "redshift",
            "total_logMstar",
        ]
    ].copy()
    frame["excitation_tertile"] = frame.selection_cell.str.slice(0, 2)
    frame["nitrogen_tertile"] = frame.selection_cell.str.slice(3, 5)
    exact_columns = [
        "analysis_order",
        "status",
        "valid",
        "weighted_effective_sample_size",
        "ppc_p_value",
        *[f"{p}_boundary_mass" for p in ("oh12", "logNO", "ebv", "logU", "lognH")],
        "logU_q50",
        "lognH_q50",
    ]
    frame = frame.merge(inputs.exact[exact_columns], on="analysis_order", validate="one_to_one")
    direct_columns = [c for c in inputs.direct.columns if c not in IDENTITY[1:] + ["selection_cell", "scaled_SN_OIII4363"]]
    frame = frame.merge(inputs.direct[direct_columns], on="analysis_order", validate="one_to_one")
    frame["direct_valid"] = frame.direct_valid.astype(bool)
    floor = 1.0 / (int(settings["audit"]["ppc_draws"]) + 1)
    frame["ppc_at_floor"] = frame.ppc_p_value <= floor + 1e-12
    for parameter in PARAMETERS:
        frame[f"delta_{parameter}"] = np.where(
            frame.direct_valid, frame[f"ionrad_{parameter}_q50"] - frame[f"direct_{parameter}_q50"], np.nan
        )
        sigma_i = 0.5 * (frame[f"ionrad_{parameter}_q84"] - frame[f"ionrad_{parameter}_q16"])
        sigma_d = 0.5 * (frame[f"direct_{parameter}_q84"] - frame[f"direct_{parameter}_q16"])
        frame[f"ionrad_{parameter}_half_width68"] = sigma_i
        frame[f"direct_{parameter}_half_width68"] = sigma_d
        frame[f"z_{parameter}"] = frame[f"delta_{parameter}"] / np.sqrt(sigma_i**2 + sigma_d**2)
        frame[f"direct_inside_ionrad68_{parameter}"] = np.where(
            frame.direct_valid,
            (frame[f"direct_{parameter}_q50"] >= frame[f"ionrad_{parameter}_q16"])
            & (frame[f"direct_{parameter}_q50"] <= frame[f"ionrad_{parameter}_q84"]),
            np.nan,
        )
    large = float(settings["audit"]["large_offset_dex"])
    frame["large_positive_oh12_offset"] = frame.delta_oh12 > large
    frame["large_negative_oh12_offset"] = frame.delta_oh12 < -large
    for side in ("minus", "plus"):
        frame[f"delta_oh12_t2_{side}1000K"] = np.where(
            frame.direct_valid,
            frame.ionrad_oh12_q50 - frame[f"direct_oh12_t2_{side}1000K_q50"],
            np.nan,
        )

    # Observed fluxes and scaled errors (same scales as the likelihood and the direct solver)
    obs = inputs.observations
    hb = obs.Hb_flux.to_numpy(float)

    def scaled_error(line: str) -> np.ndarray:
        key = "Hb" if line == "Hb" else f"{line}_Hb"
        return obs[f"{line}_err"].to_numpy(float) * float(scales[key])

    for line in ("OIII4363", "OIII5007", "NII6584", "SII6717", "SII6731", "Ha", "HeI5876", "ArIII7135", "NeIII3869"):
        flux = obs[f"{line}_flux"].to_numpy(float)
        frame[f"obs_{line}_over_Hb"] = flux / hb
        error = scaled_error(line)
        frame[f"obs_{line}_scaled_snr"] = np.where(error > 0, flux / error, np.nan)
        frame[f"obs_{line}_error_nonpositive"] = ~(obs[f"{line}_err"].to_numpy(float) > 0)
    frame["obs_OIII4363_over_OIII5007"] = obs.OIII4363_flux.to_numpy(float) / obs.OIII5007_flux.to_numpy(float)
    frame["obs_OII_sum_over_Hb"] = obs.OII3727sum_flux.to_numpy(float) / hb
    frame["obs_SII_ratio_6717_6731"] = obs.SII6717_flux.to_numpy(float) / obs.SII6731_flux.to_numpy(float)
    frame["obs_Ha_over_Hb"] = obs.Ha_flux.to_numpy(float) / hb

    # Posterior predictive residuals recorded in each exact case
    residual_rows = []
    for order in frame.analysis_order:
        case = inputs.cases[int(order)]
        residuals = case["posterior_predictive"]["median_standardized_residual_by_line"]
        row = {"analysis_order": int(order)}
        row.update({f"ppc_z_{name}": float(value) for name, value in residuals.items()})
        values = np.array([v for v in residuals.values() if v is not None], float)
        row["ppc_max_abs_z"] = float(np.nanmax(np.abs(values)))
        row["ppc_line_max_abs_z"] = max(residuals, key=lambda k: abs(residuals[k]) if residuals[k] is not None else -1)
        row["ppc_median_reduced_quadratic"] = float(case["posterior_predictive"]["median_reduced_observed_quadratic"])
        row["nautilus_max_log_likelihood"] = float(case["diagnostics"]["maximum_log_likelihood"])
        residual_rows.append(row)
    frame = frame.merge(pd.DataFrame(residual_rows), on="analysis_order", validate="one_to_one")

    # v4.2.2-style strong-line comparators on their declared valid domain
    calibrations = inputs.benchmark_settings["calibrations"]
    n2 = frame.log_NII6584_Ha
    o3n2 = frame.log_OIII5007_Hb - frame.log_NII6584_Ha
    frame["n2_index"] = n2
    frame["o3n2_index"] = o3n2
    frame["pp04_n2_oh12"] = 8.90 + 0.57 * n2
    frame["pp04_o3n2_oh12"] = 8.73 - 0.32 * o3n2
    lo, hi = calibrations["pp04_n2"]["valid_index_range"]
    frame["pp04_n2_in_domain"] = n2.between(lo, hi)
    lo, hi = calibrations["pp04_o3n2"]["valid_index_range"]
    frame["pp04_o3n2_in_domain"] = o3n2.between(lo, hi)
    frame["mpa_cl01_oh12_median"] = mpa_oh(inputs, frame.source_row.to_numpy(np.int64))

    # Labels kept for the audit; none removes a case
    frame["audit_group"] = np.select(
        [~frame.direct_valid, frame.large_positive_oh12_offset | frame.large_negative_oh12_offset],
        ["direct_failure", "large_oh12_offset"],
        "other_direct_valid",
    )
    frame["negative_sii_error"] = frame.obs_SII6717_error_nonpositive | frame.obs_SII6731_error_nonpositive
    return frame.sort_values("analysis_order").reset_index(drop=True)


def mpa_oh(inputs: Inputs, source_rows: np.ndarray) -> np.ndarray:
    from astropy.io import fits

    path = Path(inputs.benchmark_settings["inputs"]["mpa_jhu_oh"])
    expected = inputs.benchmark_settings["inputs"].get("mpa_jhu_oh_sha256")
    if expected and file_sha256(path).upper() != expected.upper():
        raise RuntimeError("MPA/JHU O/H table hash differs from the v4.2.2 record.")
    with fits.open(path, memmap=False) as hdul:
        values = np.asarray(hdul[1].data["MEDIAN"][source_rows], float)
    values[values <= 0] = np.nan
    return values


def stratum_summary(group: pd.DataFrame) -> dict:
    valid = group[group.direct_valid]
    out = {
        "design": int(len(group)),
        "exact_valid": int(group.valid.astype(bool).sum()),
        "direct_valid": int(len(valid)),
        "direct_failures": sorted(int(o) for o in group.analysis_order[~group.direct_valid]),
        "ppc_at_floor": int(group.ppc_at_floor.sum()),
        "median_scaled_snr_4363": float(group.scaled_SN_OIII4363.median()),
        "median_oh12_boundary_mass": float(group.oh12_boundary_mass.median()),
        "max_oh12_boundary_mass": float(group.oh12_boundary_mass.max()),
    }
    for parameter in PARAMETERS:
        delta = valid[f"delta_{parameter}"]
        inside = valid[f"direct_inside_ionrad68_{parameter}"].astype(bool)
        out[parameter] = {
            "median_delta": float(delta.median()) if len(delta) else None,
            "mean_delta": float(delta.mean()) if len(delta) else None,
            "rmse": float(np.sqrt(np.mean(delta**2))) if len(delta) else None,
            "direct_inside_ionrad68": f"{int(inside.sum())}/{len(valid)} (of {len(group)} designed)",
            "median_ionrad_half_width68": float(valid[f"ionrad_{parameter}_half_width68"].median()) if len(valid) else None,
            "median_direct_half_width68": float(valid[f"direct_{parameter}_half_width68"].median()) if len(valid) else None,
        }
    out["oh12"]["offsets_gt_plus_0p2"] = sorted(int(o) for o in valid.analysis_order[valid.delta_oh12 > 0.2])
    out["oh12"]["offsets_lt_minus_0p2"] = sorted(int(o) for o in valid.analysis_order[valid.delta_oh12 < -0.2])
    return out


def comparator_summary(frame: pd.DataFrame) -> dict:
    valid = frame[frame.direct_valid]
    out = {}
    candidates = {
        "ionrad_q50": ("ionrad_oh12_q50", None),
        "pp04_n2": ("pp04_n2_oh12", "pp04_n2_in_domain"),
        "pp04_o3n2": ("pp04_o3n2_oh12", "pp04_o3n2_in_domain"),
        "mpa_jhu_cl01_t04": ("mpa_cl01_oh12_median", None),
    }
    domain = valid.pp04_n2_in_domain & valid.pp04_o3n2_in_domain & valid.mpa_cl01_oh12_median.notna()
    for label, subset in (("all_direct_valid", valid), ("common_valid_domain", valid[domain])):
        block = {"n": int(len(subset))}
        for name, (column, mask) in candidates.items():
            use = subset if mask is None or label == "common_valid_domain" else subset[subset[mask]]
            use = use[use[column].notna()]
            delta = use[column] - use.direct_oh12_q50
            block[name] = {
                "n": int(len(use)),
                "median_minus_direct": float(delta.median()),
                "rmse_vs_direct": float(np.sqrt(np.mean(delta**2))),
                "spearman_with_direct": float(stats.spearmanr(use[column], use.direct_oh12_q50).statistic),
            }
        out[label] = block
    return out


def audit(inputs: Inputs) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = case_table(inputs)
    root = inputs.root
    root.mkdir(parents=True, exist_ok=True)
    table_path = root / "auroral_case_audit_v424.csv"
    frame.to_csv(table_path, index=False)
    edges = [float(x) for x in inputs.settings["audit"]["snr_strata_edges"]]
    frame["snr_stratum"] = pd.cut(frame.scaled_SN_OIII4363, edges, right=False).astype(str)
    valid = frame[frame.direct_valid]
    summary = {
        "schema_version": 1,
        "scientific_role": inputs.settings["scientific_role"],
        "action": "stratified_audit_P0.2",
        "all_cases": stratum_summary(frame),
        "by_selection_cell": {cell: stratum_summary(group) for cell, group in frame.groupby("selection_cell")},
        "by_excitation_tertile": {cell: stratum_summary(group) for cell, group in frame.groupby("excitation_tertile")},
        "by_scaled_snr_4363": {cell: stratum_summary(group) for cell, group in frame.groupby("snr_stratum")},
        "nested_snr_subsets": {
            f"scaled_snr_ge_{threshold:g}": stratum_summary(frame[frame.scaled_SN_OIII4363 >= threshold])
            for threshold in edges[:-1]
        },
        "t2_sensitivity_oh12": {
            side: {
                "median_delta": float(valid[f"delta_oh12_t2_{side}1000K"].median()),
                "rmse": float(np.sqrt(np.mean(valid[f"delta_oh12_t2_{side}1000K"] ** 2))),
            }
            for side in ("minus", "plus")
        },
        "comparators_vs_direct_oh12": comparator_summary(frame),
        "named_cases": {
            "direct_failures": frame[~frame.direct_valid][
                [
                    "analysis_order",
                    "selection_cell",
                    "mc_valid_draws",
                    "scaled_SN_OIII4363",
                    "obs_OIII4363_over_OIII5007",
                    "obs_OIII4363_scaled_snr",
                    "ionrad_oh12_q50",
                    "ppc_p_value",
                    "ppc_line_max_abs_z",
                    "ppc_max_abs_z",
                ]
            ].to_dict(orient="records"),
            "large_oh12_offsets": frame[frame.large_positive_oh12_offset | frame.large_negative_oh12_offset][
                [
                    "analysis_order",
                    "selection_cell",
                    "scaled_SN_OIII4363",
                    "delta_oh12",
                    "z_oh12",
                    "ionrad_oh12_q50",
                    "direct_oh12_q50",
                    "direct_te_o3_q50",
                    "obs_OIII4363_over_OIII5007",
                    "ppc_z_OIII4363_Hb" if "ppc_z_OIII4363_Hb" in frame else "ppc_max_abs_z",
                    "ppc_p_value",
                ]
            ].to_dict(orient="records"),
            "negative_sii_error": frame[frame.negative_sii_error][
                [
                    "analysis_order",
                    "source_row",
                    "direct_valid",
                    "direct_ne_q50",
                    "delta_oh12",
                    "delta_logNO",
                    "obs_SII6717_error_nonpositive",
                    "obs_SII6731_error_nonpositive",
                ]
            ].to_dict(orient="records"),
        },
        "coverage": {
            "direct_valid_oh12_q50_range": [float(valid.direct_oh12_q50.min()), float(valid.direct_oh12_q50.max())],
            "ionrad_oh12_q50_range_all_72": [float(frame.ionrad_oh12_q50.min()), float(frame.ionrad_oh12_q50.max())],
            "direct_valid_fraction_above_8p4": float(np.mean(valid.direct_oh12_q50 >= 8.4)),
            "total_logMstar_median": float(frame.total_logMstar[frame.total_logMstar > 6].median()),
            "fraction_total_logMstar_gt_10": float(np.mean(frame.total_logMstar[frame.total_logMstar > 6] > 10.0)),
            "direct_valid_fraction_total_logMstar_gt_10": float(np.mean(valid.total_logMstar[valid.total_logMstar > 6] > 10.0)),
        },
        "artifacts": {"table": str(table_path).replace("\\", "/"), "figure": str(root / "auroral_residuals_v424.png").replace("\\", "/")},
        "interpretation_constraints": inputs.settings["interpretation_constraints"],
    }
    summary["table_sha256"] = file_sha256(table_path)
    summary["provenance_of_this_audit"] = {
        "settings_sha256": file_sha256(inputs.settings_path),
        "script_sha256": file_sha256(SCRIPT),
    }

    colors = {"e0": "#b2443b", "e1": "#d79b2d", "e2": "#3b6fb2"}
    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, x, label in (
        (axes[0, 0], "log_OIII5007_Hb", "log [O III] 5007 / Hb (excitation)"),
        (axes[0, 1], "scaled_SN_OIII4363", "scaled S/N of [O III] 4363"),
    ):
        for tertile, group in valid.groupby("excitation_tertile"):
            ax.errorbar(
                group[x],
                group.delta_oh12,
                yerr=np.sqrt(group.ionrad_oh12_half_width68**2 + group.direct_oh12_half_width68**2),
                fmt="o",
                ms=4,
                lw=0.6,
                color=colors[tertile],
                label=f"{tertile} direct-valid ({len(group)})",
            )
        failed = frame[~frame.direct_valid]
        y0 = -0.55
        ax.scatter(failed[x], np.full(len(failed), y0), marker="x", color="black", s=30, label=f"direct failure ({len(failed)}, no value)")
        for _, row in failed.iterrows():
            ax.annotate(str(int(row.analysis_order)), (row[x], y0), fontsize=6, xytext=(2, 3), textcoords="offset points")
        for _, row in valid[valid.delta_oh12.abs() > 0.2].iterrows():
            ax.annotate(str(int(row.analysis_order)), (row[x], row.delta_oh12), fontsize=6, xytext=(3, 0), textcoords="offset points")
        ax.axhline(0, color="black", lw=0.8)
        ax.axhspan(-0.2, 0.2, color="grey", alpha=0.12)
        ax.set_xlabel(label)
        ax.set_ylabel("IonRad - direct 12+log(O/H) [dex]")
        ax.set_ylim(-0.65, max(0.9, float(valid.delta_oh12.max()) + 0.1))
        if x == "scaled_SN_OIII4363":
            ax.set_xscale("log")
            ax.axvline(5.0, color="grey", lw=0.8, ls=":")
        ax.legend(fontsize=7, loc="upper right")
    ax = axes[1, 0]
    for tertile, group in valid.groupby("excitation_tertile"):
        ax.scatter(group.log_OIII5007_Hb, group.delta_logNO, s=14, color=colors[tertile], label=tertile)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("log [O III] 5007 / Hb")
    ax.set_ylabel("IonRad - direct log(N/O) [dex]")
    ax.legend(fontsize=7)
    ax = axes[1, 1]
    lim = [7.2, 9.1]
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.scatter(valid.direct_oh12_q50, valid.ionrad_oh12_q50, s=14, color="#b2443b", label="IonRad q50")
    domain = valid[valid.pp04_o3n2_in_domain]
    ax.scatter(domain.direct_oh12_q50, domain.pp04_o3n2_oh12, s=10, color="#d79b2d", marker="s", label="PP04 O3N2")
    domain = valid[valid.pp04_n2_in_domain]
    ax.scatter(domain.direct_oh12_q50, domain.pp04_n2_oh12, s=10, color="#2e8b57", marker="^", label="PP04 N2")
    ax.scatter(valid.direct_oh12_q50, valid.mpa_cl01_oh12_median, s=10, color="#3b6fb2", marker="D", label="MPA/JHU T04")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("direct-Te 12+log(O/H) (q50)")
    ax.set_ylabel("estimate")
    ax.legend(fontsize=7)
    ax.set_title("Direct-valid cases only (65); exploratory")
    figure.suptitle("v4.2.3 auroral panel audit (v4.2.4, read-only): all 72 cases shown, failures marked")
    figure.tight_layout()
    figure.savefig(root / "auroral_residuals_v424.png", dpi=150)
    plt.close(figure)
    atomic_json(summary, root / "auroral_audit_summary_v424.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("provenance", "audit"))
    parser.add_argument("--config", default="config/auroral_audit_v424.yaml")
    args = parser.parse_args()
    inputs = Inputs(Path(args.config))
    if args.action == "provenance":
        result = provenance(inputs)
        print(json.dumps({key: result[key] for key in ("findings", "all_checks_passed", "case_records", "identity", "overlap_with_reference_stage", "handoff_claim_checks", "recomputed_gates_match_recorded", "containment_gate_margins")}, indent=1))
        print(json.dumps(result["status_metadata"], indent=1))
    else:
        summary = audit(inputs)
        print(json.dumps({key: summary[key] for key in ("all_cases", "coverage", "comparators_vs_direct_oh12")}, indent=1, default=str))


if __name__ == "__main__":
    main()
