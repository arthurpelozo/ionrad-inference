"""Read-only v4.2.4 parity test of the frozen v4.2.3 direct-Te solvers (handoff P0.3).

Both implementations are imported unchanged.  Identical Monte Carlo draws (the
paired-array draws, which follow the scalar seeding) are fed to

* the paired-array path: ``solve_arrays`` twice around the case-B update, as in
  ``direct_te_validation_v423_vectorized.main``;
* the scalar path: ``solve_draw`` twice around the case-B update, as in the
  per-draw loop of ``direct_te_validation_v423.analyze_object``.

Draw-level differences are classified by the [S II] state of the draw.  Because
PyNeb makes every draw slow, a declared subset is compared (see the config); whole
objects re-derive recorded rows, the scalar loop is checked against analyze_object,
and the panel gates are recomputed under the scalar semantics.  Nothing under the
v4.2.3 roots is written.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyneb as pn
import yaml

from direct_te_validation_v423 import (
    OBSERVED_LINES,
    WAVELENGTHS,
    analyze_object,
    comparison_summary,
    load_panel,
    solve_draw,
)
from direct_te_validation_v423_vectorized import (
    build_result_frame,
    draw_flux_arrays,
    solve_arrays,
)
from inference_v3 import extinction_k
from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


SCRIPT = Path(__file__)
OUTPUTS = ("oh12", "logNO", "ebv", "te_o3", "te_o2", "ne")


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def make_atoms(base: dict) -> dict:
    k_values = extinction_k(np.asarray(list(WAVELENGTHS.values()), float), base)
    return {
        "O3": pn.Atom("O", 3),
        "O2": pn.Atom("O", 2),
        "N2": pn.Atom("N", 2),
        "S2": pn.Atom("S", 2),
        "H1": pn.RecAtom("H", 1),
        "k": dict(zip(WAVELENGTHS, k_values, strict=True)),
    }


def vectorized_pipeline(flux: dict, settings: dict, atoms: dict) -> tuple[dict, np.ndarray, dict]:
    """The in-memory body of the paired-array main (no writer)."""
    method = settings["method"]
    size = len(next(iter(flux.values())))
    initial = np.full(size, float(method["initial_case_b_Ha_to_Hb"]))
    first = solve_arrays(flux, initial, settings, atoms)
    intrinsic = initial.copy()
    first_valid = np.isfinite(first["te_o3"]) & np.isfinite(first["ne"])
    if bool(method["iterate_case_b_ratio_from_pyneb"]) and first_valid.any():
        ha = atoms["H1"].getEmissivity(
            tem=first["te_o3"][first_valid], den=first["ne"][first_valid], label="3_2", product=False
        )
        hb = atoms["H1"].getEmissivity(
            tem=first["te_o3"][first_valid], den=first["ne"][first_valid], label="4_2", product=False
        )
        candidate = np.asarray(ha / hb, dtype=float)
        acceptable = np.isfinite(candidate) & (candidate >= 2.6) & (candidate <= 3.2)
        intrinsic[np.flatnonzero(first_valid)[acceptable]] = candidate[acceptable]
    solved = solve_arrays(flux, intrinsic, settings, atoms)
    return first, intrinsic, solved


def scalar_loop(draw: dict, settings: dict, base: dict, atoms: dict) -> tuple[dict | None, str]:
    """The per-draw body of the scalar analyze_object, fed with a given draw."""
    method = settings["method"]
    initial = float(method["initial_case_b_Ha_to_Hb"])
    solved = solve_draw(draw, initial, base, settings, atoms)
    if solved is None:
        return None, "first_solve_failed"
    intrinsic = initial
    if bool(method["iterate_case_b_ratio_from_pyneb"]):
        ha = atoms["H1"].getEmissivity(tem=solved["te_o3"], den=solved["ne"], label="3_2")
        hb = atoms["H1"].getEmissivity(tem=solved["te_o3"], den=solved["ne"], label="4_2")
        candidate = float(ha / hb)
        if np.isfinite(candidate) and 2.6 <= candidate <= 3.2:
            intrinsic = candidate
            solved = solve_draw(draw, intrinsic, base, settings, atoms)
            if solved is None:
                return None, "second_solve_failed"
    solved = dict(solved)
    solved["intrinsic"] = intrinsic
    return solved, "valid"


def sulphur_state(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    nan = ~np.isfinite(s1) | ~np.isfinite(s2)
    both_positive = ~nan & (s1 > 0) & (s2 > 0)
    both_nonpositive = ~nan & (s1 <= 0) & (s2 <= 0)
    return np.select(
        [nan, both_positive, both_nonpositive],
        ["missing_error_flag", "both_positive", "both_nonpositive"],
        "one_nonpositive",
    )


def density_trace(flux: dict, solved: dict, settings: dict, atoms: dict) -> dict:
    """First ([S II] at 10^4 K) and temperature-corrected density inversions of the final pass."""
    method = settings["method"]
    ne_low, ne_high = map(float, method["allowed_density_cm3"])
    k = atoms["k"]
    size = len(solved["oh12"])
    first = np.full(size, np.nan)
    second = np.full(size, np.nan)
    ratio = np.full(size, np.nan)
    valid = np.isfinite(solved["oh12"])
    raw = flux["SII6717"] / flux["SII6731"]
    use = valid & np.isfinite(raw) & (raw > 0)
    if use.any():
        ebv = solved["ebv"][use]
        ratio[use] = raw[use] * 10.0 ** (0.4 * ebv * (k["SII6717"] - k["SII6731"]))
        first[use] = np.asarray(
            atoms["S2"].getTemDen(ratio[use], tem=10000.0, to_eval="L(6716)/L(6731)"), float
        ).reshape(-1)
        second[use] = np.asarray(
            atoms["S2"].getTemDen(ratio[use], tem=solved["te_o3"][use], to_eval="L(6716)/L(6731)"), float
        ).reshape(-1)
    first_ok = np.isfinite(first) & (first >= ne_low) & (first <= ne_high)
    second_ok = np.isfinite(second) & (second >= ne_low) & (second <= ne_high)
    return {
        "sii_ratio_dereddened": ratio,
        "ne_first_inversion": first,
        "ne_temperature_corrected": second,
        "first_inversion_ok": first_ok,
        "update_ok": second_ok,
        "retained_first_after_failed_update": use & first_ok & ~second_ok,
    }




def object_draws(position: int, draws: int) -> np.ndarray:
    return np.arange(position * draws, (position + 1) * draws)


def worker(settings_path: str, task: dict) -> dict:
    config = load_yaml(settings_path)
    settings = load_yaml(config["direct_settings"])
    panel, base, _ = load_panel(settings)
    atoms = make_atoms(base)
    flux = draw_flux_arrays(panel, base, settings)
    started = time.perf_counter()
    indices = np.asarray(task["indices"], int)
    sub = {line: flux[line][indices] for line in OBSERVED_LINES}
    first, intrinsic, solved = vectorized_pipeline(sub, settings, atoms)
    trace = density_trace(sub, solved, settings, atoms)
    vector_seconds = time.perf_counter() - started
    scalar = {name: np.full(len(indices), np.nan) for name in (*OUTPUTS, "intrinsic", "t2_minus", "t2_plus")}
    reasons = []
    for position, index in enumerate(indices):
        sample = {line: float(flux[line][index]) for line in OBSERVED_LINES}
        result, reason = scalar_loop(sample, settings, base, atoms)
        reasons.append(reason)
        if result is None:
            continue
        for name in OUTPUTS:
            scalar[name][position] = result[name]
        scalar["intrinsic"][position] = result["intrinsic"]
        scalar["t2_minus"][position] = result["low_zone_sensitivity"][-1000.0]
        scalar["t2_plus"][position] = result["low_zone_sensitivity"][1000.0]
    scalar_seconds = time.perf_counter() - started - vector_seconds

    # analyze_object itself, with a short Monte Carlo, against the replicated loop on the same draws
    checks = []
    short = json.loads(json.dumps(settings))
    short["method"]["monte_carlo_draws"] = int(config["subset"]["analyze_object_check"]["monte_carlo_draws"])
    for order in task["analyze_orders"]:
        position = int(np.flatnonzero(panel.analysis_order.to_numpy() == order)[0])
        one = panel.iloc[[position]].reset_index(drop=True)
        seed = int(short["method"]["seed"])  # a one-row panel draws with seed + 0
        check = {"analysis_order": int(order)}
        try:
            reference = analyze_object(one.iloc[0], base, short, seed, atoms)
            check["analyze_object_ran"] = True
        except Exception as error:
            check["analyze_object_ran"] = False
            check["error"] = f"{type(error).__name__}: {error}"
            checks.append(check)
            continue
        draws16 = draw_flux_arrays(one, base, short)
        values = {name: [] for name in OUTPUTS}
        for j in range(int(short["method"]["monte_carlo_draws"])):
            result, _ = scalar_loop({line: float(draws16[line][j]) for line in OBSERVED_LINES}, short, base, atoms)
            if result is not None:
                for name in OUTPUTS:
                    values[name].append(result[name])
        check["valid_draws_analyze_object"] = int(reference["mc_valid_draws"])
        check["valid_draws_replicated_loop"] = len(values["oh12"])
        check["valid_draws_equal"] = check["valid_draws_analyze_object"] == check["valid_draws_replicated_loop"]
        if values["oh12"]:
            check["quantiles_equal"] = bool(
                all(
                    np.allclose(
                        np.quantile(values[name], [0.16, 0.50, 0.84]),
                        [reference[f"direct_{name}_q16"], reference[f"direct_{name}_q50"], reference[f"direct_{name}_q84"]],
                        rtol=1e-12,
                        atol=0.0,
                    )
                    for name in OUTPUTS
                )
            )
        checks.append(check)
    return {
        "indices": indices.tolist(),
        "vector": {
            "first_pass_valid": np.isfinite(first["oh12"]).tolist(),
            **{name: solved[name].tolist() for name in OUTPUTS},
            "intrinsic": intrinsic.tolist(),
            "t2_minus": solved["low_zone_sensitivity"][-1000.0].tolist(),
            "t2_plus": solved["low_zone_sensitivity"][1000.0].tolist(),
            "density_first_inversion_ok": trace["first_inversion_ok"].tolist(),
            "density_update_ok": trace["update_ok"].tolist(),
            "retained_first_after_failed_update": trace["retained_first_after_failed_update"].tolist(),
            "ne_first_inversion": trace["ne_first_inversion"].tolist(),
        },
        "scalar": {name: values.tolist() for name, values in scalar.items()},
        "reasons": reasons,
        "analyze_object_checks": checks,
        "vector_seconds": vector_seconds,
        "scalar_seconds": scalar_seconds,
    }


def compare(a: np.ndarray, b: np.ndarray, both: np.ndarray, relative: bool = False) -> float:
    if not both.any():
        return 0.0
    difference = np.abs(a[both] - b[both])
    if relative:
        difference = difference / np.maximum(np.abs(b[both]), 1e-300)
    return float(np.max(difference))


def gates_for(frame: pd.DataFrame, settings: dict) -> tuple[dict, dict]:
    seed = int(settings["method"]["seed"])
    frame = frame.copy()
    frame["direct_valid"] = frame.direct_valid.astype(bool)
    comparisons = {
        parameter: comparison_summary(frame, parameter, settings, seed + offset)
        for parameter, offset in (("oh12", 1000), ("logNO", 2000), ("ebv", 3000))
    }
    thresholds = settings["decision_thresholds"]
    gates = {
        "minimum_direct_valid_cases": int(frame.direct_valid.sum()) >= int(thresholds["minimum_direct_valid_cases"]),
        "oh12_median_bias": abs(comparisons["oh12"]["ionrad_minus_direct_median"]) <= float(thresholds["maximum_absolute_median_bias_dex"]["oh12"]),
        "logNO_median_bias": abs(comparisons["logNO"]["ionrad_minus_direct_median"]) <= float(thresholds["maximum_absolute_median_bias_dex"]["logNO"]),
        "oh12_interval_overlap": comparisons["oh12"]["direct_q50_inside_ionrad_68_fraction"] >= float(thresholds["minimum_direct_q50_inside_ionrad_68_fraction"]),
        "logNO_interval_overlap": comparisons["logNO"]["direct_q50_inside_ionrad_68_fraction"] >= float(thresholds["minimum_direct_q50_inside_ionrad_68_fraction"]),
        "ebv_median_bias": abs(comparisons["ebv"]["ionrad_minus_direct_median"]) <= float(thresholds["maximum_absolute_balmer_minus_ionrad_ebv_median_mag"]),
    }
    return comparisons, gates


def run(settings_path: Path) -> dict:
    config = load_yaml(settings_path)
    tolerances = config["tolerances"]
    subset = config["subset"]
    settings = load_yaml(config["direct_settings"])
    panel, base, checks = load_panel(settings)
    draws = int(settings["method"]["monte_carlo_draws"])
    flux = draw_flux_arrays(panel, base, settings)
    state = sulphur_state(flux["SII6717"], flux["SII6731"])
    orders = panel.analysis_order.astype(int).to_numpy()
    position_of = {int(order): position for position, order in enumerate(orders)}

    # Declared subset
    full = [int(o) for o in subset["full_objects_analysis_order"]]
    full_indices = {order: object_draws(position_of[order], draws) for order in full}
    first_k = int(subset["first_draws_per_object"])
    sampled = [
        position * draws + j
        for position, order in enumerate(orders)
        if int(order) not in full
        for j in range(first_k)
    ]
    if subset.get("include_all_draws_with_both_sulphur_nonpositive"):
        sampled += [int(i) for i in np.flatnonzero(state == "both_nonpositive") if int(orders[i // draws]) not in full]
    sampled = sorted(set(sampled))
    workers = int(config["execution"]["workers"])
    tasks = [{"indices": [], "analyze_orders": []} for _ in range(workers)]
    # Whole objects go to the least-loaded worker first (an object whose [S II] is missing is cheap
    # in the scalar path), then the sampled draws are spread evenly.
    def cost(order: int) -> float:
        missing_sulphur = (state[full_indices[order]] == "missing_error_flag").all()
        return draws * (0.29 + (0.0 if missing_sulphur else 0.55))

    load = [0.0] * workers
    for order in sorted(full, key=cost, reverse=True):
        target = int(np.argmin(load))
        tasks[target]["indices"] += list(full_indices[order])
        load[target] += cost(order)
    for offset, index in enumerate(sampled):
        tasks[offset % workers]["indices"].append(index)
    analyze_orders = [int(o) for o in subset["analyze_object_check"]["objects_analysis_order"]]
    for offset, order in enumerate(analyze_orders):
        tasks[offset % workers]["analyze_orders"].append(order)

    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as executor:
        results = list(executor.map(worker, [str(settings_path)] * workers, tasks))
    elapsed = time.perf_counter() - started

    computed = np.concatenate([np.asarray(r["indices"], int) for r in results])
    vector = {key: np.concatenate([np.asarray(r["vector"][key], float if key not in {"first_pass_valid", "density_first_inversion_ok", "density_update_ok", "retained_first_after_failed_update"} else bool) for r in results]) for key in results[0]["vector"]}
    scalar = {key: np.concatenate([np.asarray(r["scalar"][key], float) for r in results]) for key in results[0]["scalar"]}
    reasons = np.concatenate([np.asarray(r["reasons"], object) for r in results])
    analyze_checks = [c for r in results for c in r["analyze_object_checks"]]
    sort = np.argsort(computed)
    computed = computed[sort]
    vector = {key: value[sort] for key, value in vector.items()}
    scalar = {key: value[sort] for key, value in scalar.items()}
    reasons = reasons[sort]

    frame = pd.DataFrame(
        {
            "analysis_order": orders[computed // draws],
            "draw": computed % draws,
            "global_index": computed,
            "in_full_object": np.isin(orders[computed // draws], full),
            "sulphur_state": state[computed],
            "vector_first_pass_valid": vector["first_pass_valid"],
            "vector_valid": np.isfinite(vector["oh12"]),
            "scalar_valid": np.isfinite(scalar["oh12"]),
            "scalar_reason": reasons,
            "density_first_inversion_ok": vector["density_first_inversion_ok"],
            "density_update_ok": vector["density_update_ok"],
            "retained_first_inversion_after_failed_update": vector["retained_first_after_failed_update"],
            **{f"vector_{name}": vector[name] for name in (*OUTPUTS, "intrinsic")},
            **{f"scalar_{name}": scalar[name] for name in (*OUTPUTS, "intrinsic")},
        }
    )
    root = Path(config["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    draws_path = root / "direct_parity_draws_v424.csv.gz"
    frame.to_csv(draws_path, index=False)

    vector_valid = frame.vector_valid.to_numpy()
    scalar_valid = frame.scalar_valid.to_numpy()
    both = vector_valid & scalar_valid
    positive = frame.sulphur_state.to_numpy() == "both_positive"
    mismatch = vector_valid != scalar_valid
    differences = {
        "oh12_dex": compare(vector["oh12"], scalar["oh12"], both),
        "logNO_dex": compare(vector["logNO"], scalar["logNO"], both),
        "ebv_mag": compare(vector["ebv"], scalar["ebv"], both),
        "te_o3_K": compare(vector["te_o3"], scalar["te_o3"], both),
        "te_o2_K": compare(vector["te_o2"], scalar["te_o2"], both),
        "ne_relative": compare(vector["ne"], scalar["ne"], both, relative=True),
        "case_b_relative": compare(vector["intrinsic"], scalar["intrinsic"], both, relative=True),
        "t2_minus_dex": compare(vector["t2_minus"], scalar["t2_minus"], both & np.isfinite(scalar["t2_minus"])),
        "t2_plus_dex": compare(vector["t2_plus"], scalar["t2_plus"], both & np.isfinite(scalar["t2_plus"])),
    }
    within = {
        "oh12": differences["oh12_dex"] <= float(tolerances["oh12_dex"]),
        "logNO": differences["logNO_dex"] <= float(tolerances["logNO_dex"]),
        "ebv": differences["ebv_mag"] <= float(tolerances["ebv_mag"]),
        "temperature": max(differences["te_o3_K"], differences["te_o2_K"]) <= float(tolerances["temperature_K"]),
        "density": differences["ne_relative"] <= float(tolerances["density_relative"]),
        "case_b": differences["case_b_relative"] <= float(tolerances["case_b_ratio_relative"]),
        "low_zone_sensitivity": max(differences["t2_minus_dex"], differences["t2_plus_dex"]) <= float(tolerances["low_zone_sensitivity_dex"]),
        "validity_when_both_sulphur_positive": int((mismatch & positive).sum())
        <= int(tolerances["validity_mask_mismatches_allowed_when_both_sulphur_draws_positive"]),
    }
    by_state = (
        frame.assign(mismatch=mismatch)
        .groupby("sulphur_state")
        .agg(draws=("mismatch", "size"), validity_mismatches=("mismatch", "sum"), vector_valid=("vector_valid", "sum"), scalar_valid=("scalar_valid", "sum"))
        .astype(int)
        .to_dict(orient="index")
    )

    # Re-derive recorded rows for the whole objects
    recorded = pd.read_csv(config["recorded_table"]).set_index("analysis_order")
    reproduction = {}
    scalar_rows = {}
    for order in full:
        rows = frame[frame.analysis_order == order].sort_values("draw")
        if len(rows) != draws:
            raise RuntimeError(f"Object {order} was not fully computed.")
        one = panel.iloc[[position_of[order]]].reset_index(drop=True)
        solved = {name: rows[f"vector_{name}"].to_numpy(float) for name in OUTPUTS}
        mask = np.isin(computed, full_indices[order])
        solved["low_zone_sensitivity"] = {-1000.0: vector["t2_minus"][mask], 1000.0: vector["t2_plus"][mask]}
        rederived = build_result_frame(one, solved, rows.vector_intrinsic.to_numpy(float), settings).iloc[0]
        target = recorded.loc[order]
        worst = 0.0
        mismatched = []
        for column in rederived.index:
            if column in ("analysis_order", "selection_cell") or column not in target.index:
                continue
            a, b = target[column], rederived[column]
            if isinstance(a, (bool, np.bool_)) or column == "direct_valid":
                if bool(a) != bool(b):
                    mismatched.append(column)
                continue
            a, b = float(a), float(b)
            if np.isnan(a) and np.isnan(b):
                continue
            if np.isnan(a) != np.isnan(b):
                mismatched.append(column)
                continue
            worst = max(worst, abs(a - b) / max(1.0, abs(a)))
        reproduction[order] = {
            "worst_relative_difference": worst,
            "mismatched_columns": mismatched,
            "reproduced": worst <= float(tolerances["recorded_table_reproduction_relative"]) and not mismatched,
        }
        scalar_solved = {name: rows[f"scalar_{name}"].to_numpy(float) for name in OUTPUTS}
        scalar_solved["low_zone_sensitivity"] = {-1000.0: scalar["t2_minus"][mask], 1000.0: scalar["t2_plus"][mask]}
        intrinsic = np.where(
            rows.scalar_valid.to_numpy(bool),
            rows.scalar_intrinsic.to_numpy(float),
            float(settings["method"]["initial_case_b_Ha_to_Hb"]),
        )
        scalar_rows[order] = build_result_frame(one, scalar_solved, intrinsic, settings).iloc[0]

    # Panel outcome under the scalar semantics, rule declared in the config
    alternative = pd.read_csv(config["recorded_table"])
    direct_columns = [c for c in alternative.columns if c.startswith("direct_") and c != "direct_valid"] + [c for c in alternative.columns if c.startswith("case_b_")]
    for order, row in scalar_rows.items():
        index = alternative.index[alternative.analysis_order == order][0]
        for column in alternative.columns:
            if column in row.index:
                alternative.loc[index, column] = row[column]
            elif column in direct_columns:
                alternative.loc[index, column] = np.nan
    missing = sorted(
        int(o) for o in orders
        if (state[object_draws(position_of[int(o)], draws)] == "missing_error_flag").all() and int(o) not in full
    )
    for order in missing:
        index = alternative.index[alternative.analysis_order == order][0]
        alternative.loc[index, "mc_valid_draws"] = 0
        alternative.loc[index, "mc_valid_fraction"] = 0.0
        alternative.loc[index, "direct_valid"] = False
        alternative.loc[index, direct_columns] = np.nan
    approximated = sorted(
        int(o) for o in orders
        if int(o) not in full and int(o) not in missing
        and (state[object_draws(position_of[int(o)], draws)] != "both_positive").any()
        and bool(recorded.loc[int(o), "direct_valid"])
    )
    alternative.to_csv(root / "direct_te_scalar_semantics_v424.csv", index=False)
    recorded_frame = pd.read_csv(config["recorded_table"])
    vector_comparisons, vector_gates = gates_for(recorded_frame, settings)
    scalar_comparisons, scalar_gates = gates_for(alternative, settings)
    changed = recorded_frame[["analysis_order", "direct_valid", "mc_valid_draws"]].merge(
        alternative[["analysis_order", "direct_valid", "mc_valid_draws"]], on="analysis_order", suffixes=("_recorded", "_scalar")
    )
    changed = changed[(changed.direct_valid_recorded.astype(bool) != changed.direct_valid_scalar.astype(bool)) | (changed.mc_valid_draws_recorded != changed.mc_valid_draws_scalar)]

    summary = {
        "schema_version": 1,
        "scientific_role": config["scientific_role"],
        "prerequisite_checks": checks,
        "design": {
            "draws_compared": int(len(frame)),
            "of_recorded_draws": int(len(panel) * draws),
            "full_objects": full,
            "first_draws_per_object": first_k,
            "seconds_wall": elapsed,
            "vector_seconds_by_worker": [r["vector_seconds"] for r in results],
            "scalar_seconds_by_worker": [r["scalar_seconds"] for r in results],
        },
        "sulphur_states_in_recorded_draws": pd.Series(state).value_counts().to_dict(),
        "sulphur_states_by_object": {
            int(o): pd.Series(state[object_draws(position_of[int(o)], draws)]).value_counts().to_dict()
            for o in orders
            if (state[object_draws(position_of[int(o)], draws)] != "both_positive").any()
        },
        "tolerances": tolerances,
        "maximum_differences_on_draws_valid_in_both": differences,
        "within_tolerance": within,
        "parity_of_equations_passed": bool(all(within.values())),
        "validity_mismatches_by_sulphur_state": by_state,
        "scalar_reasons": pd.Series(reasons).value_counts().to_dict(),
        "both_nonpositive_sulphur_draws": int((state == "both_nonpositive").sum()),
        "retained_first_density_inversion_after_failed_update": {
            "draws": int(frame.retained_first_inversion_after_failed_update.sum()),
            "objects": sorted(int(o) for o in frame.analysis_order[frame.retained_first_inversion_after_failed_update].unique()),
        },
        "case_b_second_solve_failures": {
            "scalar_draws": int((reasons == "second_solve_failed").sum()),
            "vector_draws": int((frame.vector_first_pass_valid & ~frame.vector_valid).sum()),
            "vector_draws_with_both_sulphur_positive": int((frame.vector_first_pass_valid & ~frame.vector_valid & positive).sum()),
        },
        "analyze_object_checks": analyze_checks,
        "recorded_rows_reproduced": reproduction,
        "object_level_scalar_semantics": {
            "direct_valid_recorded": int(recorded_frame.direct_valid.astype(bool).sum()),
            "direct_valid_scalar": int(alternative.direct_valid.astype(bool).sum()),
            "changed_objects": changed.to_dict(orient="records"),
            "objects_without_scalar_value_by_rule": missing,
            "objects_kept_with_stated_approximation": approximated,
            "gates_recorded": vector_gates,
            "gates_scalar": scalar_gates,
            "comparisons_recorded": vector_comparisons,
            "comparisons_scalar": scalar_comparisons,
        },
        "artifacts": {
            "draws": str(draws_path).replace("\\", "/"),
            "scalar_semantics_table": str(root / "direct_te_scalar_semantics_v424.csv").replace("\\", "/"),
        },
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "script_sha256": file_sha256(SCRIPT),
            "scalar_reference_sha256": file_sha256(Path("src/direct_te_validation_v423.py")),
            "vectorized_sha256": file_sha256(Path("src/direct_te_validation_v423_vectorized.py")),
            "direct_settings_sha256": file_sha256(Path(config["direct_settings"])),
            "pyneb_version": pn.__version__,
        },
    }
    summary["draws_sha256"] = file_sha256(draws_path)
    clean = json.loads(json.dumps(summary, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
    atomic_json(clean, root / "direct_parity_summary_v424.json")
    return clean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/direct_te_parity_v424.yaml")
    args = parser.parse_args()
    summary = run(Path(args.config))
    keys = (
        "design",
        "sulphur_states_by_object",
        "maximum_differences_on_draws_valid_in_both",
        "within_tolerance",
        "parity_of_equations_passed",
        "validity_mismatches_by_sulphur_state",
        "scalar_reasons",
        "retained_first_density_inversion_after_failed_update",
        "case_b_second_solve_failures",
        "analyze_object_checks",
        "recorded_rows_reproduced",
    )
    print(json.dumps({key: summary[key] for key in keys}, indent=1))
    level = summary["object_level_scalar_semantics"]
    print(json.dumps({key: level[key] for key in ("direct_valid_recorded", "direct_valid_scalar", "changed_objects", "objects_without_scalar_value_by_rule", "objects_kept_with_stated_approximation", "gates_recorded", "gates_scalar")}, indent=1))


if __name__ == "__main__":
    main()
