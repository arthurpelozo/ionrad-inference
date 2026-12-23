"""Matched comparison of IonRad with HII-CHI-mistry (exploratory, v4.2.4).

HII-CHI-mistry (HCm; Pérez-Montero 2014, MNRAS 441, 2663) fits reddening-corrected
line ratios to photoionization grids and derives N/O from the lines.  This script
feeds it the exact observations that IonRad fitted for the v4.1.0 probability panel
and the v4.2.3 auroral panel, so a difference between the two methods comes from the
models and their assumptions, not from different fluxes or errors.

Actions:
  inputs        reddening-corrected HCm input rows (rev2: [S II] entered as the sum HCm reads)
  prepare       one working folder per task, the HCm input files, the R2 full-grid template, the plan
  run           runs the prepared tasks of one stage (pilot or full) with at most three HCm processes
  pilot-report  runtime per galaxy from the pilot logs and the projected time of the full stage
  compare       the statistics and reading rules fixed in config/hcm_comparison_v424.yaml

It reads frozen products only and writes under its own output root.  HCm itself runs
unchanged through src/hcm_wrapper_v424.py.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from provenance_v3 import file_sha256
from screen_observation_model_v405 import atomic_json


SCRIPT = Path(__file__)
WRAPPER = SCRIPT.with_name("hcm_wrapper_v424.py")
HB = "Hb"
HA = "Ha_Hb"
SII_PAIR = ("SII_6717", "SII_6731")
SII_SUM = "SII_6725"
INPUT_NAME = "hcm_input.dat"
# HCm names its output os.path.splitext(input)[0] + "_hcm-output.dat" (HCm_v6.3.py line 3855).
OUTPUT_NAME = "hcm_input_hcm-output.dat"
STAGE_DIRS = {"pilot": "pilot", "full": "runs"}
PLAN_NAME = "hcm_plan_v424.json"
# The constraint-file header HCm checks a user file against (Constraints/template_OH.dat).
TEMPLATE_HEADER = "12+log(O/H)\tlog(U)_min\tlog(U)_max\tlog(N/O)_min\tlog(N/O)_max"
# The nine result labels HCm writes after the echoed input columns (HCm_v6.3.py line 3873).
RESULT_LABELS = {
    "i": "grid",
    "O/H": "oh12",
    "eO/H": "eoh12",
    "S/H": "sh12",
    "eS/H": "esh12",
    "N/O": "logNO",
    "eN/O": "elogNO",
    "logU*": "logU",
    "elogU*": "elogU",
}
FAILED_VALUE = 9999.0
NO_NITROGEN = -10.0
# HCm's per-galaxy progress line: percent, '%', ID, grid index, results (HCm_v6.3.py line 3835).
PROGRESS = re.compile(r"^\s*\d+(?:\.\d+)? % ([PA]\d{4}) ([123]) ")
LOOP_START = "(%)   ID    Grid"


def load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def deredden_lines(
    flux: dict[str, float],
    sigma: dict[str, float],
    k: dict[str, float],
    lines: dict[str, str],
    intrinsic_ha_hb: float,
    ebv_bounds: tuple[float, float],
    minimum_snr: float,
) -> dict:
    """Correct the HCm lines for attenuation with the Balmer decrement.

    With D = F_Ha/F_Hb and E = 2.5/(k_Hb - k_Ha) log10(D/D0), the corrected ratio is
    R_X = (F_X/F_Hb) (D/D0)^a_X with a_X = (k_X - k_Hb)/(k_Hb - k_Ha), so to first
    order with independent fluxes
    sigma(ln R_X)^2 = (s_X/F_X)^2 + a_X^2 (s_Ha/F_Ha)^2 + (1 + a_X)^2 (s_Hb/F_Hb)^2.
    When E is clipped at a bound, R_X no longer depends on F_Ha and the a_X terms drop.
    A line enters HCm only when F > 0 and F/s >= minimum_snr; HCm reads 0 as missing.
    """
    if flux[HB] <= 0 or sigma[HB] <= 0:
        raise ValueError("Hbeta must be positive with a positive error.")
    out: dict = {"status": "ok"}
    if HA not in flux or not flux[HA] > 0:
        out["status"] = "no_usable_halpha"
        for label in lines:
            out[label] = 0.0
            out[f"e{label}"] = 0.0
            out[f"{label}_reason"] = "no_usable_halpha"
        return out
    lower, upper = (float(ebv_bounds[0]), float(ebv_bounds[1]))
    k_ha, k_hb = k[HA], k[HB]
    if not k_hb > k_ha:
        raise ValueError("The attenuation curve must be steeper at Hbeta than at Halpha.")
    decrement = flux[HA] / flux[HB]
    ebv_raw = 2.5 / (k_hb - k_ha) * np.log10(decrement / intrinsic_ha_hb)
    ebv = float(np.clip(ebv_raw, lower, upper))
    clipped = bool(ebv != ebv_raw)
    out.update(
        {
            "Ha_Hb_observed": float(decrement),
            "ebv_raw": float(ebv_raw),
            "ebv": ebv,
            "ebv_clipped_low": bool(ebv_raw < lower),
            "ebv_clipped_high": bool(ebv_raw > upper),
        }
    )
    hb_rel2 = (sigma[HB] / flux[HB]) ** 2
    ha_rel2 = (sigma[HA] / flux[HA]) ** 2
    for label, target in lines.items():
        out[f"{label}_target"] = target
        if target not in flux:
            out[label], out[f"e{label}"] = 0.0, 0.0
            out[f"{label}_snr"] = np.nan
            out[f"{label}_reason"] = "not_in_ionrad_fit"
            continue
        value, error = float(flux[target]), float(sigma[target])
        if not error > 0:
            raise ValueError(f"{target} has a non-positive IonRad error.")
        snr = value / error
        a = (k[target] - k_hb) / (k_hb - k_ha)
        out[f"{label}_snr"] = float(snr)
        out[f"{label}_a"] = float(a)
        if not (value > 0 and snr >= minimum_snr):
            out[label], out[f"e{label}"] = 0.0, 0.0
            out[f"{label}_reason"] = "below_snr_or_nonpositive"
            continue
        ratio = value / flux[HB] * 10.0 ** (0.4 * ebv * (k[target] - k_hb))
        variance_ln = (error / value) ** 2 + (
            hb_rel2 if clipped else a**2 * ha_rel2 + (1.0 + a) ** 2 * hb_rel2
        )
        out[label] = float(ratio)
        out[f"e{label}"] = float(ratio * np.sqrt(variance_ln))
        out[f"{label}_reason"] = "entered"
    if all(label in lines for label in SII_PAIR):
        entered = [out[f"{label}_reason"] == "entered" for label in SII_PAIR]
        if any(entered) and not all(entered):
            for label, was_entered in zip(SII_PAIR, entered):
                if was_entered:
                    out[label], out[f"e{label}"] = 0.0, 0.0
                    out[f"{label}_reason"] = "sii_pair_incomplete"
    return out


def deredden_sii_sum(
    flux: dict[str, float],
    sigma: dict[str, float],
    corrected: dict,
    pair_targets: tuple[str, str],
) -> dict:
    """Corrected [S II] 6717+6731 sum relative to Hbeta, the SII_6725 that HCm reads.

    The two lines share Hbeta and the Balmer-decrement attenuation, so their corrected
    errors are correlated through those terms and cannot be added in quadrature or
    linearly. To first order, with S = R_6717 + R_6731,
    var(S) = sum_i (R_i s_i/F_i)^2 + (sum_i a_i R_i)^2 (s_Ha/F_Ha)^2
             + (sum_i (1 + a_i) R_i)^2 (s_Hb/F_Hb)^2,
    and with E(B-V) clipped at a bound the a_i terms vanish.  The sum enters only when
    both lines entered on their own, so it inherits the signal-to-noise rule of each line.
    """
    if corrected["status"] != "ok":
        return {SII_SUM: 0.0, f"e{SII_SUM}": 0.0, f"{SII_SUM}_reason": corrected["status"]}
    if not all(corrected[f"{label}_reason"] == "entered" for label in SII_PAIR):
        return {SII_SUM: 0.0, f"e{SII_SUM}": 0.0, f"{SII_SUM}_reason": "pair_not_entered"}
    ratios = np.array([corrected[label] for label in SII_PAIR], dtype=float)
    relative = np.array([sigma[target] / flux[target] for target in pair_targets], dtype=float)
    a = np.array([corrected[f"{label}_a"] for label in SII_PAIR], dtype=float)
    hb_relative = sigma[HB] / flux[HB]
    own = float(np.sum((ratios * relative) ** 2))
    if corrected["ebv_clipped_low"] or corrected["ebv_clipped_high"]:
        variance = own + (ratios.sum() * hb_relative) ** 2
    else:
        ha_relative = sigma[HA] / flux[HA]
        variance = own + (np.sum(a * ratios) * ha_relative) ** 2 + (np.sum((1.0 + a) * ratios) * hb_relative) ** 2
    return {SII_SUM: float(ratios.sum()), f"e{SII_SUM}": float(np.sqrt(variance)), f"{SII_SUM}_reason": "entered"}


class Panels:
    """The 900 + 72 cases, with the same observation code path that IonRad fitted."""

    def __init__(self, settings: dict):
        from inference_v3 import load_artifacts
        from run_reference_stage1000_v410 import load_context
        from screen_observation_model_v40 import required_columns

        panels = settings["panels"]
        (
            reference,
            base_path,
            base,
            self.config,
            amendment406,
            _sigma,
            _scope,
            rows,
            self.checks,
            _provenance,
        ) = load_context(Path(panels["reference_settings"]))
        failed = sorted(name for name, passed in self.checks.items() if passed is not True)
        if failed:
            raise RuntimeError(f"Reference context checks failed: {failed}")
        auroral = load_yaml(panels["auroral_settings"])
        if auroral.get("candidate") != reference.get("candidate"):
            raise RuntimeError("Auroral and reference candidates differ.")
        probability = rows[rows.panel == "probability_sample"].sort_values("analysis_order")
        design = pd.read_csv(panels["auroral_design_rows"]).sort_values("analysis_order")
        self.cases = [
            ("probability", int(r.analysis_order), int(r.row_index), int(r.source_row))
            for r in probability.itertuples(index=False)
        ] + [
            ("auroral", int(r.analysis_order), int(r.row_index), int(r.source_row))
            for r in design.itertuples(index=False)
        ]
        counts = pd.Series([case[0] for case in self.cases]).value_counts().to_dict()
        if counts != {"probability": 900, "auroral": 72}:
            raise RuntimeError(f"Unexpected panel sizes: {counts}")
        self.artifacts = load_artifacts(self.config, base_path)
        self.observation_path = Path(amendment406["observation_table"]["output"])
        self.observations = pd.read_csv(
            self.observation_path,
            usecols=required_columns(list(base["emulator"]["targets"])),
        )
        self.stage_rows_path = Path(load_yaml(panels["reference_settings"])["stage_rows"])

    def observation(self, row_index: int, source_row: int):
        from inference_v40 import build_flux_observation_v40

        observed = self.observations.iloc[row_index]
        if int(observed.source_row) != source_row:
            raise RuntimeError("Observation/source-row identity mismatch.")
        return build_flux_observation_v40(
            observed, self.artifacts, int(self.config["inference"]["minimum_usable_lines"]), self.config
        )


def hcm_id(panel: str, order: int) -> str:
    return f"{'P' if panel == 'probability' else 'A'}{order:04d}"


def write_new_or_identical(text: str, target: Path) -> str:
    """Write a new file, accept an identical one, and refuse to overwrite a different one."""
    if target.exists():
        if target.read_text(encoding="utf-8") == text:
            return "unchanged"
        raise RuntimeError(f"{target} exists with different content; use a new output root.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, target)
    return "written"


def build_inputs(settings_path: Path) -> dict:
    settings = load_yaml(settings_path)
    observation_settings = settings["observation"]
    attenuation = observation_settings["attenuation"]
    lines = dict(observation_settings["corrected_lines"])
    pair_targets = (lines[SII_PAIR[0]], lines[SII_PAIR[1]])
    panels = Panels(settings)
    if (
        panels.config["inference"]["extinction_law_id"] != "CCM89"
        or float(panels.config["inference"]["extinction_rv"]) != 3.1
        or list(panels.config["inference"]["ebv_bounds"]) != list(attenuation["ebv_bounds"])
    ):
        raise RuntimeError("The attenuation settings differ from the IonRad reference configuration.")
    records = []
    for panel, order, row_index, source_row in panels.cases:
        observation = panels.observation(row_index, source_row)
        names = [HB, *observation.targets]
        if not (len(names) == len(observation.fluxes) == len(observation.k_lambda)):
            raise RuntimeError("Observation vectors have inconsistent lengths.")
        flux = dict(zip(names, map(float, observation.fluxes)))
        sigma = dict(zip(names, map(float, np.sqrt(np.diag(observation.covariance)))))
        k = dict(zip(names, map(float, observation.k_lambda)))
        corrected = deredden_lines(
            flux,
            sigma,
            k,
            lines,
            float(attenuation["intrinsic_Ha_Hb"]),
            tuple(attenuation["ebv_bounds"]),
            float(observation_settings["minimum_signal_to_noise"]),
        )
        records.append(
            {
                "hcm_id": hcm_id(panel, order),
                "panel": panel,
                "analysis_order": order,
                "row_index": row_index,
                "source_row": source_row,
                **corrected,
                **deredden_sii_sum(flux, sigma, corrected, pair_targets),
            }
        )
    table = pd.DataFrame.from_records(records)
    if table.hcm_id.duplicated().any():
        raise RuntimeError("Duplicate HCm identifiers.")
    root = Path(settings["execution"]["output_root"])
    buffer = io.StringIO()
    table.to_csv(buffer, index=False, float_format="%.10g", lineterminator="\n")
    rows_path = root / observation_settings["input_rows_file"]
    rows_state = write_new_or_identical(buffer.getvalue(), rows_path)
    reported = [*lines, SII_SUM]

    def panel_block(group: pd.DataFrame) -> dict:
        ok = group[group.status == "ok"]
        return {
            "cases": int(len(group)),
            "usable_halpha": int(len(ok)),
            "ebv_median": float(ok.ebv.median()),
            "ebv_clipped_low": int(ok.ebv_clipped_low.sum()),
            "ebv_clipped_high": int(ok.ebv_clipped_high.sum()),
            "entered_by_line": {label: int((group[f"{label}_reason"] == "entered").sum()) for label in reported},
            "reasons_by_line": {
                label: {str(key): int(value) for key, value in group[f"{label}_reason"].value_counts().items()}
                for label in reported
            },
        }

    summary = {
        "schema_version": 2,
        "action": "inputs",
        "panels": {name: panel_block(group) for name, group in table.groupby("panel")},
        "rows_file": str(rows_path),
        "rows_state": rows_state,
        "rows_sha256": file_sha256(rows_path),
        "reference_checks": panels.checks,
        "provenance": {
            "settings_sha256": file_sha256(settings_path),
            "script_sha256": file_sha256(SCRIPT),
            "observation_table_sha256": file_sha256(panels.observation_path),
            "stage_rows_sha256": file_sha256(panels.stage_rows_path),
            "auroral_design_rows_sha256": file_sha256(Path(settings["panels"]["auroral_design_rows"])),
            "reference_settings_sha256": file_sha256(Path(settings["panels"]["reference_settings"])),
            "auroral_settings_sha256": file_sha256(Path(settings["panels"]["auroral_settings"])),
        },
    }
    summary_path = root / observation_settings["input_summary_file"]
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous.get("rows_sha256") != summary["rows_sha256"]:
            raise RuntimeError(f"{summary_path} exists with a different input table; use a new output root.")
    atomic_json(json.loads(json.dumps(summary, default=float)), summary_path)
    return summary


def hcm_table(rows: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Rows in HCm's input layout: ID, then each line and its error, with 0 for a missing line."""
    ids = rows["hcm_id"].astype(str)
    if ids.duplicated().any() or (ids.str.len() > 12).any() or ids.str.fullmatch(r"\d+").any():
        raise ValueError("HCm identifiers must be unique, non-numeric and at most 12 characters (HCm stores U12).")
    table = pd.DataFrame({"ID": ids.to_numpy()})
    for label in columns:
        value = rows[label].to_numpy(dtype=float)
        error = rows[f"e{label}"].to_numpy(dtype=float)
        if not (np.isfinite(value).all() and np.isfinite(error).all()):
            raise ValueError(f"{label} has non-finite values or errors.")
        if (value < 0).any() or (error < 0).any():
            raise ValueError(f"{label} has negative entries; missing lines must be 0.")
        if ((value > 0) != (error > 0)).any():
            raise ValueError(f"{label} has a value without an error or an error without a value.")
        table[label] = value
        table[f"e{label}"] = error
    return table


def hcm_dat_text(table: pd.DataFrame) -> str:
    """HCm input text: one header row of labels, then rows; repr keeps every float exact."""
    out = [" ".join(table.columns)]
    for row in table.itertuples(index=False):
        out.append(" ".join([str(row[0]), *(repr(float(value)) for value in row[1:])]))
    return "\n".join(out) + "\n"


def library_grid(library_text: str) -> np.ndarray:
    """The 12+log(O/H), log(N/O), log(U) columns of an HCm library, as HCm parses them."""
    data = [line for line in library_text.splitlines() if line.strip() and not line.startswith("#")]
    header = data[0].split()
    if header[:3] != ["12+log(O/H)", "log(N/O)", "log(U)"]:
        raise ValueError(f"Unexpected library header {header[:3]}")
    return np.array([[float(value) for value in line.split()[:3]] for line in data[1:]], dtype=float)


def full_grid_template_text(library_text: str) -> tuple[str, dict]:
    """An HCm constraint file that allows every model of a library at every grid O/H.

    HCm keeps a model in grids 2 and 3 when, at the template row whose O/H equals the
    model's O/H exactly, its log U (and log N/O) lies within the row's limits
    (HCm_v6.3.py lines 1424-1437).  Limits equal to the library extremes, written in the
    library's own 7-decimal format, therefore keep every model; this is checked here with
    the same rule.
    """
    grid = library_grid(library_text)
    oh_values = np.unique(grid[:, 0])
    u_min, u_max = grid[:, 2].min(), grid[:, 2].max()
    no_min, no_max = grid[:, 1].min(), grid[:, 1].max()
    rows = [f"{oh:.7f}\t{u_min:.7f}\t{u_max:.7f}\t{no_min:.7f}\t{no_max:.7f}" for oh in oh_values]
    text = TEMPLATE_HEADER + "\n" + "\n".join(rows) + "\n"
    parsed = np.array([[float(value) for value in row.split("\t")] for row in rows])
    kept = 0
    for oh, no, u in grid:
        row = parsed[np.flatnonzero(parsed[:, 0] == oh)[0]]
        kept += int(row[1] <= u <= row[2] and row[3] <= no <= row[4])
    if kept != len(grid):
        raise RuntimeError(f"The full-grid template keeps {kept} of {len(grid)} models.")
    return text, {
        "models": int(len(grid)),
        "models_kept": int(kept),
        "oh12_values": [float(value) for value in oh_values],
        "logU_limits": [float(u_min), float(u_max)],
        "logNO_limits": [float(no_min), float(no_max)],
    }


def lower_hex(value: str) -> str:
    return str(value).strip().lower()


def manifest_files(settings: dict) -> tuple[Path, dict]:
    hcm = settings["hcm"]
    manifest = json.loads(Path(hcm["extracted_manifest"]).read_text(encoding="utf-8"))
    if lower_hex(manifest["archive_sha256"]) != lower_hex(hcm["archive_sha256"]):
        raise RuntimeError("The extraction manifest belongs to another archive.")
    root = Path(hcm["extracted_root"])
    prefix = root.name
    return root, {key.removeprefix(f"{prefix}/"): lower_hex(item["sha256"]) for key, item in manifest["files"].items()}


def copy_verified(source: Path, target: Path, expected: str) -> None:
    if target.exists():
        if lower_hex(file_sha256(target)) != expected:
            raise RuntimeError(f"{target} exists with other content.")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if lower_hex(file_sha256(target)) != expected:
        raise RuntimeError(f"{target} does not match the extraction manifest after copying.")


def pilot_ids(ids: list[str], pilot: dict) -> list[str]:
    rng = np.random.default_rng(int(pilot["seed"]))
    probability = [value for value in ids if value.startswith("P")]
    auroral = [value for value in ids if value.startswith("A")]
    chosen = set(rng.choice(probability, size=int(pilot["rows"]["probability"]), replace=False))
    chosen |= set(rng.choice(auroral, size=int(pilot["rows"]["auroral"]), replace=False))
    return [value for value in ids if value in chosen]


def prepare(settings_path: Path) -> dict:
    settings = load_yaml(settings_path)
    if settings["status"] != "frozen_before_run":
        raise RuntimeError("Freeze the design before preparing HCm tasks.")
    root = Path(settings["execution"]["output_root"])
    observation = settings["observation"]
    rows_path = root / observation["input_rows_file"]
    summary = json.loads((root / observation["input_summary_file"]).read_text(encoding="utf-8"))
    if lower_hex(file_sha256(rows_path)) != lower_hex(summary["rows_sha256"]):
        raise RuntimeError("The rev2 input rows do not match their summary.")
    table = hcm_table(pd.read_csv(rows_path), list(observation["hcm_columns"]))
    hcm = settings["hcm"]
    script = Path(hcm["script"]).resolve()
    if lower_hex(file_sha256(script)) != lower_hex(hcm["script_sha256"]):
        raise RuntimeError("The HCm script does not match the recorded SHA-256.")
    extracted, manifest = manifest_files(settings)
    if manifest["HCm_v6.3.py"] != lower_hex(hcm["script_sha256"]):
        raise RuntimeError("The manifest and the configuration disagree on the HCm script.")
    runs, common = settings["runs"], settings["runs"]["common"]
    ids = table.ID.tolist()
    chunks = int(common["chunks"])
    groups = {
        "pilot": {"": pilot_ids(ids, runs["pilot"])},
        "full": {f"chunk{index}": ids[index::chunks] for index in range(chunks)},
    }
    tasks, grids = [], {}
    for stage in ("pilot", "full"):
        for run_name in runs["order"]:
            spec = runs[run_name]
            for group, group_ids in groups[stage].items():
                chunk_index = int(group.removeprefix("chunk")) if group else 0
                workdir = (root / STAGE_DIRS[stage] / run_name / group).resolve()
                copies = {f"Libraries_opt/{name}": manifest[f"Libraries_opt/{name}"] for name in spec["libraries"]}
                copies.update({f"Constraints/{name}": manifest[f"Constraints/{name}"] for name in spec["constraint_files"]})
                texts = {}
                if "full_grid_template" in spec:
                    library = (extracted / f"Libraries_opt/{spec['libraries'][0]}").read_text(encoding="ascii")
                    texts[f"Constraints/{spec['full_grid_template']}"], grids[run_name] = full_grid_template_text(library)
                subset = table[table.ID.isin(group_ids)]
                if subset.ID.tolist() != group_ids:
                    raise RuntimeError("Task rows are not in table order.")
                texts[INPUT_NAME] = hcm_dat_text(subset)
                files = {**copies, **{name: text_sha256(text) for name, text in texts.items()}}
                task = {
                    "task_id": f"{stage}/{run_name}" + (f"/{group}" if group else ""),
                    "stage": stage,
                    "run": run_name,
                    "workdir": str(workdir),
                    "hcm_script": str(script),
                    "hcm_script_sha256": lower_hex(hcm["script_sha256"]),
                    "input_file": INPUT_NAME,
                    "output_file": OUTPUT_NAME,
                    "iterations": int(common["monte_carlo_iterations"]),
                    "seed": int(common["random_seed"]) + chunk_index,
                    "answers": [list(pair) for pair in spec["answers"]],
                    "expected_library": spec["libraries"][0],
                    "expected_template": spec.get("full_grid_template", spec["constraint_files"][0]),
                    "workdir_files_sha256": files,
                    "expected_ids": group_ids,
                }
                task_text = json.dumps(task, indent=1, sort_keys=True) + "\n"
                task_path = workdir / "task.json"
                if (workdir / "task_status.json").exists():
                    if task_path.read_text(encoding="utf-8") != task_text:
                        raise RuntimeError(f"{task_path} ran with a different plan.")
                else:
                    for name, digest in copies.items():
                        copy_verified(extracted / name, workdir / name, digest)
                    for name, text in texts.items():
                        write_new_or_identical(text, workdir / name)
                    write_new_or_identical(task_text, task_path)
                tasks.append(
                    {
                        "task_id": task["task_id"],
                        "stage": stage,
                        "run": run_name,
                        "workdir": str(workdir),
                        "task_file": str(task_path),
                        "task_sha256": text_sha256(task_text),
                        "rows": len(group_ids),
                        "seed": task["seed"],
                    }
                )
    plan = {
        "schema_version": 1,
        "settings_sha256": file_sha256(settings_path),
        "script_sha256": file_sha256(SCRIPT),
        "wrapper_sha256": file_sha256(WRAPPER),
        "rows_sha256": summary["rows_sha256"],
        "hcm_script_sha256": lower_hex(hcm["script_sha256"]),
        "full_grid_templates": grids,
        "pilot_ids": groups["pilot"][""],
        "tasks": tasks,
    }
    write_new_or_identical(json.dumps(plan, indent=1, sort_keys=True) + "\n", root / "plan" / PLAN_NAME)
    return plan


def parse_hcm_output(text: str) -> dict:
    """Split an HCm output file into its header lines, echoed inputs and results."""
    lines = [line for line in text.splitlines() if line.strip()]
    header = [line for line in lines if line.startswith("#")]
    body = [line for line in lines if not line.startswith("#")]
    labels = body[0].split()
    if labels[0] != "ID" or labels[-9:] != list(RESULT_LABELS):
        raise ValueError(f"Unexpected HCm output labels {labels}")
    records = [line.split() for line in body[1:]]
    if any(len(record) != len(labels) for record in records):
        raise ValueError("An HCm output row has the wrong number of columns.")
    frame = pd.DataFrame(records, columns=labels)
    echoed = labels[1:-9]
    for column in labels[1:]:
        frame[column] = frame[column].astype(float)
    results = frame[["ID", *RESULT_LABELS]].rename(columns=RESULT_LABELS)
    results["grid"] = results["grid"].astype(int)
    return {"header": header, "echoed_columns": echoed, "echoed": frame[["ID", *echoed]], "results": results}


def validate_task(task: dict, workdir: Path, returncode: int, wall_seconds: float, log_path: Path) -> dict:
    status = {
        "task_id": task["task_id"],
        "returncode": int(returncode),
        "wall_seconds": float(wall_seconds),
        "stdout_log_sha256": lower_hex(file_sha256(log_path)),
        "error_log_present": (workdir / "error_log.txt").exists(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    output = workdir / task["output_file"]
    if returncode != 0 or not output.exists():
        return {**status, "status": "failed", "reason": "nonzero exit or no output"}
    parsed = parse_hcm_output(output.read_text(encoding="utf-8"))
    results = parsed["results"]
    sent = pd.read_csv(workdir / task["input_file"], sep=" ")
    problems = []
    if results.ID.tolist() != task["expected_ids"]:
        problems.append("identifiers differ from the plan")
    if set(parsed["echoed_columns"]) != set(sent.columns[1:]):
        problems.append(f"HCm echoed {sorted(parsed['echoed_columns'])} but was sent {sorted(sent.columns[1:])}")
    else:
        echoed = parsed["echoed"].set_index("ID").loc[sent.ID, sent.columns[1:]].to_numpy()
        if not np.allclose(echoed, sent[sent.columns[1:]].to_numpy(), rtol=0.0, atol=5.01e-4):
            problems.append("echoed inputs differ from the sent inputs beyond the 3-decimal rounding")
    expected_header = {
        f"# Iterations for MonteCarlo: {task['iterations']}",
        f"# Library file used : {task['expected_library']}",
        f"# Template used to constraint grid of models: {task['expected_template']}",
    }
    missing = sorted(expected_header - set(parsed["header"]))
    if missing:
        problems.append(f"header lines missing: {missing}")
    failed_rows = results[(results[["oh12", "logNO", "logU"]] == FAILED_VALUE).any(axis=1)].ID.tolist()
    log_text = log_path.read_text(encoding="utf-8")
    return {
        **status,
        "status": "complete" if not problems else "failed",
        "reason": "; ".join(problems) if problems else None,
        "rows": int(len(results)),
        "rows_9999": failed_rows,
        "grid_index_counts": {str(key): int(value) for key, value in results.grid.value_counts().sort_index().items()},
        "progress_lines": int(sum(bool(PROGRESS.match(line.split("\t", 1)[-1])) for line in log_text.splitlines())),
        "output_sha256": lower_hex(file_sha256(output)),
        "header": parsed["header"],
    }


def execute_task(record: dict, runner_sha256: str) -> dict:
    task_path = Path(record["task_file"])
    if text_sha256(task_path.read_text(encoding="utf-8")) != record["task_sha256"]:
        raise RuntimeError(f"{task_path} changed after planning.")
    task = json.loads(task_path.read_text(encoding="utf-8"))
    workdir = Path(task["workdir"])
    log_path = workdir / "hcm_stdout.log"
    command = [sys.executable, "-I", "-X", "utf8", "-u", str(WRAPPER.resolve()), str(task_path)]
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    started = time.monotonic()
    with log_path.open("x", encoding="utf-8", newline="\n") as log:
        log.write(f"0.000\t[runner] started {datetime.now(timezone.utc).isoformat()} {' '.join(command)}\n")
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
        )
        for line in process.stdout:
            log.write(f"{time.monotonic() - started:.3f}\t{line}")
            log.flush()
        returncode = process.wait()
    status = validate_task(task, workdir, returncode, time.monotonic() - started, log_path)
    status["runner_sha256"] = runner_sha256
    status["wrapper_sha256"] = file_sha256(WRAPPER)
    atomic_json(status, workdir / "task_status.json")
    return status


def run_stage(settings_path: Path, stage: str) -> dict:
    settings = load_yaml(settings_path)
    root = Path(settings["execution"]["output_root"])
    plan = json.loads((root / "plan" / PLAN_NAME).read_text(encoding="utf-8"))
    if plan["settings_sha256"] != file_sha256(settings_path) or plan["wrapper_sha256"] != file_sha256(WRAPPER):
        raise RuntimeError("The settings or the wrapper changed after planning; prepare a new plan.")
    pending, skipped = [], []
    for record in (task for task in plan["tasks"] if task["stage"] == stage):
        workdir = Path(record["workdir"])
        status_path = workdir / "task_status.json"
        if status_path.exists() and json.loads(status_path.read_text(encoding="utf-8"))["status"] == "complete":
            skipped.append(record["task_id"])
            continue
        leftovers = [name for name in ("task_status.json", "hcm_stdout.log", OUTPUT_NAME, "error_log.txt") if (workdir / name).exists()]
        if leftovers:
            raise RuntimeError(f"{record['task_id']} has partial outputs {leftovers}; decide before rerunning it.")
        pending.append(record)
    workers = int(settings["execution"]["workers"])
    if not 1 <= workers <= 3:
        raise RuntimeError("At most three HCm processes may run at once.")
    runner_sha256 = file_sha256(SCRIPT)
    print(f"stage {stage}: {len(pending)} tasks to run, {len(skipped)} already complete, {workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        statuses = list(pool.map(lambda record: execute_task(record, runner_sha256), pending))
    for status in statuses:
        print(f"{status['task_id']}: {status['status']} in {status['wall_seconds']:.0f} s; 9999 rows {len(status.get('rows_9999', []))}", flush=True)
    failures = [status["task_id"] for status in statuses if status["status"] != "complete"]
    if failures:
        raise RuntimeError(f"Failed tasks: {failures}")
    return {"stage": stage, "ran": [status["task_id"] for status in statuses], "skipped": skipped}


def progress_times(log_text: str) -> tuple[float, list[tuple[str, int, float]], float]:
    """Loop start, (ID, grid index, seconds) per galaxy from consecutive progress lines, and the last stamp."""
    start, stamps, last = None, [], 0.0
    for line in log_text.splitlines():
        stamp, _, message = line.partition("\t")
        last = float(stamp)
        if start is None and LOOP_START in message:
            start = float(stamp)
        match = PROGRESS.match(message)
        if match:
            stamps.append((match.group(1), int(match.group(2)), float(stamp)))
    if start is None or not stamps:
        raise ValueError("The log has no galaxy loop.")
    times, previous = [], start
    for identifier, grid, stamp in stamps:
        times.append((identifier, grid, stamp - previous))
        previous = stamp
    return start, times, last


def predicted_grid_index(rows: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """HCm's grid choice (HCm_v6.3.py line 1977), reduced to the lines this comparison sends.

    Used only for the runtime estimate and to check, on the pilot, that HCm reads the
    inputs as intended; the comparison uses the grid index that HCm itself reports.
    """
    covered = {"OII_3727", "NeIII_3868", "OIII_4363", "OIII_5007", "HeI_5876", "NII_6584", "SII_6725", "ArIII_7135"}
    if set(columns) != covered:
        raise ValueError(f"This reduced grid rule covers exactly {sorted(covered)}, not {sorted(columns)}.")
    present = {label: rows[label].to_numpy(dtype=float) > 0 for label in columns}
    grid1 = (present["OIII_4363"] | present["NeIII_3868"]) & present["OIII_5007"]
    grid2 = ~grid1 & present["NII_6584"] & (present["OII_3727"] | present["SII_6725"] | present["OIII_5007"])
    return np.where(grid1, 1, np.where(grid2, 2, 3))


def pilot_report(settings_path: Path) -> dict:
    """Projected time of the full stage from the pilot logs, galaxy time weighted by grid index."""
    settings = load_yaml(settings_path)
    root = Path(settings["execution"]["output_root"])
    plan = json.loads((root / "plan" / PLAN_NAME).read_text(encoding="utf-8"))
    rows = pd.read_csv(root / settings["observation"]["input_rows_file"])
    predicted = dict(zip(rows.hcm_id.astype(str), predicted_grid_index(rows, list(settings["observation"]["hcm_columns"]))))
    full_counts = {int(grid): int(count) for grid, count in pd.Series(list(predicted.values())).value_counts().items()}
    chunks = int(settings["runs"]["common"]["chunks"])
    report, wall, cpu = {}, 0.0, 0.0
    for record in (task for task in plan["tasks"] if task["stage"] == "pilot"):
        workdir = Path(record["workdir"])
        status = json.loads((workdir / "task_status.json").read_text(encoding="utf-8"))
        if status["status"] != "complete":
            raise RuntimeError(f"{record['task_id']} is not complete.")
        start, times, last = progress_times((workdir / "hcm_stdout.log").read_text(encoding="utf-8"))
        mismatched = [identifier for identifier, grid, _ in times if predicted[identifier] != grid]
        if mismatched:
            raise RuntimeError(f"HCm chose another grid than predicted for {mismatched}; check how it reads the inputs.")
        by_grid: dict[int, list[float]] = {}
        for _, grid, seconds in times:
            by_grid.setdefault(grid, []).append(seconds)
        means = {grid: float(np.mean(values)) for grid, values in sorted(by_grid.items())}
        stand_in = max(means.values())
        galaxies = sum(count * means.get(grid, stand_in) for grid, count in full_counts.items())
        tail = last - start - sum(seconds for *_, seconds in times)
        finish = max(status["wall_seconds"] - last, 0.0)
        per_chunk = start + galaxies / chunks + tail + finish
        wall += per_chunk
        cpu += chunks * per_chunk
        report[record["run"]] = {
            "setup_seconds": start,
            "seconds_per_galaxy_by_grid": means,
            "pilot_galaxies_by_grid": {grid: len(values) for grid, values in sorted(by_grid.items())},
            "grids_without_pilot_galaxy_timed_as_slowest": sorted(set(full_counts) - set(means)),
            "seconds_per_galaxy_max": float(max(seconds for *_, seconds in times)),
            "after_loop_seconds": tail + finish,
            "pilot_wall_seconds": status["wall_seconds"],
            "projected_seconds_per_chunk": per_chunk,
        }
    return {
        "full_grid_index_counts_predicted": full_counts,
        "per_run": report,
        "projected_cpu_hours": cpu / 3600.0,
        "projected_wall_hours": wall / 3600.0,
        "wall_rule": "the three chunks of a run run together on the three workers, and the runs follow one another",
        "note": "rough: from 8 probability and 2 auroral galaxies per run, timed while the three pilot runs shared the machine",
    }


# ---------------------------------------------------------------- comparison


def difference_stats(estimate: np.ndarray, reference: np.ndarray) -> dict:
    estimate, reference = np.asarray(estimate, dtype=float), np.asarray(reference, dtype=float)
    mask = np.isfinite(estimate) & np.isfinite(reference)
    out = {"n": int(mask.sum())}
    if out["n"] < 3:
        return out
    difference = estimate[mask] - reference[mask]
    # A rank correlation is undefined when one side is constant; say so instead of writing NaN.
    constant = bool(np.ptp(estimate[mask]) == 0 or np.ptp(reference[mask]) == 0)
    out.update(
        {
            "median": float(np.median(difference)),
            "rmse": float(np.sqrt(np.mean(difference**2))),
            "fraction_abs_gt_0p2": float(np.mean(np.abs(difference) > 0.2)),
            "spearman": None if constant else float(spearmanr(estimate[mask], reference[mask]).statistic),
            "spearman_undefined_constant_input": constant,
        }
    )
    return out


def paired_spearman_bootstrap(x: np.ndarray, series: dict[str, np.ndarray], resamples: int, seed: int) -> dict:
    """Spearman of each series with x, with percentile intervals from the same resampled galaxies."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(x), size=(resamples, len(x)))
    out = {}
    for name, values in series.items():
        values = np.asarray(values, dtype=float)
        if not (np.isfinite(x).all() and np.isfinite(values).all()):
            raise ValueError("Bootstrap inputs must be finite.")
        draws = np.array([spearmanr(x[index], values[index]).statistic for index in indices])
        if not np.isfinite(draws).all():
            raise RuntimeError(f"A bootstrap resample of {name} gave an undefined Spearman.")
        low, high = np.percentile(draws, [2.5, 97.5])
        out[name] = {"n": int(len(x)), "spearman": float(spearmanr(x, values).statistic), "ci95": [float(low), float(high)]}
    return out


def spread(values: pd.Series) -> dict:
    """Median, interquartile range and standard deviation; the last needs two values."""
    values = values.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Spread needs finite values.")
    q25, q50, q75 = np.percentile(values, [25, 50, 75])
    return {
        "median": float(q50),
        "iqr": float(q75 - q25),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
    }


def edge_fractions(frame: pd.DataFrame, limits: dict, margins: dict) -> dict:
    out = {}
    for name, (low, high) in limits.items():
        values = frame[f"hcm_{name}"].to_numpy(dtype=float)
        values = values[np.isfinite(values) & (values != NO_NITROGEN)]
        margin = float(margins[name])
        out[name] = {
            "n": int(len(values)),
            "fraction_low_edge": float(np.mean(values <= low + margin)) if len(values) else None,
            "fraction_high_edge": float(np.mean(values >= high - margin)) if len(values) else None,
        }
    return out


def massive_readout(frame: pd.DataFrame, near_dex: float) -> dict:
    """Where HCm puts each massive galaxy relative to that galaxy's own two IonRad MAP solutions."""
    hcm, high, low = (frame[name].to_numpy(dtype=float) for name in ("hcm_oh12", "high_map_oh12", "low_map_oh12"))
    if not (np.isfinite(hcm).all() and np.isfinite(high).all() and np.isfinite(low).all()):
        raise ValueError("Massive-galaxy readout needs finite HCm and IonRad solution values.")
    to_high, to_low = np.abs(hcm - high), np.abs(hcm - low)
    near_high, near_low = to_high <= near_dex, to_low <= near_dex
    u_hcm, u_high, u_low = (frame[name].to_numpy(dtype=float) for name in ("hcm_logU", "high_map_logU", "low_map_logU"))
    n = len(frame)
    return {
        "n": int(n),
        "median_hcm_oh12": float(np.median(hcm)) if n else None,
        "median_high_map_oh12": float(np.median(high)) if n else None,
        "median_low_map_oh12": float(np.median(low)) if n else None,
        "fraction_nearer_high": float(np.mean(to_high < to_low)) if n else None,
        "fraction_nearer_low": float(np.mean(to_low < to_high)) if n else None,
        "fraction_equidistant": float(np.mean(to_low == to_high)) if n else None,
        "three_way": {
            "near_high_only": float(np.mean(near_high & ~near_low)) if n else None,
            "near_low_only": float(np.mean(near_low & ~near_high)) if n else None,
            "near_both": float(np.mean(near_high & near_low)) if n else None,
            "neither": float(np.mean(~near_high & ~near_low)) if n else None,
        },
        "median_hcm_logU": float(np.median(u_hcm)) if n else None,
        "fraction_logU_nearer_high": float(np.mean(np.abs(u_hcm - u_high) < np.abs(u_hcm - u_low))) if n else None,
    }


def branch_reading(spearman: dict, massive: dict, fraction: float) -> str:
    rho, (low, high) = spearman["spearman"], spearman["ci95"]
    if rho > 0 and low > 0 and massive["fraction_nearer_high"] >= fraction:
        return "high_solution_supported"
    if rho < 0 and high < 0 and massive["fraction_nearer_low"] >= fraction:
        return "low_solution_supported"
    return "inconclusive"


def probability_block(frame: pd.DataFrame, settings: dict) -> dict:
    statistics, thresholds = settings["statistics"], settings["reading_rules"]["thresholds"]
    valid = frame[frame.hcm_valid]
    with_mass = valid[valid.total_logMstar > float(statistics["valid_mass_min"])]
    massive = with_mass[with_mass.total_logMstar > float(statistics["massive_log_mstar"])]
    spearman = paired_spearman_bootstrap(
        with_mass.total_logMstar.to_numpy(),
        {"hcm": with_mass.hcm_oh12.to_numpy(), "ionrad": with_mass.oh12_q50.to_numpy()},
        int(statistics["bootstrap_resamples"]),
        int(statistics["bootstrap_seed"]),
    )
    nitrogen = valid[valid.hcm_logNO != NO_NITROGEN]
    edges = statistics["mass_strata_edges"]
    # Right-closed bins, so "above_10" is the same log M* > 10 cut as the massive galaxies.
    mass_bins = pd.cut(with_mass.total_logMstar, [-np.inf, *edges, np.inf], right=True, labels=["below_9", "9_to_10", "above_10"])
    strata = {}
    for name, group in list(with_mass.groupby(mass_bins, observed=False)) + list(valid.groupby("o3hb_tertile", observed=False)):
        strata[str(name)] = {
            "n": int(len(group)),
            "median_hcm_oh12": float(group.hcm_oh12.median()) if len(group) else None,
            "median_ionrad_oh12": float(group.oh12_q50.median()) if len(group) else None,
            "median_difference": float((group.hcm_oh12 - group.oh12_q50).median()) if len(group) else None,
        }
    massive_block = massive_readout(massive, float(thresholds["near_dex"]))
    # Spread of O/H by HCm grid index, next to IonRad on the same galaxies; this shows whether a run
    # compresses O/H for galaxies without a temperature diagnostic (reading_rules.refinements.r2_expectation).
    spread_by_grid = {
        str(index): {"n": int(len(group)), "hcm": spread(group.hcm_oh12), "ionrad_same_galaxies": spread(group.oh12_q50)}
        for index, group in valid.groupby("hcm_grid")
    }
    block = {
        "cases": int(len(frame)),
        "valid": int(len(valid)),
        "valid_fraction": float(len(valid) / len(frame)),
        "failed_9999": frame[frame.hcm_oh12 == FAILED_VALUE].hcm_id.tolist(),
        "grid_index_counts": {str(key): int(value) for key, value in valid.hcm_grid.value_counts().sort_index().items()},
        "edges": edge_fractions(valid, statistics["hcm_grid_limits"], statistics["edge_margins"]),
        "spearman_with_mass": spearman,
        "hcm_minus_ionrad": {
            "oh12": difference_stats(valid.hcm_oh12, valid.oh12_q50),
            "logNO": difference_stats(nitrogen.hcm_logNO, nitrogen.logNO_q50),
            "logU": difference_stats(valid.hcm_logU, valid.logU_q50),
        },
        "hcm_minus_external_oh12": {
            "mpa_cl01": difference_stats(valid.hcm_oh12, valid.mpa_cl01_oh12_median),
            "pp04_o3n2": difference_stats(valid.hcm_oh12, valid.pp04_o3n2_oh12),
            "pp04_n2": difference_stats(valid.hcm_oh12, valid.pp04_n2_oh12),
        },
        "massive": massive_block,
        "strata": strata,
        "oh12_spread_by_grid": spread_by_grid,
        "reading": branch_reading(spearman["hcm"], massive_block, float(thresholds["nearer_fraction"])),
    }
    return block


def auroral_block(frame: pd.DataFrame, settings: dict) -> dict:
    thresholds = settings["reading_rules"]["thresholds"]
    valid = frame[frame.hcm_valid]
    direct = valid[valid.direct_valid]
    nitrogen = direct[direct.hcm_logNO != NO_NITROGEN]
    versus_direct = difference_stats(direct.hcm_oh12, direct.direct_oh12_q50)
    suspect = bool(
        versus_direct["n"] < 3
        or abs(versus_direct["median"]) > float(thresholds["setup_abs_median_dex"])
        or versus_direct["spearman"] is None
        or versus_direct["spearman"] < float(thresholds["setup_min_spearman"])
    )
    failures = frame[~frame.direct_valid]
    return {
        "cases": int(len(frame)),
        "valid": int(len(valid)),
        "failed_9999": frame[frame.hcm_oh12 == FAILED_VALUE].hcm_id.tolist(),
        "grid_index_counts": {str(key): int(value) for key, value in valid.hcm_grid.value_counts().sort_index().items()},
        "hcm_minus_direct": {"oh12": versus_direct, "logNO": difference_stats(nitrogen.hcm_logNO, nitrogen.direct_logNO_q50)},
        "ionrad_minus_direct_same_galaxies": {"oh12": difference_stats(direct.ionrad_oh12_q50, direct.direct_oh12_q50)},
        "hcm_minus_ionrad_all": {"oh12": difference_stats(valid.hcm_oh12, valid.ionrad_oh12_q50)},
        "direct_failures": [
            {
                "hcm_id": row.hcm_id,
                "hcm_oh12": None if not row.hcm_valid else float(row.hcm_oh12),
                "ionrad_oh12_q50": float(row.ionrad_oh12_q50),
                "hcm_grid": int(row.hcm_grid),
            }
            for row in failures.itertuples(index=False)
        ],
        "setup_check": "suspect" if suspect else "passed",
    }


def load_run_results(plan: dict, run_name: str, expected_ids: list[str]) -> pd.DataFrame:
    frames = []
    for record in (task for task in plan["tasks"] if task["stage"] == "full" and task["run"] == run_name):
        workdir = Path(record["workdir"])
        status = json.loads((workdir / "task_status.json").read_text(encoding="utf-8"))
        if status["status"] != "complete" or lower_hex(file_sha256(workdir / OUTPUT_NAME)) != status["output_sha256"]:
            raise RuntimeError(f"{record['task_id']} is not a complete, unchanged run.")
        frames.append(parse_hcm_output((workdir / OUTPUT_NAME).read_text(encoding="utf-8"))["results"])
    results = pd.concat(frames, ignore_index=True)
    if sorted(results.ID) != sorted(expected_ids) or results.ID.duplicated().any():
        raise RuntimeError(f"{run_name} does not cover every row exactly once.")
    return results


def compare(settings_path: Path) -> dict:
    settings = load_yaml(settings_path)
    root = Path(settings["execution"]["output_root"])
    plan = json.loads((root / "plan" / PLAN_NAME).read_text(encoding="utf-8"))
    rows = pd.read_csv(root / settings["observation"]["input_rows_file"])
    if lower_hex(file_sha256(root / settings["observation"]["input_rows_file"])) != lower_hex(plan["rows_sha256"]):
        raise RuntimeError("The input rows changed after planning.")
    panels = settings["panels"]
    probability_reference = pd.read_csv(panels["probability_comparison_rows"])
    auroral_reference = pd.read_csv(panels["auroral_comparison_rows"])
    own_columns = {"hcm_id", "panel", "OIII_5007", "o3hb_tertile", "hcm_valid", *(f"hcm_{name}" for name in RESULT_LABELS.values())}
    for name, reference in (("probability", probability_reference), ("auroral", auroral_reference)):
        if own_columns & set(reference.columns):
            raise RuntimeError(f"The {name} reference table has columns that would collide: {sorted(own_columns & set(reference.columns))}")
    base = rows[["hcm_id", "panel", "analysis_order", "OIII_5007"]].copy()
    if not (base.OIII_5007 > 0).all():
        raise RuntimeError("Every row needs a corrected [O III]5007/Hbeta for the excitation tertiles.")
    probability_rows = base[base.panel == "probability"]
    tertiles = np.quantile(np.log10(probability_rows.OIII_5007), [1 / 3, 2 / 3])
    base["o3hb_tertile"] = pd.cut(np.log10(base.OIII_5007), [-np.inf, *tertiles, np.inf], labels=["o3hb_low", "o3hb_mid", "o3hb_high"])
    summary = {
        "schema_version": 1,
        "plan_sha256": file_sha256(root / "plan" / PLAN_NAME),
        "settings_sha256": file_sha256(settings_path),
        "script_sha256": file_sha256(SCRIPT),
        "o3hb_tertile_edges_log": [float(value) for value in tertiles],
        "runs": {},
    }
    wide = base.copy()
    for run_name in settings["runs"]["order"]:
        results = load_run_results(plan, run_name, rows.hcm_id.tolist()).rename(columns=lambda c: c if c == "ID" else f"hcm_{c}")
        merged = base.merge(results, left_on="hcm_id", right_on="ID", validate="one_to_one").drop(columns="ID")
        merged["hcm_valid"] = (merged.hcm_oh12 != FAILED_VALUE) & (merged.hcm_oh12 > 0)
        probability = merged[merged.panel == "probability"].merge(probability_reference, on="analysis_order", validate="one_to_one")
        auroral = merged[merged.panel == "auroral"].merge(auroral_reference, on="analysis_order", validate="one_to_one")
        block = {"probability": probability_block(probability, settings), "auroral": auroral_block(auroral, settings)}
        if run_name == "R1_primary":
            block["probability_by_grid_index"] = {}
            for index, group in probability[probability.hcm_valid].groupby("hcm_grid"):
                with_mass = group[group.total_logMstar > float(settings["statistics"]["valid_mass_min"])]
                massive = with_mass[with_mass.total_logMstar > float(settings["statistics"]["massive_log_mstar"])]
                block["probability_by_grid_index"][str(index)] = {
                    "n": int(len(group)),
                    "n_with_mass": int(len(with_mass)),
                    "spearman_with_mass": float(spearmanr(with_mass.total_logMstar, with_mass.hcm_oh12).statistic) if len(with_mass) > 2 else None,
                    "massive": massive_readout(massive, float(settings["reading_rules"]["thresholds"]["near_dex"])) if len(massive) else {"n": 0},
                }
        summary["runs"][run_name] = block
        keep = ["hcm_grid", "hcm_oh12", "hcm_eoh12", "hcm_logNO", "hcm_elogNO", "hcm_logU", "hcm_elogU", "hcm_valid"]
        wide = wide.merge(merged[["hcm_id", *keep]].rename(columns={c: f"{run_name}_{c}" for c in keep}), on="hcm_id", validate="one_to_one")
    r1, r2 = summary["runs"]["R1_primary"], summary["runs"]["R2_no_constraint"]
    readings = {name: block["probability"]["reading"] for name, block in summary["runs"].items()}
    opposite = {r1["probability"]["reading"], r2["probability"]["reading"]} == {"high_solution_supported", "low_solution_supported"}
    # reading_rules: the R1 reading decides unless R2 gives the opposite reading (prior_dependence);
    # a suspect R1 setup does not change the reading, it puts a warning on every probability-panel result.
    summary["decision"] = {
        "readings": readings,
        "R1_reading": r1["probability"]["reading"],
        "R2_opposite_to_R1": bool(opposite),
        "final_reading": "cannot_choose_prior_dependent" if opposite else r1["probability"]["reading"],
        "setup_check_R1": r1["auroral"]["setup_check"],
        "setup_warning_on_probability_results": r1["auroral"]["setup_check"] == "suspect",
    }
    out = root / "compare"
    buffer = io.StringIO()
    wide.to_csv(buffer, index=False, float_format="%.6g", lineterminator="\n")
    write_new_or_identical(buffer.getvalue(), out / "hcm_comparison_rows_v424.csv")
    summary = json.loads(json.dumps(summary, default=float))
    write_new_or_identical(json.dumps(summary, indent=2) + "\n", out / "hcm_comparison_summary_v424.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["inputs", "prepare", "run", "pilot-report", "compare"])
    parser.add_argument("--settings", type=Path, default=Path("config/hcm_comparison_v424.yaml"))
    parser.add_argument("--stage", choices=["pilot", "full"])
    args = parser.parse_args()
    if args.action == "inputs":
        summary = build_inputs(args.settings)
        print(json.dumps({key: summary[key] for key in ("panels", "rows_state", "rows_sha256")}, indent=1, default=str))
    elif args.action == "prepare":
        plan = prepare(args.settings)
        print(json.dumps({"tasks": len(plan["tasks"]), "pilot_ids": plan["pilot_ids"], "full_grid_templates": {k: {key: v[key] for key in ("models", "models_kept", "logU_limits", "logNO_limits")} for k, v in plan["full_grid_templates"].items()}}, indent=1))
    elif args.action == "run":
        if args.stage is None:
            raise SystemExit("run needs --stage pilot or --stage full")
        print(json.dumps(run_stage(args.settings, args.stage), indent=1))
    elif args.action == "pilot-report":
        print(json.dumps(pilot_report(args.settings), indent=1))
    elif args.action == "compare":
        summary = compare(args.settings)
        print(json.dumps(summary["decision"], indent=1))


if __name__ == "__main__":
    main()
