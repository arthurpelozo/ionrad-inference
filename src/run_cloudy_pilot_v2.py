"""Prepare, run, and validate a provenance-complete IonRad v2 Cloudy pilot.

This pilot deliberately samples a broad five-dimensional box to diagnose model
mechanics and observed-domain coverage.  A blackbody temperature is treated only
as a hardness index.  The script does not label the pilot as a production grid.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError
from scipy.stats import qmc


LINE_SPECS = [
    ("Ha_flux", "H  1  6562.80A air"),
    ("Hb_flux", "H  1  4861.32A air"),
    ("Hg_flux", "H  1  4340.46A air"),
    ("Hd_flux", "H  1  4101.73A air"),
    ("OIII_5007", "O  3  5006.84A air"),
    ("OIII_4959", "O  3  4958.91A air"),
    ("OIII_4363", "O  3  4363.21A air"),
    ("NII_6584", "N  2  6583.45A air"),
    ("NII_6548", "N  2  6548.05A air"),
    ("OII_3726", "O  2  3726.03A air"),
    ("OII_3729", "O  2  3728.81A air"),
    ("SII_6717", "S  2  6716.44A air"),
    ("SII_6731", "S  2  6730.82A air"),
    ("OI_6300", "Blnd  6300A air"),
    ("HeI_5876", "Blnd  5875.66A air"),
    ("ArIII_7135", "Ar 3  7135.79A air"),
    ("NeIII_3869", "Ne 3  3868.76A air"),
]

MANIFEST_COLUMNS = [
    "model_id", "oh12", "logZ_solar", "logU", "hardness_K", "logNO",
    "lognH", "spectrum", "abundance_set", "dust", "geometry", "stopping",
    "cloudy_version", "cloudy_executable_sha256", "input_path", "input_sha256",
    "output_path", "output_sha256", "line_path", "line_sha256", "exit_code",
    "runtime_seconds", "cloudy_exited_ok", "cloudy_converged", "stop_reason",
    "actual_logOH", "actual_logNO", "abundance_verified", "line_count",
    "finite_positive_lines", "status", "failure_reason",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_design(config: dict) -> np.ndarray:
    names = ["oh12", "logU", "hardness_K", "logNO", "lognH"]
    lower = np.array([config["axes"][name][0] for name in names], dtype=float)
    upper = np.array([config["axes"][name][1] for name in names], dtype=float)
    sampler = qmc.Sobol(d=len(names), scramble=True, seed=config["design"]["seed"])
    unit = sampler.random_base2(m=config["design"]["sobol_power"])
    design = qmc.scale(unit, lower, upper)
    anchors = np.asarray(config["design"].get("anchors", []), dtype=float)
    if anchors.size:
        design = np.vstack([design, anchors])
    design[:, 2] = np.round(design[:, 2] / 100.0) * 100.0
    return design


def line_list_text() -> str:
    lines = ["# IonRad v2 optical line list for Cloudy C25.00"]
    lines.extend(spec for _, spec in LINE_SPECS)
    return "\n".join(lines) + "\n"


def input_text(row: dict, config: dict) -> str:
    solar_oh12 = float(config["solar_oh12"])
    logz = row["oh12"] - solar_oh12
    # Cloudy applies METALS scaling to the explicitly supplied base nitrogen
    # abundance.  This base value therefore yields final log(N/H)=log(O/H)+log(N/O).
    base_log_nh = (solar_oh12 - 12.0) + row["logNO"]
    return "\n".join([
        f"title IonRad v2 pilot {row['model_id']}",
        "# Blackbody temperature is a hardness coordinate, not a stellar Teff measurement",
        f"blackbody T={row['hardness_K']:.0f} K",
        f"ionization parameter {row['logU']:.5f}",
        f"hden {row['lognH']:.5f}",
        "abundances GASS10",
        f"metals {logz:.5f} log",
        f"# Requested 12+log(O/H)={row['oh12']:.5f}; requested log(N/O)={row['logNO']:.5f}",
        f"element nitrogen abundance {base_log_nh:.5f} log",
        "# Dust-free, constant-density, open plane-parallel pilot",
        "stop temperature 100 K",
        "stop efrac -2",
        "iterate to convergence",
        "print last",
        "print zone 10000",
        f"save line list \"{row['model_id']}.lin\" \"line_list.dat\" last no hash column absolute",
    ]) + "\n"


def prepare(root: Path, config: dict) -> pd.DataFrame:
    models_root = root / "models"
    models_root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.csv"
    existing_by_id = {}
    if manifest_path.exists():
        existing = pd.read_csv(manifest_path, keep_default_na=False)
        existing_by_id = {
            row["model_id"]: row for row in existing.to_dict(orient="records")
        }
    rows = []
    for index, point in enumerate(make_design(config)):
        model_id = f"p{index:03d}"
        model_dir = models_root / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        values = {
            "model_id": model_id,
            "oh12": float(point[0]),
            "logU": float(point[1]),
            "hardness_K": float(point[2]),
            "logNO": float(point[3]),
            "lognH": float(point[4]),
        }
        input_path = model_dir / f"{model_id}.in"
        line_list_path = model_dir / "line_list.dat"
        input_path.write_text(input_text(values, config), encoding="utf-8")
        line_list_path.write_text(line_list_text(), encoding="utf-8")
        row = {column: "" for column in MANIFEST_COLUMNS}
        row.update(values)
        row.update({
            "logZ_solar": values["oh12"] - float(config["solar_oh12"]),
            "spectrum": "blackbody_hardness_proxy",
            "abundance_set": "GASS10_with_independent_N_over_O",
            "dust": "none",
            "geometry": "open_plane_parallel",
            "stopping": "temperature_100K_or_electron_fraction_0.01",
            "cloudy_version": config["cloudy_version"],
            "cloudy_executable_sha256": config["cloudy_executable_sha256"],
            "input_path": str(input_path),
            "input_sha256": sha256_file(input_path),
            "output_path": str(model_dir / f"{model_id}.out"),
            "line_path": str(model_dir / f"{model_id}.lin"),
            "status": "prepared",
        })
        old = existing_by_id.get(model_id)
        if old is not None and old.get("input_sha256") == row["input_sha256"]:
            # Resume without discarding already verified model results.
            row = old
        rows.append(row)
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    manifest.to_csv(manifest_path, index=False)
    return manifest


def parse_composition(output_text: str) -> tuple[float, float]:
    marker = output_text.find("Gas Phase Chemical Composition")
    if marker < 0:
        return np.nan, np.nan
    block = output_text[marker:marker + 1800]
    n_match = re.search(r"\bN\s*:\s*(-?\d+\.\d+)", block)
    o_match = re.search(r"\bO\s*:\s*(-?\d+\.\d+)", block)
    if not n_match or not o_match:
        return np.nan, np.nan
    log_nh = float(n_match.group(1))
    log_oh = float(o_match.group(1))
    return log_oh, log_nh - log_oh


def parse_lines(path: Path) -> dict[str, float]:
    values = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.lower().startswith("iteration"):
            continue
        parts = line.split()
        try:
            values.append(float(parts[-1]))
        except (ValueError, IndexError):
            continue
    if len(values) != len(LINE_SPECS):
        raise ValueError(f"expected {len(LINE_SPECS)} line values, found {len(values)}")
    return {name: value for (name, _), value in zip(LINE_SPECS, values)}


def run_one(row: dict, root: Path, config: dict) -> dict:
    model_id = row["model_id"]
    model_dir = root / "models" / model_id
    output_path = model_dir / f"{model_id}.out"
    line_path = model_dir / f"{model_id}.lin"
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            ["wsl.exe", config["cloudy_executable"], "-r", model_id],
            cwd=model_dir,
            capture_output=True,
            text=True,
            timeout=config["execution"]["timeout_seconds_per_model"],
            check=False,
        )
        exit_code = completed.returncode
        failure = completed.stderr.strip()
    except subprocess.TimeoutExpired:
        exit_code = -9
        failure = "per-model timeout exceeded"
    runtime = time.perf_counter() - started

    output_text = output_path.read_text(encoding="utf-8", errors="replace") if output_path.exists() else ""
    exited_ok = exit_code == 0 and "Cloudy exited OK" in output_text
    disaster = "PROBLEM DISASTER" in output_text or "something went wrong" in output_text
    iteration_pairs = re.findall(r"Iteration\s+(\d+)\s+of\s+(\d+)", output_text)
    iterations_complete = bool(iteration_pairs) and iteration_pairs[-1][0] == iteration_pairs[-1][1]
    converged = exited_ok and iterations_complete and not disaster
    stop_matches = re.findall(r"Calculation stopped because\s+([^\r\n]+)", output_text)
    stop_reason = stop_matches[-1].strip() if stop_matches else ""
    actual_logoh, actual_logno = parse_composition(output_text)
    abundance_verified = (
        np.isfinite(actual_logoh)
        and np.isfinite(actual_logno)
        and abs(actual_logoh - (float(row["oh12"]) - 12.0)) <= 0.002
        and abs(actual_logno - float(row["logNO"])) <= 0.002
    )
    line_values = {}
    if line_path.exists():
        try:
            line_values = parse_lines(line_path)
        except ValueError as exc:
            failure = f"{failure}; {exc}".strip("; ")
    finite_positive = bool(line_values) and all(
        np.isfinite(value) and value > 0 for value in line_values.values()
    )
    success = converged and abundance_verified and finite_positive
    if not success and not failure:
        failure = "one or more convergence, abundance, or line-output gates failed"
    return {
        "model_id": model_id,
        "output_sha256": sha256_file(output_path) if output_path.exists() else "",
        "line_sha256": sha256_file(line_path) if line_path.exists() else "",
        "exit_code": exit_code,
        "runtime_seconds": runtime,
        "cloudy_exited_ok": exited_ok,
        "cloudy_converged": converged,
        "stop_reason": stop_reason,
        "actual_logOH": actual_logoh,
        "actual_logNO": actual_logno,
        "abundance_verified": abundance_verified,
        "line_count": len(line_values),
        "finite_positive_lines": finite_positive,
        "status": "success" if success else "failed",
        "failure_reason": failure,
        "line_values": line_values,
    }


def add_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    def lr(num, den):
        return np.log10(frame[num] / frame[den])
    frame["OII_3727_sum"] = frame["OII_3726"] + frame["OII_3729"]
    frame["OIII5007_Hb"] = lr("OIII_5007", "Hb_flux")
    frame["OIII4959_Hb"] = lr("OIII_4959", "Hb_flux")
    frame["OIII4363_5007"] = lr("OIII_4363", "OIII_5007")
    frame["OIII4363_Hb"] = lr("OIII_4363", "Hb_flux")
    frame["NII6584_Ha"] = lr("NII_6584", "Ha_flux")
    frame["NII6548_Ha"] = lr("NII_6548", "Ha_flux")
    frame["SII6717_Ha"] = lr("SII_6717", "Ha_flux")
    frame["SII6731_Ha"] = lr("SII_6731", "Ha_flux")
    frame["SII6717_6731"] = lr("SII_6717", "SII_6731")
    frame["OII3727_Hb"] = lr("OII_3727_sum", "Hb_flux")
    frame["HeI5876_Hb"] = lr("HeI_5876", "Hb_flux")
    frame["OI6300_Ha"] = lr("OI_6300", "Ha_flux")
    frame["ArIII7135_Hb"] = lr("ArIII_7135", "Hb_flux")
    frame["NeIII3869_Hb"] = lr("NeIII_3869", "Hb_flux")
    frame["Hd_Hb"] = lr("Hd_flux", "Hb_flux")
    frame["Hg_Hb"] = lr("Hg_flux", "Hb_flux")
    return frame


def execute(root: Path, config: dict) -> pd.DataFrame:
    manifest_path = root / "manifest.csv"
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    pending = manifest[manifest["status"] != "success"]
    rows = pending.to_dict(orient="records")
    results = []
    workers = int(config["execution"]["workers"])
    if rows:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {pool.submit(run_one, row, root, config): row["model_id"] for row in rows}
            for future in concurrent.futures.as_completed(future_map):
                result = future.result()
                results.append(result)
                print(f"{result['model_id']}: {result['status']} ({result['runtime_seconds']:.1f} s)", flush=True)
    else:
        print("No pending or failed models require execution.", flush=True)

    result_by_id = {row["model_id"]: row for row in results}
    for index, row in manifest.iterrows():
        result = result_by_id.get(row["model_id"])
        if result is None:
            continue
        for key in MANIFEST_COLUMNS:
            if key in result:
                manifest.at[index, key] = result[key]
    manifest.to_csv(manifest_path, index=False)

    grid_rows = []
    for _, row in manifest[manifest["status"] == "success"].iterrows():
        combined = row.to_dict()
        combined.update(parse_lines(Path(row["line_path"])))
        grid_rows.append(combined)
    grid = add_ratios(pd.DataFrame(grid_rows)) if grid_rows else pd.DataFrame()
    grid.to_csv(root / "pilot_grid.csv", index=False)
    return grid


def summarize(root: Path, observed_path: Path) -> dict:
    manifest = pd.read_csv(root / "manifest.csv")
    grid = pd.read_csv(root / "pilot_grid.csv")
    observed = pd.read_csv(observed_path, usecols=["log_NII_Ha", "log_OIII_Hb"])
    observed = observed.replace([np.inf, -np.inf], np.nan).dropna()
    model_xy = grid[["NII6584_Ha", "OIII5007_Hb"]].to_numpy(float)
    obs_xy = observed[["log_NII_Ha", "log_OIII_Hb"]].to_numpy(float)
    lower = model_xy.min(axis=0)
    upper = model_xy.max(axis=0)
    in_box = ((obs_xy >= lower) & (obs_xy <= upper)).all(axis=1)
    in_hull = np.zeros(len(obs_xy), dtype=bool)
    if len(model_xy) >= 3:
        try:
            in_hull = Delaunay(model_xy).find_simplex(obs_xy) >= 0
        except QhullError:
            pass
    summary = {
        "scientific_role": "mechanics and coverage pilot; not a production grid",
        "models_prepared": int(len(manifest)),
        "models_successful": int((manifest["status"] == "success").sum()),
        "models_failed": int((manifest["status"] != "success").sum()),
        "all_abundances_verified": bool(manifest["abundance_verified"].astype(bool).all()),
        "all_requested_lines_positive": bool(manifest["finite_positive_lines"].astype(bool).all()),
        "runtime_seconds": {
            "sum": float(manifest["runtime_seconds"].sum()),
            "median": float(manifest["runtime_seconds"].median()),
            "maximum": float(manifest["runtime_seconds"].max()),
        },
        "bpt_model_ranges": {
            "log_NII_Ha": [float(lower[0]), float(upper[0])],
            "log_OIII_Hb": [float(lower[1]), float(upper[1])],
        },
        "observed_bpt_rows": int(len(observed)),
        "observed_fraction_in_pilot_bpt_rectangle": float(in_box.mean()),
        "observed_fraction_in_pilot_bpt_convex_hull": float(in_hull.mean()),
        "bpt_pilot_gate_passed": bool(
            (manifest["status"] == "success").all()
            and in_hull.mean() >= 0.95
        ),
        "bpt_pilot_gate_definition": "all models pass provenance/physics checks and >=95% of observations lie in the pilot BPT convex hull",
        "production_grid_authorized": False,
    }
    (root / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="runs/ionrad_v2_20260825/gate_b/pilot_blackbody_hardness",
    )
    parser.add_argument("--config", default="pilot_config.json")
    parser.add_argument(
        "--observed",
        default="data/processed/galaxies_science_ready_dereddened.csv",
    )
    parser.add_argument("--mode", choices=["prepare", "run", "summarize", "all"], default="all")
    args = parser.parse_args()

    root = Path(args.root)
    config_path = root / args.config
    config = load_config(config_path)
    if args.mode in {"prepare", "all"}:
        manifest = prepare(root, config)
        print(f"Prepared {len(manifest)} provenance-tracked pilot models in {root}")
    if args.mode in {"run", "all"}:
        execute(root, config)
    if args.mode in {"summarize", "all"}:
        result = summarize(root, Path(args.observed))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
