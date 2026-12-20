"""Cloudy test of spectral collisions in the obsolete two-hardness projection.

The production model does not use the two raw hardness ratios as emulator
coordinates.  This audit deliberately finds BPASS spectra that look nearly
identical in (h_He, h_Oplus) but differ at higher ionization thresholds, then
compares their nebular predictions at matched gas conditions.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import yaml

from production_grid_v2 import TARGET_NUMERATORS, sha256_file
from run_scientific_pilots_v3 import (
    _write_model,
    execute_one,
    load_dust_compensation,
    model_input,
)


NEBULAR_ANCHORS = [
    {"anchor_id": "metal_poor_lowU", "oh12": 7.60, "logU": -3.40, "logNO": -1.55, "lognH": 1.50},
    {"anchor_id": "intermediate", "oh12": 8.30, "logU": -2.50, "logNO": -1.00, "lognH": 2.00},
    {"anchor_id": "metal_rich_highU", "oh12": 8.80, "logU": -1.70, "logNO": -0.55, "lognH": 2.50},
]


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def collision_pairs(config: dict) -> pd.DataFrame:
    table = pd.read_csv(config["paths"]["source_hardness_table"])
    axes = config["grid"]["axes"]
    table = table[
        (table.family == "binary_burst")
        & table.logAgeYr.between(*map(float, axes["source_logAgeYr"]))
        & table.stellar_logZ_absolute.between(*map(float, axes["stellar_logZ_absolute"]))
    ].reset_index(drop=True)
    projected = table[["h_He", "h_Oplus"]].to_numpy(float)
    center, scale = projected.mean(axis=0), projected.std(axis=0)
    normalized = (projected - center) / scale
    distances, neighbors = cKDTree(normalized).query(normalized, k=2)
    unique = {}
    for first, second, distance in zip(range(len(table)), neighbors[:, 1], distances[:, 1]):
        pair = tuple(sorted((int(first), int(second))))
        high_delta = max(
            abs(float(table.loc[first, "h_Neplus"] - table.loc[second, "h_Neplus"])),
            abs(float(table.loc[first, "h_Heplus"] - table.loc[second, "h_Heplus"])),
        )
        candidate = {"first": pair[0], "second": pair[1], "projected_distance": float(distance), "high_energy_separation_dex": high_delta}
        if pair not in unique or distance < unique[pair]["projected_distance"]:
            unique[pair] = candidate
    candidates = pd.DataFrame(unique.values())
    near_limit = float(
        candidates.projected_distance.quantile(
            float(config["v31_validation"]["sed_collision"]["near_distance_quantile"])
        )
    )
    minimum = float(config["v31_validation"]["sed_collision"]["minimum_high_energy_separation_dex"])
    candidates = candidates[
        (candidates.projected_distance <= near_limit)
        & (candidates.high_energy_separation_dex >= minimum)
    ].sort_values(["high_energy_separation_dex", "projected_distance"], ascending=[False, True])
    selected, used = [], set()
    for value in candidates.to_dict(orient="records"):
        if value["first"] in used or value["second"] in used:
            continue
        selected.append(value)
        used.update((value["first"], value["second"]))
        if len(selected) == int(config["v31_validation"]["sed_collision"]["collision_pairs"]):
            break
    if len(selected) < int(config["v31_validation"]["sed_collision"]["collision_pairs"]):
        raise RuntimeError("The BPASS table did not supply enough disjoint high-energy collisions under the frozen rule.")
    records = []
    for pair_id, item in enumerate(selected):
        left, right = table.loc[item["first"]], table.loc[item["second"]]
        record = {
            "pair_id": f"p{pair_id:02d}",
            "projected_distance": item["projected_distance"],
            "high_energy_separation_dex": item["high_energy_separation_dex"],
        }
        for side, row in (("a", left), ("b", right)):
            record[f"{side}_source_logAgeYr"] = float(row["logAgeYr"])
            for name in ("stellar_logZ_absolute", "h_He", "h_Oplus", "h_Neplus", "h_Heplus"):
                record[f"{side}_{name}"] = float(row[name])
        records.append(record)
    return pd.DataFrame(records)


def prepare(config: dict, pilot_config: dict, pilot_config_path: Path) -> pd.DataFrame:
    root = Path(config["paths"]["run_root"]) / "validation/v31/sed_collision"
    root.mkdir(parents=True, exist_ok=True)
    pairs = collision_pairs(config)
    atomic_csv(pairs, root / "selected_pairs.csv")
    compensation = load_dust_compensation(pilot_config, pilot_config_path)
    rows = []
    for pair in pairs.to_dict(orient="records"):
        for anchor in NEBULAR_ANCHORS:
            for side in ("a", "b"):
                model_id = f"{pair['pair_id']}_{anchor['anchor_id']}_{side}"
                model_row = {**anchor, "logAgeYr": pair[f"{side}_source_logAgeYr"]}
                variant = {
                    "source": "burst_binary",
                    "stellar_logZ_absolute": pair[f"{side}_stellar_logZ_absolute"],
                }
                text, metadata = model_input(model_row, variant, pilot_config, model_id, compensation)
                input_path, output_path, line_path = _write_model(root, model_id, text)
                rows.append({
                    "model_id": model_id,
                    "pair_id": pair["pair_id"],
                    "anchor_id": anchor["anchor_id"],
                    "side": side,
                    **model_row,
                    **metadata,
                    "input_path": str(input_path),
                    "input_sha256": sha256_file(input_path),
                    "output_path": str(output_path),
                    "line_path": str(line_path),
                    "status": "prepared",
                    "failure_reason": "",
                })
    manifest = pd.DataFrame(rows)
    atomic_csv(manifest, root / "manifest.csv")
    return manifest


def run(config: dict, pilot_config: dict) -> pd.DataFrame:
    root = Path(config["paths"]["run_root"]) / "validation/v31/sed_collision"
    path = root / "manifest.csv"
    manifest = pd.read_csv(path, keep_default_na=False)
    pending = manifest[manifest.status != "success"].to_dict(orient="records")
    index = {model_id: idx for idx, model_id in manifest.model_id.items()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(pilot_config["cloudy"]["workers"])) as pool:
        futures = {pool.submit(execute_one, row, pilot_config): row["model_id"] for row in pending}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            row_index = index[result["model_id"]]
            for key, value in result.items():
                manifest.at[row_index, key] = value
            atomic_csv(manifest, path)
            print(f"{result['model_id']}: {result['status']} ({result['runtime_seconds']:.1f} s)", flush=True)
    return manifest


def summarize(config: dict) -> dict:
    root = Path(config["paths"]["run_root"]) / "validation/v31/sed_collision"
    manifest_path, pairs_path = root / "manifest.csv", root / "selected_pairs.csv"
    manifest, pairs = pd.read_csv(manifest_path), pd.read_csv(pairs_path)
    expected = len(pairs) * len(NEBULAR_ANCHORS) * 2
    if len(manifest) != expected or (manifest.status != "success").any():
        raise RuntimeError(f"SED-collision Cloudy grid incomplete: {int((manifest.status == 'success').sum())}/{expected} successful.")
    targets = list(config["emulator"]["targets"])
    for target, numerator in TARGET_NUMERATORS.items():
        manifest[target] = np.log10(manifest[numerator] / manifest.Hb_flux)
    comparisons = []
    for (pair_id, anchor_id), block in manifest.groupby(["pair_id", "anchor_id"]):
        block = block.set_index("side")
        delta = block.loc["b", targets] - block.loc["a", targets]
        record = {"pair_id": pair_id, "anchor_id": anchor_id}
        record.update({f"delta_{name}_dex": float(delta[name]) for name in targets})
        record["maximum_absolute_line_shift_dex"] = float(delta.abs().max())
        comparisons.append(record)
    comparison = pd.DataFrame(comparisons)
    atomic_csv(comparison, root / "cloudy_line_collisions.csv")
    line_maxima = {
        name: float(comparison[f"delta_{name}_dex"].abs().max()) for name in targets
    }
    material = float(max(line_maxima.values())) >= 0.05
    summary = {
        "schema_version": 1,
        "scientific_role": "Cloudy collision test for information lost by raw (h_He,h_Oplus) projection",
        "models": expected,
        "pairs": len(pairs),
        "nebular_anchors": len(NEBULAR_ANCHORS),
        "all_models_successful": True,
        "pair_selection": pairs.to_dict(orient="records"),
        "maximum_absolute_line_shift_by_line_dex": line_maxima,
        "maximum_absolute_line_shift_anywhere_dex": float(max(line_maxima.values())),
        "material_nebular_collision_at_0p05_dex": material,
        "raw_two_hardness_coordinates_sufficient": not material,
        "production_parameterization": "latent source_logAgeYr and stellar_logZ_absolute select the BPASS binary-burst SED; hardness ratios are derived only",
        "validation_gate_passed": True,
        "interpretation": "The production generator-coordinate representation preserves the selected BPASS SED by construction. This experiment quantifies whether the discarded two-hardness projection would have changed the fitted optical lines.",
        "source_table_sha256": sha256_file(Path(config["paths"]["source_hardness_table"])),
        "pairs_sha256": sha256_file(pairs_path),
        "manifest_sha256": sha256_file(manifest_path),
        "comparison_sha256": sha256_file(root / "cloudy_line_collisions.csv"),
    }
    output = Path(config["paths"]["sed_collision_summary"])
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run", "summarize", "all", "status"])
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    parser.add_argument("--pilot-config", default="config/scientific_validation_v3.yaml")
    args = parser.parse_args()
    config_path, pilot_path = Path(args.config), Path(args.pilot_config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    pilot = yaml.safe_load(pilot_path.read_text(encoding="utf-8"))
    root = Path(config["paths"]["run_root"]) / "validation/v31/sed_collision"
    if args.action in {"prepare", "all"}:
        print(json.dumps({"prepared": len(prepare(config, pilot, pilot_path))}, indent=2), flush=True)
    if args.action in {"run", "all"}:
        run(config, pilot)
    if args.action in {"summarize", "all"}:
        print(json.dumps(summarize(config), indent=2), flush=True)
    if args.action == "status":
        path = root / "manifest.csv"
        manifest = pd.read_csv(path) if path.exists() else pd.DataFrame()
        print(json.dumps({"models": len(manifest), "states": manifest.status.value_counts().to_dict() if len(manifest) else {}}, indent=2))


if __name__ == "__main__":
    main()
