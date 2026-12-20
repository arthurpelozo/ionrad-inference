"""Infer matched dusty anchors with the primary emulator to quantify parameter bias."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inference_v2 import TARGET_OBSERVATIONS, infer_row, load_artifacts, load_config, sha256_file


NUMERATORS = {
    "Ha_Hb": "Ha_flux",
    "Hg_Hb": "Hg_flux",
    "Hd_Hb": "Hd_flux",
    "OIII5007_Hb": "OIII_5007",
    "OIII4363_Hb": "OIII_4363",
    "NII6584_Hb": "NII_6584",
    "OII3726_Hb": "OII_3726",
    "OII3729_Hb": "OII_3729",
    "SII6717_Hb": "SII_6717",
    "SII6731_Hb": "SII_6731",
    "OI6300_Hb": "OI_6300",
    "HeI5876_Hb": "HeI_5876",
    "ArIII7135_Hb": "ArIII_7135",
    "NeIII3869_Hb": "NeIII_3869",
}


def observation(row: pd.Series, targets: list[str]) -> pd.Series:
    hb = 100.0
    values = {"Hb_flux": hb, "Hb_err": 2.0, "plate": 0, "fiber": 0}
    cloudy_hb = float(row["Hb_flux"])
    for target in targets:
        flux_column, error_column, _ = TARGET_OBSERVATIONS[target]
        ratio = float(row[NUMERATORS[target]]) / cloudy_hb
        flux = hb * ratio
        values[flux_column] = flux
        values[error_column] = max(0.05 * abs(flux), 0.02 * hb)
    return pd.Series(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "summarize"])
    parser.add_argument("--config", default="config/galaxy.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    artifacts = load_artifacts(config, config_path)
    root = Path(config["dust_sensitivity"]["parameter_root"])
    root.mkdir(parents=True, exist_ok=True)
    dust_grid_path = Path(config["dust_sensitivity"]["root"]) / "dust_depletion_grid.csv"
    dust_summary_path = Path(config["dust_sensitivity"]["root"]) / "dust_depletion_summary.json"
    if not dust_grid_path.exists() or not dust_summary_path.exists():
        raise FileNotFoundError("Dust/depletion anchor artifacts are missing.")
    dust = pd.read_csv(dust_grid_path).sort_values("pair_id").reset_index(drop=True)
    if len(dust) != 3:
        raise RuntimeError(f"Expected three dust/depletion anchors, found {len(dust)}.")
    results_path = root / "dust_parameter_results.json"
    existing = []
    if results_path.exists():
        prior_payload = json.loads(results_path.read_text(encoding="utf-8"))
        current_emulator_hash = sha256_file(Path(config["paths"]["emulator_root"]) / "emulator_metrics.json")
        if (
            prior_payload.get("config_sha256") == sha256_file(config_path)
            and prior_payload.get("emulator_metrics_sha256") == current_emulator_hash
            and prior_payload.get("dust_grid_sha256") == sha256_file(dust_grid_path)
        ):
            existing = prior_payload.get("results", [])
    by_model = {value["model_id"]: value for value in existing}

    if args.action == "run":
        for _, row in dust.iterrows():
            model_id = str(row["model_id"])
            if by_model.get(model_id, {}).get("status") == "success":
                continue
            truth = {
                "oh12_input_total_reference": float(row["oh12"]),
                "oh12_printed_gas_phase": 12.0 + float(row["actual_gas_logOH"]),
                "logU": float(row["logU"]),
                "logNO_input": float(row["logNO"]),
                "logNO_printed_gas_phase": float(row["actual_gas_logNO"]),
                "lognH": float(row["lognH"]),
                "logAgeYr": float(np.log10(row["age_yr"])),
                "ebv": 0.0,
            }
            started = time.perf_counter()
            try:
                inferred = infer_row(
                    observation(row, artifacts.targets),
                    artifacts,
                    config,
                    seed=int(config["recovery"]["seed"]) + 7000 + int(row.name),
                    restarts=2,
                )
                inferred.pop("samples")
                record = {
                    "model_id": model_id,
                    "pair_id": row["pair_id"],
                    "status": "success",
                    "truth": truth,
                    "inference": inferred,
                    "elapsed_seconds": time.perf_counter() - started,
                    "failure_reason": "",
                }
            except Exception as error:
                record = {
                    "model_id": model_id,
                    "pair_id": row["pair_id"],
                    "status": "failed",
                    "truth": truth,
                    "inference": None,
                    "elapsed_seconds": time.perf_counter() - started,
                    "failure_reason": f"{type(error).__name__}: {error}",
                }
            by_model[model_id] = record
            payload = {
                "config_sha256": sha256_file(config_path),
                "emulator_metrics_sha256": sha256_file(Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"),
                "dust_grid_sha256": sha256_file(dust_grid_path),
                "results": [by_model[key] for key in sorted(by_model)],
            }
            temporary = results_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(temporary, results_path)
            print(f"{model_id}: {record['status']} ({record['elapsed_seconds']:.1f} s)", flush=True)
        return

    if not results_path.exists():
        raise FileNotFoundError("Run the dust parameter sensitivity first.")
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    records = payload.get("results", [])
    complete = bool(
        len(records) == 3
        and all(value["status"] == "success" for value in records)
        and all(value["inference"]["valid"] for value in records)
        and payload.get("config_sha256") == sha256_file(config_path)
        and payload.get("emulator_metrics_sha256")
        == sha256_file(Path(config["paths"]["emulator_root"]) / "emulator_metrics.json")
        and payload.get("dust_grid_sha256") == sha256_file(dust_grid_path)
    )
    names = list(config["inference"]["parameter_order"])
    shifts = {name: [] for name in names}
    per_model = {}
    for value in records:
        q50 = dict(zip(names, value["inference"]["q50"]))
        truth = value["truth"]
        reference = {
            "oh12": truth["oh12_input_total_reference"],
            "logU": truth["logU"],
            "logNO": truth["logNO_input"],
            "lognH": truth["lognH"],
            "logAgeYr": truth["logAgeYr"],
            "ebv": truth["ebv"],
        }
        per_model[value["model_id"]] = {}
        for name in names:
            delta = float(q50[name] - reference[name])
            shifts[name].append(delta)
            per_model[value["model_id"]][name] = delta
    summary = {
        "dust_parameter_sensitivity_complete": complete,
        "models": len(records),
        "reference_note": "Recovered primary dust-free parameters minus the dusty model input coordinates; O/H input and printed gas-phase values are both retained in the case record.",
        "per_model_primary_minus_dust_input": per_model,
        "maximum_absolute_shift": {
            name: float(np.max(np.abs(values))) if values else None for name, values in shifts.items()
        },
        "results_sha256": sha256_file(results_path),
        "dust_summary_sha256": sha256_file(dust_summary_path),
        "emulator_metrics_sha256": sha256_file(Path(config["paths"]["emulator_root"]) / "emulator_metrics.json"),
        "config_sha256": sha256_file(config_path),
    }
    summary_path = root / "dust_parameter_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
