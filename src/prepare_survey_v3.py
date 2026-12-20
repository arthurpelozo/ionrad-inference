"""Create deterministic nested v3 survey stages after all upstream gates pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from inference_v3 import sha256_file
from provenance_v3 import file_sha256, verify_manifest


def atomic_csv(frame, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def stable_uniform(index, seed):
    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def stage_order(frame, source_positions, seed):
    result = pd.DataFrame({"row_index": np.asarray(source_positions, dtype=np.int64)})
    xbin = pd.qcut(frame.log_NII_Ha, 5, labels=False, duplicates="drop").fillna(-1).astype(int)
    ybin = pd.qcut(frame.log_OIII_Hb, 5, labels=False, duplicates="drop").fillna(-1).astype(int)
    auroral = ((frame.OIII4363_flux / frame.OIII4363_err) >= 3).fillna(False).astype(int)
    primary_sn = pd.concat([frame[f"{line}_flux"] / frame[f"{line}_err"] for line in ("Ha", "Hb", "OIII5007", "NII6584")], axis=1).min(axis=1)
    snbin = pd.qcut(primary_sn, 4, labels=False, duplicates="drop").fillna(-1).astype(int)
    sii_sn = np.minimum(frame.SII6717_flux / frame.SII6717_err, frame.SII6731_flux / frame.SII6731_err)
    sii_ratio = (frame.SII6717_flux / frame.SII6731_flux).where((sii_sn >= 3) & (frame.SII6731_flux > 0))
    density = pd.qcut(sii_ratio, 3, labels=False, duplicates="drop").fillna(-1).astype(int)
    strata = pd.MultiIndex.from_arrays([xbin, ybin, auroral, snbin, density])
    result["stratum"] = pd.factorize(strata, sort=True)[0]
    result["random_key"] = [stable_uniform(int(value), seed) for value in result.row_index]
    result["stratum_key"] = [stable_uniform(int(value), seed + 1) for value in result.stratum]
    result["within_stratum"] = result.groupby("stratum").random_key.rank(method="first")
    result = result.sort_values(["within_stratum", "stratum_key", "random_key"], kind="stable").reset_index(drop=True)
    result.insert(0, "analysis_order", np.arange(len(result), dtype=np.int64))
    return result[["analysis_order", "row_index", "stratum"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy_v3.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    code_path = Path(config["paths"]["code_manifest"])
    ok, detail = verify_manifest(code_path)
    if not ok:
        raise RuntimeError(f"Code differs from preflight freeze: {detail}")
    survey_root = Path(config["paths"]["survey_root"])
    ready_path = survey_root / "READY_FOR_SURVEY.json"
    if not ready_path.exists():
        raise RuntimeError("Synthetic recovery has not authorized survey inference.")
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    if ready.get("ready") is not True or ready.get("config_sha256") != sha256_file(config_path) or ready.get("code_manifest_sha256") != file_sha256(code_path):
        raise RuntimeError("Survey-ready marker is false or stale.")
    linked = {
        "emulator_metrics_sha256": Path(config["paths"]["emulator_root"]) / "emulator_metrics.json",
        "recovery_summary_sha256": Path(config["paths"]["recovery_root"]) / "recovery_summary.json",
        "out_of_family_recovery_summary_sha256": Path(config["paths"]["recovery_root"]) / "out_of_family/systematic_recovery_summary.json",
        "sbc_summary_sha256": Path(config["paths"]["sbc_summary"]),
        "selection_forward_summary_sha256": Path(config["paths"]["selection_forward_summary"]),
    }
    for key, path in linked.items():
        if not path.exists() or ready.get(key) != sha256_file(path):
            raise RuntimeError(f"Survey-ready linked artifact failed: {path}")
    observation_path = Path(config["paths"]["selected_catalog"])
    if sha256_file(observation_path) != config["checksums"]["selected_catalog_sha256"]:
        raise RuntimeError("Observation-table checksum failed.")
    columns = [
        "primary_HII_EW", "log_NII_Ha", "log_OIII_Hb", "OIII4363_flux", "OIII4363_err",
        "Ha_flux", "Ha_err", "Hb_flux", "Hb_err", "OIII5007_flux", "OIII5007_err",
        "NII6584_flux", "NII6584_err", "SII6717_flux", "SII6717_err", "SII6731_flux", "SII6731_err",
    ]
    all_rows = pd.read_csv(observation_path, usecols=columns)
    flag = all_rows.primary_HII_EW.astype(str).str.lower().isin(("true", "1", "yes"))
    positions = np.flatnonzero(flag.to_numpy())
    frame = all_rows.loc[flag].reset_index(drop=True)
    if len(frame) != int(config["sample"]["expected_primary_rows"]):
        raise RuntimeError("Primary HII/EW row-count gate failed.")
    order = stage_order(frame, positions, int(config["emulator"]["seed"]) + 1)
    survey_root.mkdir(parents=True, exist_ok=True)
    order_path = survey_root / "stratified_analysis_order.csv.gz"
    order.to_csv(order_path, index=False, compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    summaries = {}
    for size in config["inference"]["stages"]:
        count = min(int(size), len(order))
        name = "full" if count == len(order) else str(count)
        root = survey_root / f"stage_{name}"
        root.mkdir(parents=True, exist_ok=True)
        rows = order.iloc[:count].sort_values("row_index").reset_index(drop=True)
        rows_path = root / "rows.csv"
        atomic_csv(rows, rows_path)
        metadata = {
            "stage": name,
            "rows": count,
            "primary_scope_only": True,
            "nested_stratified_selection": True,
            "stratification": ["BPT position", "OIII4363 detection", "minimum primary-line S/N", "SII density proxy"],
            "rows_sha256": sha256_file(rows_path),
            "analysis_order_sha256": sha256_file(order_path),
            "config_sha256": sha256_file(config_path),
        }
        (root / "stage_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        summaries[name] = metadata
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
