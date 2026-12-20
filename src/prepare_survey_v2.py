"""Create deterministic nested survey stages after all pre-survey gates pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from inference_v2 import load_config, sha256_file
from provenance_v2 import verify_manifest


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def stable_uniform(index: int, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def stage_order(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    result = pd.DataFrame({"row_index": np.arange(len(frame), dtype=np.int64)})
    xbin = pd.qcut(frame["log_NII_Ha"], 5, labels=False, duplicates="drop").fillna(-1).astype(int)
    ybin = pd.qcut(frame["log_OIII_Hb"], 5, labels=False, duplicates="drop").fillna(-1).astype(int)
    auroral = (
        pd.to_numeric(frame["OIII4363_flux"], errors="coerce")
        / pd.to_numeric(frame["OIII4363_err"], errors="coerce")
        >= 3
    ).fillna(False).astype(int)
    primary_sn = pd.concat(
        [
            pd.to_numeric(frame[f"{line}_flux"], errors="coerce")
            / pd.to_numeric(frame[f"{line}_err"], errors="coerce")
            for line in ("Ha", "Hb", "OIII5007", "NII6584")
        ],
        axis=1,
    ).min(axis=1)
    snbin = pd.qcut(primary_sn, 4, labels=False, duplicates="drop").fillna(-1).astype(int)
    sii_sn = np.minimum(
        pd.to_numeric(frame["SII6717_flux"], errors="coerce")
        / pd.to_numeric(frame["SII6717_err"], errors="coerce"),
        pd.to_numeric(frame["SII6731_flux"], errors="coerce")
        / pd.to_numeric(frame["SII6731_err"], errors="coerce"),
    )
    sii_ratio = pd.to_numeric(frame["SII6717_flux"], errors="coerce") / pd.to_numeric(
        frame["SII6731_flux"], errors="coerce"
    )
    sii_ratio = sii_ratio.where((sii_sn >= 3) & (sii_ratio > 0))
    density_bin = pd.qcut(sii_ratio, 3, labels=False, duplicates="drop").fillna(-1).astype(int)
    strata_index = pd.MultiIndex.from_arrays(
        [xbin, ybin, auroral, snbin, density_bin],
        names=["bpt_x", "bpt_y", "auroral", "primary_sn", "density_proxy"],
    )
    result["stratum"] = pd.factorize(strata_index, sort=True)[0]
    result["random_key"] = [stable_uniform(int(value), seed) for value in result["row_index"]]
    result["stratum_key"] = [stable_uniform(int(value), seed + 1) for value in result["stratum"]]
    result["within_stratum"] = result.groupby("stratum")["random_key"].rank(
        method="first"
    )
    result = result.sort_values(
        ["within_stratum", "stratum_key", "random_key"], kind="stable"
    ).reset_index(drop=True)
    result.insert(0, "analysis_order", np.arange(len(result), dtype=np.int64))
    return result[["analysis_order", "row_index", "stratum"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/galaxy.yaml")
    args = parser.parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    code_ok, detail = verify_manifest(Path(config["paths"]["code_manifest"]))
    if not code_ok:
        raise RuntimeError(f"Code differs from the preflight freeze: {detail}")
    survey_root = Path(config["paths"]["survey_root"])
    ready_path = survey_root / "READY_FOR_SURVEY.json"
    if not ready_path.exists():
        raise RuntimeError("READY_FOR_SURVEY.json is absent; synthetic recovery has not passed.")
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    if ready.get("ready") is not True or ready.get("config_sha256") != sha256_file(config_path):
        raise RuntimeError("Survey-ready gate is false or belongs to a different config.")
    linked_artifacts = {
        "emulator_metrics_sha256": Path(config["paths"]["emulator_root"]) / "emulator_metrics.json",
        "recovery_summary_sha256": Path(config["paths"]["recovery_root"]) / "recovery_summary.json",
        "dust_depletion_summary_sha256": Path(config["dust_sensitivity"]["root"]) / "dust_depletion_summary.json",
        "dust_parameter_summary_sha256": Path(config["dust_sensitivity"]["parameter_root"]) / "dust_parameter_summary.json",
    }
    for hash_name, artifact_path in linked_artifacts.items():
        if not artifact_path.exists() or ready.get(hash_name) != sha256_file(artifact_path):
            raise RuntimeError(f"Survey-ready linked artifact failed: {artifact_path}")

    observation_path = Path(config["paths"]["selected_catalog"])
    if sha256_file(observation_path) != config["checksums"]["selected_catalog_sha256"]:
        raise RuntimeError("Selected observation checksum failed.")
    frame = pd.read_csv(
        observation_path,
        usecols=[
            "log_NII_Ha", "log_OIII_Hb", "OIII4363_flux", "OIII4363_err",
            "Ha_flux", "Ha_err", "Hb_flux", "Hb_err",
            "OIII5007_flux", "OIII5007_err", "NII6584_flux", "NII6584_err",
            "SII6717_flux", "SII6717_err", "SII6731_flux", "SII6731_err",
        ],
    )
    expected = int(config["sample"]["expected_selected_rows"])
    if len(frame) != expected:
        raise RuntimeError(f"Expected {expected} selected rows, found {len(frame)}.")
    order = stage_order(frame, int(config["emulator"]["seed"]) + 1)
    survey_root.mkdir(parents=True, exist_ok=True)
    order_path = survey_root / "stratified_analysis_order.csv.gz"
    order.to_csv(
        order_path,
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
    )
    stage_summaries = {}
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
            "nested_stratified_selection": True,
            "stratification": [
                "BPT position", "OIII4363 detection", "minimum primary-line S/N",
                "SII6717/SII6731 density proxy",
            ],
            "rows_sha256": sha256_file(rows_path),
            "analysis_order_sha256": sha256_file(order_path),
            "config_sha256": sha256_file(config_path),
        }
        (root / "stage_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        stage_summaries[name] = metadata
    print(json.dumps(stage_summaries, indent=2))


if __name__ == "__main__":
    main()
