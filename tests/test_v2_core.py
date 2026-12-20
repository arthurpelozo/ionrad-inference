from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inference_v2 import build_observation, ccm89_k, sha256_file
from production_grid_v2 import design_frame, expected_counts, load_config, model_input
from provenance_v2 import current_manifest
from validate_stage_v2 import validate_stage


class CorePipelineTests(unittest.TestCase):
    def test_production_design_and_primary_input(self):
        config = load_config(Path("config/galaxy.yaml"))
        design = design_frame(config)
        self.assertEqual(expected_counts(config), {"training": 2059, "validation": 256})
        self.assertEqual(len(design), 2315)
        self.assertEqual((design["validation_purpose"] == "emulator_validation").sum(), 128)
        self.assertEqual((design["validation_purpose"] == "posterior_recovery").sum(), 128)
        self.assertFalse(design.duplicated(["oh12", "logU", "logNO", "lognH", "logAgeYr"]).any())
        text = model_input(design.iloc[0].to_dict(), config)
        self.assertIn("BPASSv2.3_imf135_300.a+00_burst_binary.ascii", text)
        self.assertIn("no grains and no depletion", text)
        self.assertNotIn("blackbody", text.lower())

    def test_ccm_and_negative_numerator_covariance(self):
        k = ccm89_k(np.array([6562.8, 4861.32, 3727.0]))
        self.assertTrue(k[0] < k[1] < k[2])
        row = {
            "Hb_flux": 10.0,
            "Hb_err": 1.0,
            "Ha_flux": 30.0,
            "Ha_err": 2.0,
            "OIII5007_flux": -1.0,
            "OIII5007_err": 0.5,
        }
        observation = build_observation(row, ["Ha_Hb", "OIII5007_Hb"], 2)
        self.assertEqual(observation.ratios.tolist(), [3.0, -0.1])
        self.assertLess(observation.covariance[0, 1], 0.0)
        np.linalg.cholesky(observation.covariance)

    def test_stage_gate_detects_cross_shard_duplicate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            survey = root / "survey"
            stage = survey / "stage_100"
            emulator = root / "emulator"
            recovery = root / "recovery"
            dust = root / "dust"
            stage.mkdir(parents=True)
            emulator.mkdir()
            recovery.mkdir()
            dust.mkdir()
            metrics = emulator / "emulator_metrics.json"
            metrics.write_text("{}", encoding="utf-8")
            recovery_summary = recovery / "recovery_summary.json"
            recovery_summary.write_text("{}", encoding="utf-8")
            dust_summary = dust / "dust_depletion_summary.json"
            dust_summary.write_text("{}", encoding="utf-8")
            dust_parameter_summary = dust / "dust_parameter_summary.json"
            dust_parameter_summary.write_text("{}", encoding="utf-8")
            ready = survey / "READY_FOR_SURVEY.json"
            ready.write_text("{}", encoding="utf-8")
            code_manifest = root / "code_manifest.json"
            code_manifest.write_text(json.dumps(current_manifest(), indent=2), encoding="utf-8")
            config = {
                "run_id": "test",
                "paths": {
                    "survey_root": str(survey),
                    "emulator_root": str(emulator),
                    "recovery_root": str(recovery),
                    "code_manifest": str(code_manifest),
                },
                "dust_sensitivity": {"root": str(dust), "parameter_root": str(dust)},
                "stage_gate": {
                    "maximum_failed_fraction": 0.02,
                    "minimum_valid_fraction": 0.90,
                    "maximum_median_reduced_ppc_chi2": 3.0,
                    "maximum_high_boundary_fraction": 0.10,
                },
            }
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            rows_path = stage / "rows.csv"
            pd.DataFrame({"row_index": [0, 1, 2, 3]}).to_csv(rows_path, index=False)
            metadata = {
                "stage": "100",
                "rows": 4,
                "rows_sha256": sha256_file(rows_path),
                "config_sha256": sha256_file(config_path),
            }
            (stage / "stage_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            for shard, indices in enumerate(([0, 2], [1, 3])):
                connection = sqlite3.connect(stage / f"shard_{shard:03d}.sqlite")
                connection.execute("CREATE TABLE run_metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                values = {
                    "run_id": "test",
                    "stage": "100",
                    "shard": shard,
                    "shards": 2,
                    "config_sha256": sha256_file(config_path),
                    "code_manifest_sha256": sha256_file(code_manifest),
                    "row_list_sha256": sha256_file(rows_path),
                    "emulator_metrics_sha256": sha256_file(metrics),
                    "recovery_summary_sha256": sha256_file(recovery_summary),
                    "dust_depletion_summary_sha256": sha256_file(dust_summary),
                    "dust_parameter_summary_sha256": sha256_file(dust_parameter_summary),
                    "survey_ready_sha256": sha256_file(ready),
                }
                connection.executemany(
                    "INSERT INTO run_metadata VALUES (?, ?)",
                    [(key, json.dumps(value, sort_keys=True)) for key, value in values.items()],
                )
                connection.execute(
                    "CREATE TABLE results(row_index INTEGER PRIMARY KEY, status TEXT, valid INTEGER, ppc_chi2 REAL, ppc_dof INTEGER, boundary_fraction_json TEXT)"
                )
                connection.executemany(
                    "INSERT INTO results VALUES (?, 'success', 1, 6.0, 6, ?)",
                    [(index, json.dumps([0.0] * 6)) for index in indices],
                )
                connection.commit()
                connection.close()
            self.assertTrue(validate_stage(config_path, "100")["stage_gate_passed"])
            connection = sqlite3.connect(stage / "shard_001.sqlite")
            connection.execute("INSERT INTO results VALUES (0, 'success', 1, 6.0, 6, ?)", (json.dumps([0.0] * 6),))
            connection.commit()
            connection.close()
            self.assertFalse(validate_stage(config_path, "100")["stage_gate_passed"])
            self.assertFalse((stage / "STAGE_GATE_PASSED.json").exists())


if __name__ == "__main__":
    unittest.main()
