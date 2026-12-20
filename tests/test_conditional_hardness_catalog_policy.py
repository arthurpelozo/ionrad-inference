import unittest

import numpy as np
import pandas as pd

from build_conditional_hardness_catalog_v421 import build_release_catalog


class ConditionalHardnessCatalogPolicyTests(unittest.TestCase):
    def setUp(self):
        self.hardness = ["h_test"]
        self.lines = ["LineA"]
        self.temperature = "Teff_eq_test_K"
        self.frame = pd.DataFrame(
            {
                "analysis_order": [1, 2],
                "source_row": [10, 11],
                "plate": [100, 100],
                "mjd": [50000, 50000],
                "fiber": [1, 2],
                "row_index": [0, 1],
                "object_group_id": ["a", "b"],
                "panel": ["probability_sample", "probability_sample"],
                "population_weight": [2.0, 2.0],
                "logU_q50": [-3.0, -2.5],
                "lognH_q50": [1.0, 2.0],
                "h_test_q16": [-2.0, -1.9],
                "h_test_q50": [-1.8, -1.7],
                "h_test_q84": [-1.6, -1.5],
                "h_test_kl_to_prior_nats": [0.2, 0.05],
                "h_test_variance_shrinkage": [0.3, 0.05],
                "h_test_information_gate_passed": [True, False],
                "LineA_sn": [5.0, 1.0],
                "LineA_detected": [True, False],
                "Teff_eq_test_K_q16": [40000.0, 30000.0],
                "Teff_eq_test_K_q50": [50000.0, 40000.0],
                "Teff_eq_test_K_q84": [60000.0, 50000.0],
                "Teff_eq_test_K_information_gate_passed": [True, False],
                "hardness_interpretation": ["conditional", "conditional"],
                "Teff_eq_interpretation": ["equivalent", "equivalent"],
            }
        )

    def test_non_reportable_fields_are_excluded(self):
        release = build_release_catalog(
            self.frame, self.hardness, self.lines, self.temperature
        )
        self.assertNotIn("population_weight", release.columns)
        self.assertFalse(any(column.startswith("logU_") for column in release.columns))
        self.assertFalse(any(column.startswith("lognH_") for column in release.columns))

    def test_failed_information_gate_masks_estimates(self):
        release = build_release_catalog(
            self.frame, self.hardness, self.lines, self.temperature
        )
        self.assertTrue(np.isfinite(release.loc[0, "h_test_q50"]))
        self.assertTrue(np.isnan(release.loc[1, "h_test_q50"]))
        self.assertTrue(np.isfinite(release.loc[0, "Teff_eq_test_K_q50"]))
        self.assertTrue(np.isnan(release.loc[1, "Teff_eq_test_K_q50"]))


if __name__ == "__main__":
    unittest.main()
