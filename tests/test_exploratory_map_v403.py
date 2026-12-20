import unittest

import numpy as np

from exploratory_map_v403 import (
    record_to_flat,
    weighted_quantile,
    weighted_spearman,
)


class ExploratoryMapV403Tests(unittest.TestCase):
    def test_weighted_statistics_respect_design_weights(self):
        quantiles = weighted_quantile([0.0, 10.0], [9.0, 1.0], [0.5])
        self.assertLess(quantiles[0], 5.0)
        self.assertAlmostEqual(
            weighted_spearman([1, 2, 3], [3, 2, 1], [1, 1, 1]), -1.0
        )

    def test_flat_record_flags_primary_boundary_without_reporting_intervals(self):
        record = {
            "status": "success",
            "design": {"analysis_order": 0, "row_index": 3},
            "parameter_names": [
                "oh12",
                "logU",
                "logNO",
                "lognH",
                "source_logAgeYr",
                "stellar_logZ_absolute",
                "ebv",
                "log_flux_scale",
            ],
            "map": [8.2, -3.0, -1.0, 2.0, 7.0, -3.0, 0.2, 2.0],
            "fractional_boundary_distance_by_parameter": {
                "oh12": 0.005,
                "logU": 0.2,
                "logNO": 0.2,
                "lognH": 0.2,
                "source_logAgeYr": 0.2,
                "stellar_logZ_absolute": 0.2,
                "ebv": 0.2,
                "log_flux_scale": 0.2,
            },
        }
        flat = record_to_flat(record, 0.01)
        self.assertTrue(flat["any_primary_parameter_near_boundary"])
        self.assertEqual(flat["map_oh12"], 8.2)
        self.assertFalse(any("q16" in key or "q84" in key for key in flat))


if __name__ == "__main__":
    unittest.main()
