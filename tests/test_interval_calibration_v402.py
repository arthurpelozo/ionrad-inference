import unittest

from interval_calibration_v402 import apply_calibration


class IntervalCalibrationV402Tests(unittest.TestCase):
    def test_applies_physical_and_derived_factors_without_moving_medians(self):
        result = {
            "parameter_names": ["oh12"],
            "q025": [7.0],
            "q16": [7.5],
            "q50": [8.0],
            "q84": [8.25],
            "q975": [8.75],
            "derived_source": {
                "q025": [-3.0],
                "q16": [-2.5],
                "q50": [-2.0],
                "q84": [-1.5],
                "q975": [-1.0],
                "information": [{"name": "h_Oplus"}],
            },
        }
        calibration = {
            "catalog_recipe": {
                "scale_factors": {
                    "oh12": {"0.68": 2.0, "0.95": 1.0},
                    "h_Oplus": {"0.68": 1.5, "0.95": 1.0},
                }
            },
            "outputs": {
                "oh12": {"kind": "physical_parameter", "support": [7.3, 9.0]},
                "h_Oplus": {
                    "kind": "derived_hardness",
                    "support": [-3.12, -0.88],
                },
            },
        }
        value = apply_calibration(result, calibration)
        self.assertEqual(value["outputs"]["oh12"]["median"], 8.0)
        self.assertEqual(
            value["outputs"]["oh12"]
            ["cross_validated_conformal_marginal_coverage_interval"]
            ["coverage68"],
            [7.3, 8.5],
        )
        self.assertEqual(
            value["outputs"]["h_Oplus"]
            ["cross_validated_conformal_marginal_coverage_interval"]
            ["coverage68"],
            [-2.75, -1.25],
        )


if __name__ == "__main__":
    unittest.main()
