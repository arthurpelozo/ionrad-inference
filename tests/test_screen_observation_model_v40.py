import unittest

import pandas as pd

from screen_observation_model_v40 import (
    select_probability_cases,
    summarize,
    validate_preregistered_values,
)


class ScreenObservationModelV40Tests(unittest.TestCase):
    def test_summary_keeps_panels_separate(self):
        records = []
        for panel, value in (("stress", 4.0), ("probability", 1.0)):
            records.append(
                {
                    "candidate": "a",
                    "panel": panel,
                    "status": "success",
                    "nominal_reduced_quadratic_at_map": value,
                    "reference_tail_probability_at_map_not_a_posterior_pvalue": 0.5,
                    "residual_names": ["Hb"],
                    "standardized_residuals_at_map": [value],
                }
            )
        result = summarize(records)["a"]["panels"]
        self.assertEqual(result["stress"]["median_nominal_reduced_quadratic_at_map"], 4.0)
        self.assertEqual(result["probability"]["median_nominal_reduced_quadratic_at_map"], 1.0)

    def test_preregistered_values_must_lie_inside_audit_intervals(self):
        amendment = {
            "common_amendments": {
                "hbeta_equivalent_width_correction_angstrom": 0.35,
                "calibration_log_wavelength_tilt_sigma": 0.084,
                "formal_error_scale_overrides": {"ArIII7135_Hb": 1.3},
                "combined_likelihood_lines": {
                    "OII3727sum_Hb": {"formal_error_scale": 2.41}
                },
            }
        }
        audit = {
            "published_Hbeta_correction_on_repeat_pairs": {
                "coefficient_angstrom": 0.35
            },
            "doublets": {"OII": {
                "summed_flux_effective_scale_cluster_bootstrap_95pct_interval": [2.2, 2.5]
            }},
            "line_over_Hbeta_repeat_diagnostics": {"ArIII7135_Hb": {
                "fitted_scale_cluster_bootstrap_95pct_interval": [1.1, 1.5]
            }},
            "wavelength_correlated_calibration_tilt": {
                "cluster_bootstrap_95pct_interval": [0.07, 0.09]
            },
        }
        validate_preregistered_values(amendment, audit)
        amendment["common_amendments"]["calibration_log_wavelength_tilt_sigma"] = 0.2
        with self.assertRaises(RuntimeError):
            validate_preregistered_values(amendment, audit)

    def test_probability_panel_uses_frozen_design_label_and_fails_closed(self):
        frame = pd.DataFrame(
            {"panel": ["probability_sample", "certainty_stress"], "row_index": [2, 3]}
        )
        selected = select_probability_cases(frame, 1, 7)
        self.assertEqual(selected.row_index.tolist(), [2])
        with self.assertRaises(RuntimeError):
            select_probability_cases(frame, 2, 7)


if __name__ == "__main__":
    unittest.main()
