import unittest

import numpy as np

from inference_v40 import candidate_config, projection_matrix


class InferenceV40Tests(unittest.TestCase):
    def test_projection_sums_declared_members(self):
        matrix = projection_matrix([[2, 5], [7]], [2, 5, 7])
        np.testing.assert_allclose(matrix @ np.asarray([3.0, 4.0, 9.0]), [7.0, 9.0])

    def test_student_t_candidate_preserves_covariance_convention(self):
        base = {
            "inference": {
                "formal_error_scale_by_line": {"Hg_Hb": 1.0, "Hd_Hb": 1.0, "ArIII7135_Hb": 1.0}
            }
        }
        amendment = {
            "common_amendments": {
                "formal_error_scale_overrides": {"Hg_Hb": 1.882, "Hd_Hb": 1.882, "ArIII7135_Hb": 1.3},
                "calibration_log_wavelength_tilt_sigma": 0.084,
                "diagnostic_only_lines": ["Hd_Hb"],
                "combined_likelihood_lines": {},
            },
            "candidates": {
                "robust": {
                    "likelihood_family": "student_t",
                    "degrees_of_freedom": 5.0,
                    "covariance_parameterization": "preserve_configured_variance",
                }
            },
        }
        value = candidate_config(base, amendment, "robust")
        self.assertEqual(value["inference"]["likelihood_family"], "student_t")
        self.assertEqual(value["inference"]["student_t_covariance_parameterization"], "preserve_configured_variance")
        self.assertAlmostEqual(value["inference"]["formal_error_scale_by_line"]["Hg_Hb"], 1.882)


if __name__ == "__main__":
    unittest.main()
