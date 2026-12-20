import unittest

from systematic_recovery_v402 import case_seed, truth_and_variant


class SystematicRecoveryV402Tests(unittest.TestCase):
    def test_case_seed_is_stable_and_case_specific(self):
        self.assertEqual(case_seed(10, "a06_dust0"), case_seed(10, "a06_dust0"))
        self.assertNotEqual(case_seed(10, "a06_dust0"), case_seed(10, "a07_dust0"))

    def test_mixture_truth_uses_truth_prefix_and_declared_nuisance_values(self):
        task = {
            "case_kind": "mixture",
            "row": {
                "truth_oh12": 8.2,
                "truth_logU": -2.8,
                "truth_logNO": -1.1,
                "truth_lognH": 2.0,
                "truth_source_logAgeYr": 6.5,
                "truth_stellar_logZ_absolute": -2.0,
                "family": "dig",
                "secondary_hbeta_fraction": 0.2,
            },
        }
        settings = {"synthetic_observation": {"ebv": 0.2, "log_flux_scale": 2.0}}
        truth, variant = truth_and_variant(task, settings)
        self.assertEqual(truth["oh12"], 8.2)
        self.assertEqual(truth["ebv"], 0.2)
        self.assertEqual(variant, "dig_f0.20")


if __name__ == "__main__":
    unittest.main()
