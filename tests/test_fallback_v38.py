import unittest
from pathlib import Path

import fallback_recovery_v38


class FinalFallbackRuntimeTests(unittest.TestCase):
    def test_extension_changes_only_runtime_controls(self):
        config, settings, _, _, _ = fallback_recovery_v38.load_context(
            Path("config/galaxy_v3.yaml"), Path("config/fallback_v38.yaml")
        )
        sampler = config["inference"]["sampler"]
        self.assertEqual(sampler["maximum_steps"], 800000)
        self.assertEqual(sampler["dense_autocorr_checks_until_steps"], 20000)
        self.assertEqual(sampler["late_autocorr_check_interval_steps"], 5000)
        self.assertEqual(settings["parallel_workers"], 1)
        self.assertEqual(settings["eligible_case_ids"], [79, 216])
        self.assertEqual(settings["sampler"]["moves"][0]["name"], "DEMove")


if __name__ == "__main__":
    unittest.main()
