import unittest
from pathlib import Path

import yaml

from freeze_scope_v403 import freeze


class FreezeScopeV403Tests(unittest.TestCase):
    def test_real_frozen_scope_preserves_failures_and_demotes_density(self):
        result = freeze(Path("config/scientific_scope_v403.yaml"))
        self.assertTrue(result["scientific_scope_frozen"])
        self.assertTrue(result["preserved_failures"]["v402_global_out_of_family_gate"])
        self.assertEqual(
            result["reporting_scope"]["model_dependent_diagnostics"], ["lognH"]
        )
        self.assertNotIn(
            "lognH", result["reporting_scope"]["robust_primary_parameters"]
        )
        self.assertFalse(result["authorization"]["full_catalog"])


if __name__ == "__main__":
    unittest.main()
