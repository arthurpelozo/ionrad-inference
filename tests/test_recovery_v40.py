import unittest
from pathlib import Path

import numpy as np
import yaml

from recovery_v40 import base_synthetic_row, recovery_cases
from sbc_v40 import configure_candidate


class _Artifacts:
    targets = ["OII3726_Hb", "OII3729_Hb", "OIII5007_Hb"]


class RecoveryV40Tests(unittest.TestCase):
    def test_frozen_design_has_256_cases_and_two_replicates(self):
        settings = yaml.safe_load(Path("config/recovery_v40.yaml").read_text())
        cases = recovery_cases(settings)
        self.assertEqual(len(cases), 256)
        self.assertEqual(cases[0][1].model_id, cases[1][1].model_id)
        self.assertEqual([cases[0][2], cases[1][2]], [0, 1])

    def test_oii_component_errors_produce_declared_sum_error(self):
        base = yaml.safe_load(Path("config/galaxy_v3.yaml").read_text())
        amendment = yaml.safe_load(Path("config/likelihood_v40.yaml").read_text())
        settings = yaml.safe_load(Path("config/recovery_v40.yaml").read_text())
        config = configure_candidate(base, amendment, settings)
        fluxes = np.asarray([100.0, 20.0, 30.0, 50.0])
        row = base_synthetic_row(fluxes, _Artifacts.targets, config, settings)
        combined = np.hypot(row["OII3726_err"], row["OII3729_err"])
        scaled = combined * 2.41
        self.assertTrue(np.isclose(scaled, 2.5))


if __name__ == "__main__":
    unittest.main()
