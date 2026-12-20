import unittest
from pathlib import Path

import numpy as np
import yaml

from sbc_pilot_v40 import configure_candidate


class SBCPilotV40Tests(unittest.TestCase):
    def test_sampler_configuration_keeps_declared_convergence_gates(self):
        base = yaml.safe_load(Path("config/galaxy_v3.yaml").read_text(encoding="utf-8"))
        amendment = yaml.safe_load(
            Path("config/likelihood_v40.yaml").read_text(encoding="utf-8")
        )
        settings = yaml.safe_load(
            Path("config/sbc_pilot_v40.yaml").read_text(encoding="utf-8")
        )
        configured = configure_candidate(
            base, amendment, "corrected_gaussian", settings
        )
        sampler = configured["inference"]["sampler"]
        self.assertEqual(sampler["minimum_postburn_tau_multiples"], 50.0)
        self.assertEqual(sampler["minimum_ess_per_parameter"], 400.0)
        self.assertEqual(sampler["maximum_steps"], 70000)
        self.assertTrue(np.isclose(sampler["minimum_acceptance_fraction"], 0.15))


if __name__ == "__main__":
    unittest.main()
