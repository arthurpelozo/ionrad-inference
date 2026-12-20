import unittest
from pathlib import Path

import numpy as np
import yaml

from sbc_v40 import configure_candidate, sampler_core_valid


class SBCV40Tests(unittest.TestCase):
    def test_full_configuration_keeps_iat_and_ess_gates(self):
        base = yaml.safe_load(Path("config/galaxy_v3.yaml").read_text())
        amendment = yaml.safe_load(Path("config/likelihood_v40.yaml").read_text())
        settings = yaml.safe_load(Path("config/sbc_v40.yaml").read_text())
        configured = configure_candidate(base, amendment, settings)
        sampler = configured["inference"]["sampler"]
        self.assertEqual(sampler["minimum_postburn_tau_multiples"], 50.0)
        self.assertEqual(sampler["minimum_ess_per_parameter"], 400.0)
        self.assertEqual(sampler["maximum_steps"], 70000)

    def test_de_acceptance_is_diagnostic_not_core_gate(self):
        diagnostics = {
            "iat_ess_converged": True,
            "acceptance_fraction": 0.135,
            "tau": [100.0, 80.0],
            "ess": [500.0, 600.0],
        }
        self.assertTrue(sampler_core_valid(diagnostics, np.ones((10, 2))))

    def test_stuck_or_nonconverged_chain_is_invalid(self):
        diagnostics = {
            "iat_ess_converged": True,
            "acceptance_fraction": 0.0,
            "tau": [100.0, 80.0],
            "ess": [500.0, 600.0],
        }
        self.assertFalse(sampler_core_valid(diagnostics, np.ones((10, 2))))
        diagnostics["acceptance_fraction"] = 0.2
        diagnostics["iat_ess_converged"] = False
        self.assertFalse(sampler_core_valid(diagnostics, np.ones((10, 2))))


if __name__ == "__main__":
    unittest.main()
