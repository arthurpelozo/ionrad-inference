import unittest

from runtime_v39 import manifest_hashes
from selection_forward_v39 import bootstrap_spearman, stable_seed


class RuntimeV39Tests(unittest.TestCase):
    def test_missing_manifest_member_is_explicit(self):
        values = manifest_hashes(["this/file/does/not/exist"])
        self.assertIsNone(values["this/file/does/not/exist"])

    def test_case_seed_does_not_depend_on_resume_order(self):
        self.assertEqual(stable_seed("rho_0_case_1", 7), stable_seed("rho_0_case_1", 7))
        self.assertNotEqual(stable_seed("rho_0_case_1", 7), stable_seed("rho_0_case_2", 7))

    def test_bootstrap_spearman_preserves_perfect_monotonicity(self):
        values = __import__("numpy").arange(20.0)
        interval = bootstrap_spearman(values, values, seed=1, draws=100)
        self.assertAlmostEqual(interval[0], 1.0)
        self.assertAlmostEqual(interval[1], 1.0)


if __name__ == "__main__":
    unittest.main()
