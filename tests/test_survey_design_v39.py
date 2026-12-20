import unittest

import numpy as np

from prepare_survey_v39 import clean_context_variable, stable_uniform, weighted_ks


class SurveyDesignTests(unittest.TestCase):
    def test_hash_order_is_reproducible(self):
        first = [stable_uniform(value, 123) for value in range(10)]
        second = [stable_uniform(value, 123) for value in range(10)]
        self.assertEqual(first, second)
        self.assertEqual(len(set(first)), len(first))

    def test_weighted_ks_is_zero_for_identical_empirical_distribution(self):
        values = np.asarray([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(weighted_ks(values, values, np.ones(4)), 0.0)

    def test_context_sentinels_are_masked(self):
        values = np.array([-np.inf, -1.0, 9.5, 12.0, 99.0])
        cleaned = clean_context_variable("total_logMstar", values)
        self.assertTrue(np.isnan(cleaned[[0, 1, 4]]).all())
        np.testing.assert_allclose(cleaned[[2, 3]], [9.5, 12.0])


if __name__ == "__main__":
    unittest.main()
