import unittest

import numpy as np

from analyze_hardness_mode_v403 import evaluate, learn_mode


class HardnessModeV403Tests(unittest.TestCase):
    def test_learned_mode_prefers_well_recovered_coordinate(self):
        rng = np.random.default_rng(4)
        truth = rng.normal(size=(500, 4))
        estimated = truth + rng.normal(size=(500, 4)) * [0.05, 0.8, 0.8, 0.8]
        weights = learn_mode(truth, estimated, 1e-6, 0)
        self.assertGreater(abs(weights[0]), max(abs(weights[1:])))
        metrics = evaluate(truth, estimated, weights)
        self.assertLess(metrics["normalized_rmse"], 0.15)


if __name__ == "__main__":
    unittest.main()
