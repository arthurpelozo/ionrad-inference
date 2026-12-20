import unittest

import numpy as np

from accelerated_posterior_v412 import decode_targets, encode_targets, tail_weights


class AcceleratedV412Tests(unittest.TestCase):
    def test_quantile_spacing_roundtrip(self):
        values = np.asarray(
            [[7.5, 7.8, 8.0, 8.3, 8.8, -1.5, -1.2, -1.0, -0.7, -0.4, 0.0, 0.1, 0.2, 0.4, 0.8]]
        )
        np.testing.assert_allclose(
            decode_targets(encode_targets(values)), values, atol=1e-12
        )

    def test_decoding_always_orders_quantiles(self):
        rng = np.random.default_rng(4)
        decoded = decode_targets(rng.normal(size=(50, 15))).reshape(50, 3, 5)
        self.assertTrue(np.all(np.diff(decoded, axis=2) > 0))

    def test_tail_weights_are_positive_and_normalized(self):
        base = np.linspace(0.0, 1.0, 40)[:, None]
        values = np.tile(base, (1, 15)).reshape(40, 3, 5)
        values.sort(axis=2)
        weights = tail_weights(values.reshape(40, 15), True)
        self.assertTrue(np.all(weights > 0))
        self.assertAlmostEqual(float(np.mean(weights)), 1.0)


if __name__ == "__main__":
    unittest.main()
