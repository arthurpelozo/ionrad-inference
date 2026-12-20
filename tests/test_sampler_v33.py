import sys
import unittest
from pathlib import Path

import emcee
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inference_sampler_v33 import PreallocatedBackend


class SamplerV33Tests(unittest.TestCase):
    def test_preallocated_backend_is_exact_and_does_not_reallocate(self):
        rng = np.random.default_rng(123)
        initial = rng.normal(size=(20, 4))

        def log_probability(value):
            return -0.5 * np.dot(value, value)

        reference = emcee.EnsembleSampler(20, 4, log_probability)
        reference.random_state = np.random.RandomState(777).get_state()
        reference_state = initial.copy()
        for _ in range(4):
            reference_state = reference.run_mcmc(
                reference_state, 50, progress=False
            )

        backend = PreallocatedBackend(200)
        amended = emcee.EnsembleSampler(
            20, 4, log_probability, backend=backend
        )
        amended.random_state = np.random.RandomState(777).get_state()
        amended_state = initial.copy()
        allocation_id = id(backend.chain)
        for _ in range(4):
            amended_state = amended.run_mcmc(
                amended_state, 50, progress=False
            )
            self.assertEqual(id(backend.chain), allocation_id)

        self.assertTrue(
            np.array_equal(reference.get_chain(), amended.get_chain())
        )
        self.assertTrue(
            np.array_equal(reference.get_log_prob(), amended.get_log_prob())
        )
        self.assertTrue(
            np.array_equal(
                reference.acceptance_fraction,
                amended.acceptance_fraction,
            )
        )

    def test_preallocated_backend_fails_closed_beyond_capacity(self):
        backend = PreallocatedBackend(10)
        backend.reset(4, 2)
        with self.assertRaises(RuntimeError):
            backend.grow(11, None)


if __name__ == "__main__":
    unittest.main()
