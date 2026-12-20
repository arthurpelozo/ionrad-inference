"""Memory-stable sampler implementation for the v3.3 SBC continuation.

The frozen sampler calls ``run_mcmc`` in 500-step convergence-check chunks.
The default in-memory emcee backend reallocates its full arrays for every
chunk.  This module preallocates the declared maximum chain length once while
leaving proposals, random states, convergence checks, and retained samples
unchanged.
"""

from __future__ import annotations

import emcee
import numpy as np


class PreallocatedBackend(emcee.backends.Backend):
    """An emcee memory backend with a fixed, bounded allocation."""

    def __init__(self, capacity: int, dtype=None):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        super().__init__(dtype=dtype)

    def reset(self, nwalkers, ndim):
        self.nwalkers = int(nwalkers)
        self.ndim = int(ndim)
        self.iteration = 0
        self.accepted = np.zeros(self.nwalkers, dtype=self.dtype)
        self.chain = np.empty(
            (self.capacity, self.nwalkers, self.ndim), dtype=self.dtype
        )
        self.log_prob = np.empty(
            (self.capacity, self.nwalkers), dtype=self.dtype
        )
        self.blobs = None
        self.random_state = None
        self.initialized = True

    def grow(self, ngrow, blobs):
        self._check_blobs(blobs)
        required = self.iteration + int(ngrow)
        if required > self.capacity:
            raise RuntimeError(
                f"Sampler requested {required} steps beyond preallocated "
                f"capacity {self.capacity}."
            )
        if blobs is not None and self.blobs is None:
            dtype = np.dtype((blobs.dtype, blobs.shape[1:]))
            self.blobs = np.empty(
                (self.capacity, self.nwalkers), dtype=dtype
            )


def one_ensemble_preallocated(posterior, start, config, seed):
    """Frozen v3.1 ensemble logic with only backend allocation changed."""

    settings = config["inference"]["sampler"]
    walkers = int(settings["walkers"])
    ndim = len(start)
    rng = np.random.default_rng(seed)
    span = posterior.bounds[:, 1] - posterior.bounds[:, 0]
    initial = []
    attempts = 0
    while len(initial) < walkers and attempts < walkers * 1000:
        proposal = np.clip(
            start + rng.normal(0, 0.015 * span),
            posterior.bounds[:, 0] + 1e-8 * span,
            posterior.bounds[:, 1] - 1e-8 * span,
        )
        if np.isfinite(posterior.log_prior(proposal)):
            initial.append(proposal)
        attempts += 1
    if len(initial) != walkers:
        raise RuntimeError("Could not initialize all walkers inside physical BPASS support.")

    interval = int(settings["check_interval_steps"])
    minimum_steps = int(settings["minimum_steps"])
    maximum_steps = int(settings["maximum_steps"])
    backend = PreallocatedBackend(maximum_steps)
    sampler = emcee.EnsembleSampler(
        walkers,
        ndim,
        posterior,
        backend=backend,
    )
    # Match the frozen emcee proposal sequence exactly.
    sampler.random_state = np.random.RandomState(seed).get_state()
    state, total, converged = np.asarray(initial), 0, False
    tau = np.full(ndim, np.nan)
    while total < maximum_steps:
        count = min(interval, maximum_steps - total)
        state = sampler.run_mcmc(state, count, progress=False)
        total += count
        if total < minimum_steps:
            continue
        try:
            tau = sampler.get_autocorr_time(tol=0)
        except emcee.autocorr.AutocorrError:
            continue
        burn = int(
            np.ceil(float(settings["burn_in_tau_multiplier"]) * np.max(tau))
        )
        postburn = total - burn
        multiples_ok = np.all(
            postburn
            >= float(settings["minimum_postburn_tau_multiples"]) * tau
        )
        ess = walkers * postburn / tau
        if multiples_ok and np.all(
            ess >= float(settings["minimum_ess_per_parameter"])
        ):
            converged = True
            break

    acceptance = float(np.mean(sampler.acceptance_fraction))
    if np.isfinite(tau).all():
        burn = min(
            int(
                np.ceil(
                    float(settings["burn_in_tau_multiplier"]) * np.max(tau)
                )
            ),
            max(total - 1, 0),
        )
        ess = walkers * max(total - burn, 0) / tau
    else:
        burn, ess = max(total // 2, 0), np.full(ndim, np.nan)
    flat = sampler.get_chain(discard=burn, flat=True)
    postburn_chain = sampler.get_chain(discard=burn, flat=False)
    acceptance_ok = (
        float(settings["minimum_acceptance_fraction"])
        <= acceptance
        <= float(settings["maximum_acceptance_fraction"])
    )
    diagnostics = {
        "steps": total,
        "burn_in": burn,
        "tau": tau.tolist(),
        "ess": ess.tolist(),
        "acceptance_fraction": acceptance,
        "iat_ess_converged": converged,
        "acceptance_passed": acceptance_ok,
        "ensemble_passed": bool(
            converged and acceptance_ok and len(flat) > 0
        ),
        "backend": "preallocated_memory_v33",
        "backend_capacity_steps": maximum_steps,
    }
    return flat, postburn_chain, diagnostics


__all__ = ["PreallocatedBackend", "one_ensemble_preallocated"]
