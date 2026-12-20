"""Extended fail-closed sampler for rare, very long autocorrelation tails.

The proposal stream, likelihood, priors, 500-step MCMC chunks, and convergence
criteria are unchanged.  After 20,000 steps, the expensive integrated
autocorrelation calculation is performed every 2,000 steps instead of after
every chunk.  This can only delay acceptance of a converged chain by at most
1,500 steps; it cannot make a chain pass earlier than the frozen criterion.
"""

from __future__ import annotations

import emcee
import numpy as np

from inference_sampler_v33 import PreallocatedBackend
from inference_sampler_v34 import VectorizedFluxPosterior


def one_ensemble_extended(posterior, start, config, seed):
    settings = config["inference"]["sampler"]
    walkers = int(settings["walkers"])
    ndim = len(start)
    if walkers < 2 * ndim:
        raise ValueError("emcee needs at least twice as many walkers as dimensions.")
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
        raise RuntimeError(
            "Could not initialize all walkers inside physical BPASS support."
        )

    interval = int(settings["check_interval_steps"])
    minimum_steps = int(settings["minimum_steps"])
    maximum_steps = int(settings["maximum_steps"])
    dense_until = int(settings.get("dense_autocorr_checks_until_steps", 20000))
    sparse_interval = int(settings.get("late_autocorr_check_interval_steps", 2000))
    if sparse_interval % interval:
        raise ValueError(
            "Late autocorrelation interval must be a multiple of the MCMC chunk."
        )
    backend = PreallocatedBackend(maximum_steps)
    sampler = emcee.EnsembleSampler(
        walkers,
        ndim,
        posterior,
        backend=backend,
        vectorize=True,
    )
    sampler.random_state = np.random.RandomState(seed).get_state()
    state, total, converged = np.asarray(initial), 0, False
    tau = np.full(ndim, np.nan)
    autocorr_checks = 0
    while total < maximum_steps:
        count = min(interval, maximum_steps - total)
        state = sampler.run_mcmc(state, count, progress=False)
        total += count
        if total < minimum_steps:
            continue
        should_check = (
            total <= dense_until
            or total % sparse_interval == 0
            or total == maximum_steps
        )
        if not should_check:
            continue
        autocorr_checks += 1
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
                    float(settings["burn_in_tau_multiplier"])
                    * np.max(tau)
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
        "ensemble_passed": bool(converged and acceptance_ok and len(flat) > 0),
        "backend": "preallocated_vectorized_extended_v35",
        "backend_capacity_steps": maximum_steps,
        "walker_evaluation": "single_numpy_batch",
        "mcmc_chunk_steps": interval,
        "dense_autocorr_checks_until_steps": dense_until,
        "late_autocorr_check_interval_steps": sparse_interval,
        "autocorr_checks_performed": autocorr_checks,
    }
    return flat, postburn_chain, diagnostics


__all__ = ["VectorizedFluxPosterior", "one_ensemble_extended"]
