# Controlled sampler benchmark v4.0.4

Date: 2026-10-03

## Scientific question

The frozen v4.0.3 adversarial stage completed 100/100 galaxies but only 89/100
met the numerical sampler gate. The immediate question is not whether a larger
number can be substituted after seeing the result. It is which prospectively
specified sampler can explore the same eight-dimensional posterior accurately,
including separated modes, at a feasible survey-scale cost.

The frozen v4.0.3 verdict remains unchanged. This benchmark is diagnostic and
does not authorize the production catalogue.

## Why the 120k extension was stopped

The final 70k autocorrelation estimates projected that only about five of the
eleven invalid cases were likely to finish by 120k. Several projected
requirements were 145k--402k, and order 92 also showed a 3.37-posterior-width
disagreement between independent starts. Longer sampling could therefore help
some cases but was already known not to be a general solution.

The six active extension workers were stopped before any case completed. No
v4.0.3 result was overwritten or deleted. The extension directory contains
only its manifest and diagnostic logs.

## Methods considered

1. **emcee at 120k** is retained as the cost/control baseline. Its existing
   70k trajectories provide the projected result; rerunning every slow case was
   stopped because the projection already answers whether 120k is sufficient.
2. **Nautilus** is the primary candidate. It is a neural importance nested
   sampler designed for expensive, potentially multimodal astronomical
   posteriors.
3. **dynesty** is the mature dynamic-nested-sampling reference.
4. **Parallel tempering** is reserved as a fallback if both nested samplers miss
   or disagree about modes. It multiplies likelihood cost by the temperature
   ladder and is not the first survey-scale choice.

The production dependency freeze is preserved. Extra packages are isolated in
`requirements-sampler-benchmark-v404.txt`; `requirements-v3.txt` and the frozen
v4.0.3 sampler and runner retain their recorded SHA-256 hashes.

## Smoke-test result

Both nested samplers received approximately 3,000 likelihood evaluations on a
valid control (order 72) and on the known restart-conflict case (order 92).

- Nautilus reached weighted ESS 71.3 on the control. Every posterior median was
  within 0.15 of one frozen 68% interval width, despite not reaching its short
  smoke stopping rule.
- Dynesty reached weighted ESS approximately 1 on both cases and therefore did
  not produce interpretable smoke posteriors at this budget.
- On order 92, Nautilus placed approximately 46% of equal-weight samples above
  `12+log(O/H)=8.6`. The sample shows both the low-metallicity and
  high-metallicity regions that caused the emcee restart conflict. This is the
  decisive qualitative signal from the smoke test, but its ESS of 26.9 is too
  low for a scientific posterior.

## Phase-0 comparison

The complete phase-0 test uses exactly two preregistered cases:

- order 72: already-valid control with acceptable posterior predictive and
  restart behavior;
- order 92: known multimodal/restart-conflict stress case.

Each method receives at most 120,000 likelihood evaluations, target weighted
ESS 500, and one run per case. The four jobs run in parallel. This is a method
screen, not final validation.

A method passes phase 0 only if:

1. both jobs reach their declared stopping rule and weighted ESS >= 500;
2. for order 72, all median shifts are <= 0.25 of the frozen 68% interval width;
3. for order 72, all 68% interval-width ratios are between 0.67 and 1.50;
4. for order 92, both O/H modes carry at least 5% posterior probability when
   split at `12+log(O/H)=8.6`.

The checks are implemented in `src/summarize_sampler_benchmark_v404.py`.

## Decision after phase 0

Only a passing method advances. It will then be run twice on four cases:

- order 1: expected to be rescued by a modestly longer ordinary chain;
- order 12: severe slow mixing;
- order 72: valid control;
- order 92: multimodal restart failure.

That selected-method validation raises the weighted-ESS target to 2,000 and
tests repeat-to-repeat stability. We do not run every candidate at maximum
settings, which avoids spending days on a method that already fails the
controlled screen.

## Phase-0 result

Completed on 2026-10-03. Nautilus passed every preregistered phase-0 check and
is the only method authorized to advance:

| Method | Order | Likelihood evaluations | Weighted ESS | Stopping rule | Runtime |
|---|---:|---:|---:|---|---:|
| Nautilus | 72 | 12,900 | 3,213.2 | passed | 2.2 min |
| Nautilus | 92 | 14,700 | 4,539.1 | passed | 2.5 min |
| dynesty | 72 | 120,326 | 3.9 | failed at ceiling | 2.4 min |
| dynesty | 92 | 120,367 | 3.8 | failed at ceiling | 2.4 min |

For the valid control, the largest Nautilus median displacement was only 0.041
of one frozen 68% interval width, and its interval-width ratios were
0.997--1.079. For the known multimodal case, 54.3% of the equal-weight samples
lay above `12+log(O/H)=8.6`, so neither metallicity mode was missed. The wider
intervals relative to the failed emcee aggregate are expected because Nautilus
integrated both separated regions instead of treating one restart as a valid
single-mode result.

Dynesty did not satisfy its stopping rule in either case and had too few
effective posterior samples for scientific interpretation. Raising its budget
is not justified for the next stage because Nautilus already passed at roughly
one ninth of the likelihood evaluations.

Machine-readable result:
`runs/ionrad_v3_20260910/gate_f/sampler_benchmark_v404/phase0_summary_v404.json`.

## Selected-method validation result

Completed on 2026-10-03. Nautilus was then tested twice, with independent
seeds, on orders 1, 12, 72, and 92 using 500 live points and a requested
weighted ESS of 2,000. All eight runs reached the declared stopping rule.

| Order | Evaluations, repeat 0 / 1 | Weighted ESS, repeat 0 / 1 | Maximum repeat median difference | Interval-width ratio range |
|---:|---:|---:|---:|---:|
| 1 | 22,500 / 22,500 | 7,549.5 / 7,512.3 | 0.045 pooled widths | 0.980--1.037 |
| 12 | 28,500 / 28,500 | 7,159.6 / 6,978.1 | 0.023 pooled widths | 0.968--1.028 |
| 72 | 21,500 / 21,500 | 5,581.8 / 5,733.4 | 0.034 pooled widths | 0.949--1.044 |
| 92 | 24,500 / 24,000 | 8,053.1 / 7,745.5 | 0.024 pooled widths | 0.988--1.031 |

Every repeat comparison passed the preregistered maximum median difference of
0.25 pooled 68% widths and the interval-width ratio range 0.80--1.25. On the
valid order-72 control, both runs remained consistent with the frozen v4.0.3
posterior. On multimodal order 92, the high-metallicity mode carried 56.6% and
58.7% probability in the two runs; the 2.1-percentage-point difference passed
the 10-percentage-point stability ceiling and both modes remained represented.

The conclusion is therefore specific: **Nautilus is validated as the posterior
exploration method for the next prospectively frozen IonRad model test.** This
does not retrospectively pass the v4.0.3 scientific gate and does not authorize
the full catalogue. The [O II]/[S II] residual and posterior-predictive failures
remain an independent observation-model problem.

Machine-readable result:
`runs/ionrad_v3_20260910/gate_f/sampler_benchmark_v404/selected_validation/selected_validation_summary_v404.json`.

## What no sampler change can fix

The v4.0.3 posterior-predictive gate failed independently: 22/89 sampler-valid
stress cases had extreme Bayesian p-values, with systematic residual structure
most clearly involving [O II] and [S II]. Better posterior exploration cannot
turn an inadequate spectrum/error model into an adequate one. Even if phase 0
selects a faster robust sampler, publication authorization still requires the
separate observational/physical correction path documented in
`EXACT_STAGE100_V403_DECISION.md`.

## Literature basis

- [emcee autocorrelation guidance](https://emcee.readthedocs.io/en/stable/tutorials/autocorr/)
- [Vehtari et al. 2021: rank-normalized R-hat and ESS](https://doi.org/10.1214/20-BA1221)
- [Speagle 2020: dynesty](https://doi.org/10.1093/mnras/staa278)
- [Lange 2023: Nautilus](https://doi.org/10.1093/mnras/stad2441)
- [Earl & Deem 2005: parallel tempering](https://doi.org/10.1039/B509983H)

## Commands

Start:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_sampler_benchmark_phase0_v404.ps1
```

Monitor at any time:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\status_sampler_benchmark_phase0_v404.ps1
```

Summarize after all four jobs complete:

```powershell
.\.venv\Scripts\python.exe src\summarize_sampler_benchmark_v404.py
```
