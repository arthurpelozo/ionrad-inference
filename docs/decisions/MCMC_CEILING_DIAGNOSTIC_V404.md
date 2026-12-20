# MCMC ceiling diagnostic v4.0.4

Date: 2026-10-03

## Question

Did the fixed ceiling of 70,000 steps cause otherwise acceptable IonRad
posteriors to fail the v4.0.3 stage-100 sampler gate?

The answer is likely **yes for a subset, but not for every failure**. This is
tested in a separate diagnostic run. The frozen v4.0.3 result remains 89/100
sampler-valid and is never overwritten or retrospectively rescued.

## Statistical basis

The exact workflow requires 50 post-burn integrated autocorrelation times for
every parameter and at least 400 effective samples. The `emcee` documentation
states that chains longer than approximately 50 autocorrelation times are often
sufficient for its ensemble sampler, while emphasizing that convergence cannot
be guaranteed by one scalar diagnostic. Thus the factor of 50 is defensible;
70,000 is only a computational ceiling, not a scientific convergence criterion.

The extension also retains two independently initialized ensembles. Vehtari et
al. show why multiple chains, rank-normalized split R-hat, bulk/tail ESS, and
rank plots are preferable to reliance on a traditional single convergence
summary. The present ensemble structure does not permit treating the 48 coupled
walkers as 48 independent chains, so agreement between the two independent
ensembles remains essential.

For genuinely multimodal cases, longer ordinary chains may remain inefficient.
Parallel tempering and dynamic nested sampling are established alternatives for
mode-separated or strongly curved posteriors, including astronomical inference.

References:

- [emcee autocorrelation and convergence documentation](https://emcee.readthedocs.io/en/stable/tutorials/autocorr/)
- [Foreman-Mackey et al. 2019, emcee v3](https://arxiv.org/abs/1911.07688)
- [Vehtari et al. 2021, rank-normalized R-hat and ESS](https://doi.org/10.1214/20-BA1221)
- [Earl & Deem 2005, parallel tempering](https://doi.org/10.1039/B509983H)
- [Speagle 2020, dynamic nested sampling in astronomy](https://doi.org/10.1093/mnras/staa278)

## Projection from the completed 70k chains

The approximate step requirement below is `53 * maximum_tau`: three maximum
autocorrelation times for burn-in plus 50 for retained sampling. It assumes the
final 70k estimate of tau remains stable, which is exactly what the new run will
test.

| Analysis order | Stress regime | Approximate requirement | Interpretation |
|---:|---|---:|---|
| 0 | EW near 14 A | 180k | consistent restarts; not expected at 120k |
| 1 | EW near 14 A | 87k | expected to recover at 120k |
| 2 | EW near 14 A | 110k | expected to recover at 120k |
| 4 | EW near 14 A | 82k | expected to recover at 120k |
| 7 | EW near 14 A | 336k | severe slow mixing |
| 12 | BPT boundary | 402k | severe slow mixing |
| 15 | BPT boundary | 87k | expected to recover at 120k |
| 22 | primary S/N near 5 | 154k | likely needs more than 120k |
| 23 | primary S/N near 5 | 145k | likely needs more than 120k |
| 85 | high [S II] ratio | 90k | expected to recover at 120k |
| 92 | extreme negative weak line | 374k plus restart conflict | longer chain alone is not an adequate remedy |

If tau remains stable, a 120k ceiling should recover about five cases, which
would have yielded approximately 94/100 sampler-valid under a prospectively
specified future runtime. A ceiling near 180k might recover about eight, but the
three most difficult cases would remain unresolved and runtime would increase
substantially.

## Frozen diagnostic experiment (stopped)

- Configuration: `config/ceiling_extension_120k_v404.yaml`
- Cases: all 11 v4.0.3 sampler-invalid targets, not a favorable subset
- Ensembles: two independent ensembles per target
- Walkers: 48
- Maximum: 120,000 steps
- Unchanged gates: 50 post-burn tau multiples, ESS >= 400, restart distance <=
  0.5 posterior widths
- New diagnostic: the estimated tau trajectory is saved at every convergence
  checkpoint
- Output: `runs/ionrad_v3_20260910/gate_f/ceiling_extension_120k_v404`

This was a computational sensitivity experiment, not a new publication gate.
It was started and then deliberately stopped on 2026-10-03 before any case
completed. The final 70k tau projections already showed that 120k would recover
only a subset and would leave the slowest/multimodal cases unresolved. Six
workers were terminated cleanly; the frozen v4.0.3 outputs were not changed.
The replacement controlled comparison is documented in
`SAMPLER_BENCHMARK_V404.md`.

## Decision after completion

Increasing the ceiling is supported for a future frozen runtime only when all
of the following hold:

1. the case reaches the unchanged 50-tau and ESS criteria;
2. independent ensembles remain mutually consistent;
3. the tau trajectory stabilizes instead of rising with chain length;
4. posterior medians and widths are stable relative to the 70k run;
5. posterior-predictive adequacy passes independently.

The last requirement is crucial. More steps can improve numerical exploration,
but cannot repair the v4.0.3 spectral-model problems: the 24.7% extreme
posterior-predictive fraction and systematic [O II]/[S II] residuals require a
separate physical/observational response.
