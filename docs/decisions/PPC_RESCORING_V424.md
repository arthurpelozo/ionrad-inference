# v4.2.4 posterior predictive check, re-scored

Date: 2026-12-19. This note corrects a resolution problem in the recorded fit-quality check of v4.1.0 and v4.2.3. The recorded files were not changed.

## Decision

**The frozen criterion passes with both versions of the check.** It asks for at least 90% of the 900 probability-panel galaxies inside [0.01, 0.99]:

| Version | Galaxies inside | Result |
|---|---:|---|
| Recorded (64 replicates) | 900 of 900 (100%) | passes |
| Re-scored | 898 of 900 (99.8%) | passes |

**The auroral panel fits worse than the recorded check could show.** 11 of its 72 galaxies have p < 0.01, and 7 have p < 0.001. This panel never had a pass limit, so the result is descriptive and no galaxy was removed.

**Passing says little about O/H.** Of the 373 galaxies with log M★ above 10, 372 pass. Those are the galaxies whose O/H is about 1 dex below the external scales (`BRANCH_DIAGNOSIS_V424.md`).

## What was wrong

The recorded p-value is (1 + number of replicates at least as extreme as the data) / 65, from 64 replicates. Its smallest possible value is 1/65 = 0.0154, which is above the lower limit of 0.01. The lower side of the check could never fail.

Twelve galaxies sit exactly at that floor (2 in the probability panel and 10 in the auroral panel).

## How it was re-scored

The method, the seed and the control galaxies were fixed in `config/ppc_rescore_v424.yaml` before the run.

The recorded check draws Gaussian replicates with the covariance of the likelihood. For such replicates, the test statistic follows a χ² distribution with one degree of freedom per fitted flux. The p-value of each posterior draw is then exact, and it was averaged over 400 draws per galaxy.

Two checks support it. With 4,000 simulated replicates per galaxy, the result agrees within 0.026. The statistic itself was rebuilt from the saved samples and matches the recorded one (median ratio 0.998 and 1.000 for the two panels).

## Galaxies below 0.01

| Panel | Order | Recorded p | Re-scored p | Reduced statistic | Worst line | Residual |
|---|---:|---:|---:|---:|---|---:|
| Probability | 356 | 0.015 | 2.0 × 10⁻³ | 2.7 | [S II] 6731 | +2.7σ |
| Probability | 681 | 0.015 | 3.9 × 10⁻³⁴ | 16.2 | [Ar III] 7135 | −11.6σ |
| Auroral | 12 | 0.015 | 7.3 × 10⁻⁴ | 2.9 | [O III] 4363 | +4.3σ |
| Auroral | 18 | 0.015 | 4.6 × 10⁻¹⁷ | 9.0 | [O III] 4363 | +8.5σ |
| Auroral | 19 | 0.015 | 6.0 × 10⁻³ | 2.4 | [O III] 4363 | +3.2σ |
| Auroral | 21 | 0.015 | 2.1 × 10⁻⁵ | 3.8 | He I 5876 | −4.1σ |
| Auroral | 23 | 0.015 | 2.2 × 10⁻⁴ | 3.2 | He I 5876 | +3.5σ |
| Auroral | 36 | 0.015 | 6.1 × 10⁻⁴ | 3.0 | He I 5876 | +2.8σ |
| Auroral | 48 | 0.015 | 5.1 × 10⁻³ | 2.5 | He I 5876 | +2.9σ |
| Auroral | 58 | 0.015 | 3.3 × 10⁻⁴ | 3.2 | He I 5876 | +4.5σ |
| Auroral | 61 | 0.015 | 4.4 × 10⁻³ | 2.5 | He I 5876 | +3.4σ |
| Auroral | 67 | 0.031 | 7.0 × 10⁻³ | 2.4 | He I 5876 | +3.4σ |
| Auroral | 68 | 0.015 | 1.7 × 10⁻⁵ | 3.8 | He I 5876 | +5.2σ |

The residual of each line is computed given the other fitted lines, and its sign is data minus model.

**Order 681 is an input problem.** Its catalogue flux for [Ar III] 7135 is −12.5 ± 0.7, and no emission model can give a significantly negative flux. In the selected sample, 32 of 179,858 spectra have at least one line below −5 formal errors.

**Orders 12, 18, 19 and 21 also have no direct temperature.** They are four of the seven targets discussed in `AURORAL_VALIDATION_DECISION_V423.md`.

**A poor fit did not mean a poor O/H here.** The other seven auroral cases have a direct value, and their O/H scatter around it is 0.033 dex (seven targets are too few for a conclusion).

The 24 control comparisons (two galaxies of similar signal to noise for each galaxy at the floor) have no p-value below 0.01. The lowest is 0.016.

## Residuals by line

Galaxies with a residual beyond 2σ, and the median residual:

| Line | Auroral panel | Median | Probability panel | Median |
|---|---:|---:|---:|---:|
| He I 5876 | 24 of 71 | +1.20σ | 38 of 899 | −0.30σ |
| [O III] 4363 | 14 of 72 | +0.12σ | 22 of 899 | +0.13σ |
| [Ne III] 3869 | 8 of 72 | +0.55σ | 3 of 899 | −0.06σ |
| [Ar III] 7135 | 3 of 64 | +0.38σ | 9 of 892 | −0.02σ |

**He I 5876 is brighter than the model in the auroral panel.** The median residual grows with excitation (+0.4σ, +1.5σ and +2.2σ from the lowest to the highest [O III]/Hβ tertile). The cause was not identified. The helium abundance of the grid, the stellar absorption under the line and its measurement are the first things to check.

## Limits

The probability panel is far from a uniform distribution of p-values (its median is 0.60, and only 4 of 900 are below 0.05). This is expected. The check uses the same data twice, and the likelihood includes a model-error term that absorbs part of the misfit. A pass means that the model can reproduce the fluxes, and it does not validate the parameters.

## What follows

1. Use the exact p-value in future runs. It needs no simulated replicates.
2. Flag lines with a significantly negative flux before any new fit.
3. Check He I 5876 in high-excitation galaxies before helium lines are given more weight.

## Files

- `runs/ionrad_v3_20260910/ppc_rescore_v424/` (summary, one row per galaxy and figure), from `src/ppc_rescore_v424.py` and `config/ppc_rescore_v424.yaml`
