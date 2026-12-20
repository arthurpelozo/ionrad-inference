# v4.2.4 branch diagnosis: why the inferred O/H falls with stellar mass

Date: 2026-12-19. This is an exploratory diagnosis (the mass bins and branch limits were chosen after the problem had been seen). No v4.1.0, v4.2.2 or v4.2.3 file was changed.

## Decision

**The reversed O/H trend comes from the model setup and should not be read as a property of the galaxies.** Most massive galaxies have two acceptable solutions, one near 12 + log(O/H) = 7.7 and one near 9.0. Both fit the lines about equally well, and the flat prior on N/O leaves most of the posterior in the low one.

**Tying N/O to O/H changes the sign of the trend.** The rank correlation between stellar mass and O/H goes from −0.70 to +0.57 with the same line fluxes.

**There is no corrected O/H yet.** With the tied prior, the massive galaxies gather at the upper limit of the grid (9.0), and the test reuses old samples that cover that region poorly. Population results and the full catalogue remain blocked.

## The problem

In v4.2.2, the IonRad O/H was compared with three strong-line estimates for the same galaxies:

| Comparator | Galaxies | Comparator minus IonRad (median) | Spearman |
|---|---:|---:|---:|
| MPA/JHU (Tremonti et al. 2004) | 880 | +1.068 dex | −0.870 |
| O3N2 (Pettini & Pagel 2004) | 889 | +0.813 dex | −0.853 |
| N2 (Pettini & Pagel 2004) | 895 | +0.756 dex | −0.759 |

A constant offset would be a scale difference, which is common between O/H methods (Kewley & Ellison 2008). A negative rank correlation means that the galaxies are in the reverse order.

Stellar mass shows the same thing. For the 799 galaxies with a mass, the Spearman correlation between mass and IonRad O/H is −0.696. Relations based on direct temperatures (Andrews & Martini 2013, Curti et al. 2020) rise with mass.

## Two solutions per galaxy

`src/diagnose_branch_v424.py` looked for the best solution of each galaxy twice, once in a low interval (7.3 to 8.2) and once in a high interval (8.4 to 9.0). The likelihood and priors are those of v4.1.0. All 900 galaxies finished, and the search matches the best likelihood of the v4.1.0 sampler (median difference +0.08, worst −1.10).

| log M★ | Galaxies | IonRad O/H (recorded) | Best high solution | Best low solution | Direct method (AM13) | Posterior share above 8.4 |
|---|---:|---:|---:|---:|---:|---:|
| up to 9 | 82 | 8.394 | 8.662 | 8.196 | 8.433 | 49.4% |
| 9 to 9.5 | 109 | 8.154 | 8.919 | 8.047 | 8.599 | 34.0% |
| 9.5 to 10 | 235 | 7.884 | 8.969 | 7.865 | 8.696 | 9.0% |
| 10 to 10.5 | 243 | 7.712 | 8.990 | 7.715 | 8.742 | 3.0% |
| above 10.5 | 130 | 7.624 | 8.985 | 7.649 | 8.768 | 2.6% |

All values are medians. AM13 is the Andrews & Martini (2013) relation at the mass of each galaxy.

For the 373 galaxies with log M★ above 10:

- The high solution has the higher posterior density in 70% of them. The median difference (high minus low) is +0.6 in log p. In the likelihood alone it is −0.4, slightly in favour of the low solution.
- The two differ by less than 1 in log p in half of them.
- The high solution sits at the grid limit (9.0) in 57% of them.
- The median posterior share above 8.4 is only 2.9%.

So the taller peak is usually the high one, while the samples are in the low one. **The leading explanation is prior volume:** with N/O free, the low solution occupies a much larger region of parameter space, and the high one is cut off by the grid. This was not proven, because the evidence of each branch was not computed separately.

## What the two solutions look like

Medians for log M★ above 10:

| Solution | 12 + log(O/H) | log U | log(N/O) | E(B−V) | N/O minus the Nicholls et al. (2017) relation |
|---|---:|---:|---:|---:|---:|
| Low | 7.68 | −3.59 | −0.43 | 0.38 | +1.10 dex |
| High | 8.99 | −2.51 | −0.83 | 0.36 | −0.16 dex |

**The low solution needs a nitrogen excess of about 1.1 dex.** Metal-poor gas with that much nitrogen can imitate the [N II] of metal-rich gas.

**No single line decides.** The median preference per line is small. [Ar III] 7135 (0.29 in ln L) and [Ne III] 3869 (0.15) lean to the low solution, and He I 5876 (0.15) leans to the high one. [O III] 4363 is neutral (0.01).

[Ar III] and [Ne III] are the lines that BOND uses to choose between branches (Vale Asari et al. 2016), so they deserve their own test. [Ar III] is also one of the three lines whose errors have no empirical calibration in `config/galaxy_v3.yaml`.

## Test with a prior that ties N/O to O/H

`src/nitrogen_prior_reweighting_v424.py` gives new weights to the saved posterior samples. The new prior is a normal distribution around the Nicholls et al. (2017) relation, normalized at each O/H so that the prior on O/H stays flat. No new fit was run.

The widths, the primary choice (0.2 dex, total abundances) and the reported statistics were fixed before the run. The check at the two best solutions was added after it.

| Prior on N/O | Spearman (mass, O/H) | MPA/JHU minus IonRad | Spearman with MPA/JHU | O3N2 | N2 | Galaxies with at least 100 effective samples |
|---|---:|---:|---:|---:|---:|---:|
| Flat | −0.70 | +1.07 dex | −0.87 | −0.85 | −0.76 | 799 of 799 |
| Tied, 0.1 dex | +0.65 | +0.18 dex | +0.74 | +0.70 | +0.77 | 342 of 799 |
| **Tied, 0.2 dex (primary)** | **+0.57** | **+0.16 dex** | **+0.68** | **+0.65** | **+0.70** | **485 of 799** |
| Tied, 0.3 dex | +0.35 | +0.22 dex | +0.44 | +0.43 | +0.51 | 616 of 799 |

Applying the relation directly to the gas-phase values (without the dust offsets of the grid) gives +0.43 to +0.63 for the correlation with mass. Keeping only the galaxies with at least 100 effective samples gives +0.82, +0.60 and +0.23 for the three widths.

**The sample limit matters for massive galaxies.** Above log M★ = 10, 64% have fewer than 100 effective samples (and 27% have fewer than 20), because the saved samples hold few points in the high solution. The check at the two best solutions does not depend on those samples. There, the tied prior moves the median difference from +0.6 to +15 in log p, in favour of the high solution, which becomes the better one in 99% of the 373 galaxies (+7 and 96% with a width of 0.3 dex).

**The direct-temperature panel cannot choose between the two priors.** For its 65 usable targets, the O/H RMSE goes from 0.153 to 0.156 dex and the N/O RMSE from 0.070 to 0.082 dex. Only five of those targets have a known mass above log M★ = 10.

## Limits

- The tied prior assumes the relation that a free N/O was meant to test. An N/O trend obtained with it is no evidence for that relation.
- The relation was built from stellar abundances and has no stated scatter. Its authors offer it as a starting point for models.
- With the tied prior, the median O/H above log M★ = 10 is 8.90, and half of those galaxies are above 8.9. The direct relation gives 8.74 to 8.77. With the grid ending at 9.0, these values cannot be quoted as measurements.
- The flat row was recomputed from the 2,000 saved samples per galaxy. It differs from the recorded medians by 0.003 dex (median) and by 0.11 dex in the worst case.

## What follows

1. Run HII-CHI-mistry and BOND on the same spectra (already planned in `EXTERNAL_VALIDATION_DECISION_V422.md`).
2. Extend the grid above 12 + log(O/H) = 9.0 before quoting any metal-rich value.
3. Choose the N/O prior before new fits, and report the free and the tied versions side by side.
4. Test the [Ar III]/[Ne III] information separately, with calibrated [Ar III] errors.

## Files

- `runs/ionrad_v3_20260910/branch_diagnosis_v424/` (two solutions per galaxy), from `src/diagnose_branch_v424.py` and `config/branch_diagnosis_v424.yaml`
- `runs/ionrad_v3_20260910/nitrogen_prior_v424/` (reweighting), from `src/nitrogen_prior_reweighting_v424.py` and `config/nitrogen_prior_v424.yaml`
- `tests/test_nitrogen_prior_reweighting_v424.py` (10 analytic checks of the weights)

## References

- Andrews & Martini 2013, ApJ 765, 140 (doi:10.1088/0004-637X/765/2/140)
- Curti et al. 2020, MNRAS 491, 944 (doi:10.1093/mnras/stz2910)
- Kewley & Ellison 2008, ApJ 681, 1183 (doi:10.1086/587500)
- Nicholls et al. 2017, MNRAS 466, 4403 (doi:10.1093/mnras/stw3235)
- Pettini & Pagel 2004, MNRAS 348, L59 (doi:10.1111/j.1365-2966.2004.07591.x)
- Tremonti et al. 2004, ApJ 613, 898 (doi:10.1086/423264)
- Vale Asari et al. 2016, MNRAS 460, 1739 (doi:10.1093/mnras/stw971)
