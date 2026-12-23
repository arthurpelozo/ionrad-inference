# v4.2.4 matched comparison with HII-CHI-mistry

Date: 2026-12-22. Exploratory. The statistics and reading rules were fixed in `config/hcm_comparison_v424.yaml` before any HCm output existed. Its `design_history` lists every change to the first draft, all made before the first HCm run, and the comparison used the same file, byte for byte. No earlier result file was changed.

## Decision

**The frozen two-way rule reads "high solution supported", but the other checks fixed before the run show that this answer comes from HCm's own O/H–log U template. HCm does not choose between the two IonRad solutions.**

- In R1 (HCm as normally used, BPASS models), O/H rises with stellar mass: Spearman +0.60 (95% interval 0.55 to 0.65), against −0.69 for IonRad on the same 798 galaxies. 96% of the massive galaxies are nearer the IonRad high solution than the low one. R3 (POPSTAR models) gives the same result, and the setup check on the auroral panel passed.
- The same massive galaxies sit at log U ≈ −3.3, inside the band the template allows at high O/H. Only 3.5% have a log U nearer the high solution's (−2.5) than the low one's (−3.6). By the rule written before the run, this is reported as the template's O/H–U relation, not as support for the IonRad high solution as a whole.
- Without the template (R2), HCm compresses O/H around 8.2 whatever the mass (Spearman −0.10). The medians are 8.27 below log M★ = 9, 8.25 from 9 to 10 and 8.23 above 10, and 88% of the galaxies lie between 8.0 and 8.5. Pérez-Montero (2014) found the same for the full grid without an auroral line. For 94% of the massive galaxies the value is within 0.2 dex of neither IonRad solution, so R2 carries no branch information. Formally R2 is "inconclusive". It fell two galaxies short (74.5% against 75%) of "low solution supported", which would have triggered the prior-dependence rule.

**What the comparison shows instead.** For galaxies without a temperature diagnostic, these lines do not set the sign of the O/H–mass relation; an assumed relation does. HCm's O/H–U template and IonRad's tied N/O prior (the v4.2.4 test) both give O/H rising with mass, and neither code finds that without one. Where a temperature diagnostic exists, HCm matches the direct method closely (median +0.02 dex, RMSE 0.07 on 65 auroral galaxies; IonRad has RMSE 0.15 on the same galaxies).

**There is still no corrected IonRad O/H.** Population results and the full catalogue remain on hold.

## What was run

- HCm v6.3 from the IAA-CSIC page (Pérez-Montero 2014), downloaded on 2026-12-22 (9,817,176 bytes, SHA-256 `edb3e540…c6b874`). The script ran byte-identical (`7d4fa085…0543aa`) through `src/hcm_wrapper_v424.py`, which answers its prompts from a task file, seeds numpy and stops on any prompt it did not expect. The comparison code was final before the first HCm output: every task and the summary record the same hash (`ABD38DDD…`). The plan shows an earlier one (`772D8340…`), because the lines that save this hash in each task were added between the plan and the pilot.
- Inputs: the fluxes and errors that IonRad fitted, for the 900 probability-panel and 72 auroral-panel galaxies, corrected with the Balmer decrement (CCM89, R_V = 3.1, intrinsic Hα/Hβ = 2.86, E(B−V) in [0, 1.5]). A line enters when F/σ ≥ 3. [S II] enters as the 6717+6731 sum (`SII_6725`, the label HCm reads), with an error that counts the shared Hβ and attenuation terms once.
- R1: BPASS with HCm's star-forming template. R2: BPASS with a template that allows the whole grid at every O/H. R3: POPSTAR with the template. 25 Monte Carlo draws, interpolation on, the same seeds in every run. The 2,916 fits took 10.3 h on three processes (30.4 process-hours). None returned HCm's failure code, and one galaxy had too few lines for an estimate (P0333, below).
- The template allows log U between −2.5 and −2.0 at 12 + log(O/H) ≤ 7.8 and between −3.75 and −3.25 at 8.9–9.1. Both IonRad solutions of the massive galaxies, (7.68, −3.59) and (8.99, −2.51), lie outside it, so a fit limited by the template cannot return either of them as a whole. R2, planned before the download, tests how much of HCm's answer comes from the template.
- HCm applies the template on its grids 2 and 3 (grid 3 also limits N/O) and fits the whole grid on grid 1, which it uses when [O III]4363 or [Ne III]3868 is present. Of the 899 probability-panel galaxies with an HCm estimate, 790 are on grid 2, 97 on grid 1 and 12 on grid 3 (no usable [N II]). All 72 auroral galaxies are on grid 1, so R1 and R2 give identical values there.

## Probability panel (900 galaxies)

| | R1 BPASS, template | R2 BPASS, whole grid | R3 POPSTAR, template |
|---|---:|---:|---:|
| Spearman with log M★ (798 galaxies) | +0.60 [0.55, 0.65] | −0.10 [−0.17, −0.03] | +0.59 [0.54, 0.63] |
| Massive galaxies (373): median O/H | 8.75 | 8.23 | 8.77 |
| Nearer the high solution | 96.2% | 25.5% | 96.2% |
| Within 0.2 dex of high / low / neither | 35.9 / 0.8 / 63.3% | 1.1 / 5.1 / 93.6% | 48.0 / 0.5 / 51.5% |
| Median log U; log U nearer the high solution's | −3.29; 3.5% | −3.49; 0.3% | −3.32; 3.2% |
| Two-way reading | high supported | inconclusive | high supported |

Brackets are 95% percentile intervals from 2,000 bootstrap resamples of galaxies. IonRad on the same 798 galaxies: −0.69 [−0.73, −0.65]. The IonRad solutions are each galaxy's two MAP points (medians for the massive galaxies: 7.68 and 8.99). In R2, a further 0.3% of massive galaxies are within 0.2 dex of both.

HCm against the other estimates (median difference; RMSE; Spearman):

| HCm minus | R1 | R2 |
|---|---|---|
| IonRad O/H (899) | +0.84; 0.85; −0.66 | +0.33; 0.47; +0.18 |
| IonRad log N/O (887) | −0.18; 0.22; +0.93 | −0.05; 0.14; +0.94 |
| IonRad log U (899) | +0.20; 0.22; +0.84 | +0.01; 0.16; +0.82 |
| PP04 O3N2 (888) | +0.03; 0.12; +0.85 | −0.40; 0.47; −0.10 |
| PP04 N2 (894) | +0.09; 0.15; +0.72 | −0.33; 0.41; −0.06 |
| MPA/JHU (880) | −0.23; 0.29; +0.74 | −0.67; 0.71; −0.08 |

R3 is close to R1 throughout (O3N2: +0.06; 0.13; +0.84).

- With its template, HCm ranks the galaxies like the strong-line calibrations and largely in the reverse order of IonRad. Its N/O and log U rankings agree with IonRad's (Spearman 0.82 to 0.94).
- The gap between the two codes grows with mass and with falling excitation. R1 minus IonRad, median: +0.02 dex below log M★ = 9 (81 galaxies), +0.65 between 9 and 10 (344) and +1.10 above 10 (373); +0.13 in the top tertile of [O III]/Hβ and +1.16 in the bottom one. Below log M★ = 9 they agree only in the median (RMSE 0.35 dex, 48% of the galaxies within 0.2 dex).
- Split by HCm grid (R1): on grid 2 (template) the Spearman with mass is +0.57 (705 galaxies), and all 359 massive galaxies are nearer the high solution. On grid 1 (whole grid) it is −0.07 (86 galaxies), and all 14 massive galaxies are nearer the low solution (median 8.15; 3 within 0.2 dex of it). These 14 are few and were selected by a detected [Ne III] or [O III]4363 line.
- No HCm value lies within half a grid step of a library limit, in any run.
- P0333 (log M★ = 8.2) has only [O III]5007 above the cut. HCm returns no estimate for it (O/H = 0), and the frozen rule excludes it.

## Auroral panel (72 galaxies)

| Against the direct method | Galaxies | Median | RMSE | Spearman |
|---|---:|---:|---:|---:|
| HCm R1 O/H | 65 | +0.02 | 0.07 | 0.94 |
| HCm R3 O/H | 65 | −0.02 | 0.07 | 0.93 |
| IonRad O/H, same galaxies | 65 | +0.02 | 0.15 | 0.93 |
| HCm R1 log N/O | 63 | +0.06 | 0.07 | 0.99 |

The setup check passed in every run. The seven galaxies without a valid direct estimate stay visible: HCm (R1) gives 7.33 to 7.69 for them, below IonRad (7.47 to 7.98) in all seven. On this panel HCm fits the [O III]4363/5007 ratio, the same ratio the direct method uses, so the agreement checks the inputs more than it tests HCm.

## Post hoc check (not part of the frozen reading)

This check was added after seeing the results. It compares HCm's log N/O for the 373 massive galaxies with the N/O of the two IonRad solutions (MAP medians −0.43 for the low one and −0.83 for the high one).

| | R1 | R2 | R3 |
|---|---:|---:|---:|
| HCm log N/O, median | −0.68 | −0.54 | −0.68 |
| Nearer the high solution's N/O | 84.5% | 9.1% | 81.8% |

HCm computes N/O on the same restricted grid, so its N/O follows the template as well. With the template, N/O sides with the high solution; without it, with the low one (91% within 0.2 dex of the low solution's N/O in R2). It is not independent evidence either.

## Limits

- HCm and IonRad fit the same spectra, so agreement is not independent confirmation.
- HCm's estimate is a 1/χ²-weighted mean over its grid. Between two acceptable solutions it can land in the middle, so a value between the IonRad solutions is not a third solution.
- The template was fitted to local objects with auroral lines and extrapolated at high O/H; Pérez-Montero (2014) calls such recipes arbitrary.
- The sources do not make clear whether HCm's O/H is total or gas-phase after depletion. Ranks do not depend on this, but medians do. On the auroral panel the offset from the direct (gas-phase) values is only +0.02 dex, and that panel covers metal-poor gas only.
- HCm draws each line independently, although all the ratios share Hβ and the attenuation correction.
- The 75% and 0.2 dex thresholds were chosen before the run and are not literature values. R2 missed one of them by two galaxies.
- The BPASS library header says "age = 2 Myr" and "O/H: 6.9 - 9.4", while the README and the file name say 1 Myr and the grid stops at 9.1. Recorded, not resolved.

## What follows

- Neither code settles the O/H of the massive galaxies without an external relation between log U or N/O and O/H. IonRad finds two solutions that fit about equally well, and HCm averages to about 8.2. Choosing such a relation is a modelling decision. It should be fixed in advance, justified from the literature and reported next to the free version, as already planned in `BRANCH_DIAGNOSIS_V424.md`.
- The other open steps are unchanged: a grid above 12 + log(O/H) = 9.0, BOND, and optional fits restricted to one solution each, which would give the evidence of each branch and still need a justification before they run.

## Files

- `config/hcm_comparison_v424.yaml`: design, HCm code reading and design history (SHA-256 `FAB336BD…`, the value recorded in the plan and in the summary).
- `src/hcm_comparison_v424.py`, `src/hcm_wrapper_v424.py` and `tests/test_hcm_comparison_v424.py` (27 tests).
- `runs/ionrad_v3_20260910/hcm_comparison_v424/`: `inputs/` (rev2 table `F49CE07E…`), `plan/`, `pilot/` (runtime only), `runs/<run>/chunk<k>/` (HCm outputs and logs, with output hashes in each `task_status.json`), `compare/hcm_comparison_summary_v424.json` (`7E20216DBAE03999A71594CAD2E64E02A3FE9B391E233D77CC17385561F569A6`) and `compare/hcm_comparison_rows_v424.csv` (`F6D8FE01C9B0583C9D4B7550FD8C7DAD613F4BC4D116884633789EB165B77970`).
- `external/hcm_v6.3/`: the archive and its extraction. Never committed to the project repository. The run folders above also hold copies of HCm's libraries and templates, so they cannot be committed whole either.

## References

- Pérez-Montero 2014, MNRAS 441, 2663 (doi:10.1093/mnras/stu753; arXiv:1404.3936)
- HII-CHI-mistry: https://home.iaa.csic.es/~epm/HII-CHI-mistry-opt.html and https://github.com/Estallidos/HII-CHI-Mistry
- Pettini & Pagel 2004, MNRAS 348, L59 (doi:10.1111/j.1365-2966.2004.07591.x)
- Tremonti et al. 2004, ApJ 613, 898 (doi:10.1086/423264)
