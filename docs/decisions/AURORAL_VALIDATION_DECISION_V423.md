# v4.2.3 auroral validation: closing decision

Date: 2026-12-19. This note covers three read-only checks of the v4.2.3 result (records, residuals and solver agreement). No v4.2.3 file was changed.

## Decision

**v4.2.3 is complete and its result stands, within a limited range.** IonRad agrees with direct-temperature abundances where [O III] 4363 is detected and O/H is low (7.36 to 8.37). It says little about metal-rich galaxies, which is where the v4.2.2 comparison failed.

**Population results and the full catalogue remain blocked.**

## Denominators

| Step | Targets |
|---|---:|
| Selected panel (no overlap with the 1,000 reference objects) | 72 |
| Valid exact fits | 72 |
| Usable direct-temperature comparison, as recorded | 65 |
| Usable if a missing [S II] flux rejects the draw | 62 |

The seven targets without a direct value (orders 12, 13, 14, 16, 18, 19 and 21) stay in every count.

## Are the saved records consistent?

Yes. All 28 recorded input hashes match the current files, and so do the 72 posterior sample files. Statistics and gates recomputed from the table equal the recorded ones.

Two status fields are out of date and were left as they are. `config/auroral_exact_v423.yaml` still says `prepared_not_started`, and `PIPELINE_STATE.json` still describes v4.2.2.

One margin is thin. The N/O check needs at least 33 of 65 direct medians inside the IonRad 68% interval, and it has 34.

## Where does the agreement hold?

IonRad minus direct, for the 65 usable targets:

| Quantity | Median offset | RMSE | Spearman | Direct median inside IonRad 68% interval |
|---|---:|---:|---:|---:|
| 12 + log(O/H) | +0.024 dex | 0.153 dex | 0.935 | 49 of 65 |
| log(N/O) | +0.054 dex | 0.070 dex | 0.972 | 34 of 65 |
| E(B−V) | +0.013 mag | 0.028 mag | 0.930 | 50 of 65 |

By excitation ([O III]/Hβ tertile, 24 targets each):

| Tertile | Usable | O/H RMSE | O/H inside | N/O inside |
|---|---:|---:|---:|---:|
| Lowest | 17 of 24 | 0.249 dex | 8 of 17 | 10 of 17 |
| Middle | 24 of 24 | 0.126 dex | 20 of 24 | 14 of 24 |
| Highest | 24 of 24 | 0.062 dex | 21 of 24 | 10 of 24 |

**Low excitation is the weak spot.** All seven failures are in the lowest tertile, where the O/H scatter is four times that of the highest one.

**Large offsets have one sign.** Ten O/H offsets exceed 0.2 dex, all are positive and all have 4363 S/N below 5. Noise on a weak line would produce this pattern (a line scattered upwards gives a higher temperature and a lower direct O/H). These data do not prove that this is the cause.

**The N/O intervals are too narrow.** With 4363 S/N of at least 5, only 9 of 28 direct values fall inside the 68% interval. The offset from this comparator (0.05 to 0.07 dex) is about the size of the quoted uncertainty (median half-width 0.063 dex).

**The low-ionization temperature matters.** Changing T₂ by −1,000 or +1,000 K moves the median O/H offset to −0.036 or +0.062 dex.

**The metal-rich range is almost absent.** Only 5 of the 54 usable targets with a known mass have log M★ above 10.

**Some spectra are poorly reproduced.** The fit-quality check was re-scored in `PPC_RESCORING_V424.md`, and 11 of the 72 spectra have p < 0.01.

## The seven targets without a direct value

| Order | log [O III]/Hβ | 4363/5007 | IonRad O/H | IonRad N/O | MPA/JHU O/H | log M★ | Valid draws (of 512) | Largest residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 12 | 0.335 | 0.098 | 7.642 | −0.949 | 8.986 | none | 0 | 4.4σ ([O III] 4363) |
| 13 | 0.399 | 0.039 | 7.976 | −1.283 | 8.022 | none | 236 | 2.3σ ([O III] 4363) |
| 14 | 0.407 | 0.056 | 7.692 | −0.798 | 8.867 | 9.53 | 80 | 2.7σ ([O III] 4363) |
| 16 | −0.388 | 0.057 | 7.616 | −0.368 | 9.110 | 8.44 | 54 | 2.6σ ([O III] 4363) |
| 18 | 0.398 | 0.076 | 7.657 | −0.382 | 8.910 | 10.20 | 0 | 8.7σ ([O III] 4363) |
| 19 | 0.010 | 0.072 | 7.473 | −0.074 | 9.230 | 10.69 | 9 | 3.2σ ([O III] 4363) |
| 21 | −0.786 | 0.340 | 7.602 | −0.181 | 9.189 | 10.86 | 0 | 6.3σ ([O I] 6300) |

Gas at 30,000 K (the solver limit) gives 4363/5007 of 0.057. After dereddening, most draws of six of these targets lie above that value, so no accepted temperature exists. Order 13 sits just below it and misses the 256-draw minimum by 20.

Usable targets in the same tertile have observed ratios between 0.007 and 0.033. The seven ratios are too high for ordinary H II regions, so the 4363 measurement (a weak line next to Hγ) or a second ionization source may be at fault. The same line is the largest IonRad residual in six of them.

## Do the two direct-temperature implementations agree?

Yes, wherever both define an answer. The scalar reference and the paired-array version (the one that produced the recorded result) received the same 2,592 recorded draws, including all 512 draws of orders 17, 21, 25 and 34.

On draws valid in both, every output is identical (O/H, N/O, E(B−V), both temperatures, density and Balmer ratio). With both [S II] fluxes positive, validity is identical too (0 mismatches in 1,787 draws).

**The difference is the treatment of [S II].** When one [S II] flux is missing or not positive, the paired-array version assumes a density of 100 cm⁻³ and the scalar version rejects the draw. This affects 1,346 of the 36,864 recorded draws. Under the scalar rule, orders 17, 25 and 44 lose their direct value and the panel drops from 65 to 62.

The six aggregate checks pass either way:

| Rule | Usable | O/H median offset | O/H RMSE | O/H inside | N/O median offset | N/O inside |
|---|---:|---:|---:|---:|---:|---:|
| Default density (recorded) | 65 | +0.024 dex | 0.153 dex | 49 of 65 | +0.054 dex | 34 of 65 |
| Draw rejected (scalar) | 62 | +0.022 dex | 0.144 dex | 47 of 62 | +0.055 dex | 32 of 62 |

Two smaller points. Both versions keep the first density when the temperature-corrected update fails (17 of the tested draws), so this is a shared choice and not a difference. The scalar `analyze_object` function stops with an error on targets whose [S II] error is negative (order 17), which explains why a full scalar run was never saved.

## What follows

1. Quote v4.2.3 as a check of the metal-poor range, with both denominators.
2. Carry the N/O offset as a systematic uncertainty of about 0.05 dex.
3. Test metal-rich gas with other temperature lines ([N II] 5755 and [S III] 6312 in the raw spectra) and with matched runs of HII-CHI-mistry and BOND.

## Files

- `runs/ionrad_v3_20260910/auroral_audit_v424/` (record check, per-target table and figure), from `src/audit_auroral_v423_v424.py`
- `runs/ionrad_v3_20260910/direct_parity_v424/` (solver comparison), from `src/direct_te_parity_v424.py`
- `tests/test_direct_te_parity_v424.py` (8 tests of both solvers, including the missing [S II] cases)
