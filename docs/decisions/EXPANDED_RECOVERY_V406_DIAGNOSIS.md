# v4.0.6 expanded-recovery diagnosis

Date: 7 October 2026

## Frozen result

The run completed 118/118 declared cases in 3.17 hours. There were 117
successful, sampler-valid posteriors. The completion and sampler gate passed,
but the primary scientific gate failed without changing any threshold.

| Quantity | Worst nominal variant-median bias | Limit | Verdict |
|---|---:|---:|---|
| 12+log(O/H) | 0.106 dex | 0.200 dex | pass |
| log U | 0.325 dex | 0.300 dex | **fail** |
| log(N/O) | 0.157 dex | 0.250 dex | pass |
| E(B-V) | 0.058 mag | 0.120 mag | pass |
| log nH (diagnostic) | 0.621 dex | 0.350 dex | **not reportable** |

The log-U failure is the DIG mixture with 40 per cent of total Hbeta assigned
to the diffuse component. Across the eight physical anchors, individual log-U
biases range from -0.056 to -0.938 dex; the failure is not a single outlier.

The only unsuccessful case was rejected before sampling because an absolute
scalar/vector log-probability check differed by 1.53e-5 at a trial point with
log probability -3.74e10. The relative difference is 4.08e-16. This numerical
event did not cause the scientific failure and did not prevent every nominal
variant from having sampler-valid cases.

## Physical diagnosis

The 24 frozen DIG mixtures span more than one line-ratio direction. An
uncentered singular-value decomposition of their 14-line displacements gives
cumulative explained variance of 70.9, 87.8, and 96.4 per cent for ranks one,
two, and three. Therefore a single common [S II] amplitude cannot represent
DIG. The strongest first-direction responses are [S II], [O I], [O II], and
[N II], with accompanying changes in [O III].

This is consistent with spatially resolved observations: DIG enhances several
low-ionization ratios and changes [O III]/[O II], directly affecting inferred
ionization parameter. W(Halpha)>14 Angstrom identifies star-forming complexes,
but does not prove that an integrated SDSS aperture has zero DIG contribution.

Primary references:

- Lacerda et al. (2018), https://doi.org/10.1093/mnras/stx3022
- Zhang et al. (2017), https://doi.org/10.1093/mnras/stw3308
- Sanders et al. (2017), https://doi.org/10.3847/1538-4357/aa93e4
- Vale Asari et al. (2019), https://doi.org/10.1093/mnras/stz2470

## Decision

Do not advance v4.0.6 to full same-family/SBC or population posteriors. Do not
relax the 0.30-dex log-U threshold and do not reclassify the fDIG=0.40 case as
adversarial after seeing the result.

The next prospective candidate is v4.0.7: mix the emulator prediction of the
H II component with an emulator prediction at the same deterministic DIG
coordinates used by the original recovery experiment. The mixture is formed
in linear line/Hbeta space and adds a regularized fDIG nuisance. fDIG is not a
reported physical measurement. Existing cases are used only for model
development; independent recovery remains mandatory after candidate selection.

