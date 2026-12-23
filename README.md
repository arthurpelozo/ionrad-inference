# IonRad Inference

IonRad estimates the properties of star-forming gas in galaxies from their optical emission lines. It combines CLOUDY photoionization models, a neural-network emulator and Bayesian inference, and it is applied to SDSS DR7 spectra.

The main quantities are the oxygen abundance (O/H), the nitrogen-to-oxygen ratio (N/O) and the dust reddening E(B−V). A large part of the project tests which of them the lines can really constrain.

## Status (December 2026, v4.2.4)

**Population results and the full catalogue are on hold.** In October 2026 the O/H of 900 galaxies was compared with three published methods, and the galaxies came out in the reverse order. The most likely cause was found in December (next section). It is not proven yet, and there is no corrected O/H.

**The first version was withdrawn.** It covered 145,189 galaxies (January 2026). An audit found problems in the model grid, the likelihood, the sample and the galaxy identifiers. Its files were removed from the current tree and remain in the git history up to commit `76c4aa4`. Please do not use those results (the reasons are in [PUBLICATION_READINESS_AUDIT](docs/decisions/PUBLICATION_READINESS_AUDIT.md)).

## What the latest analysis found

![O/H against stellar mass with a free N/O and with N/O tied to O/H, and the comparison with direct temperatures](runs/ionrad_v3_20260910/nitrogen_prior_v424/nitrogen_prior_v424.png)

*O/H of the same galaxies with two choices for the N/O prior (left and middle), and the comparison with direct temperatures (right). Open circles are galaxies with too few usable samples.*

**Most massive galaxies have two acceptable solutions.** One has low O/H (about 7.7) and a large nitrogen excess. The other has high O/H (close to 9.0). Both fit the lines about equally well.

**The result depends on the N/O prior.** With N/O free, most of the posterior goes to the low solution and O/H falls with stellar mass (Spearman −0.70). With N/O tied to O/H by a published relation, the same data give a rising trend (+0.57).

**The middle panel is a diagnosis and has no final values.** The massive galaxies gather at the upper limit of the grid (9.0). Also, a prior that ties N/O to O/H cannot be used to study the N/O–O/H relation.

**Another code does not settle it.** HII-CHI-mistry v6.3 was run on the same line fluxes. With its standard settings, O/H rises with mass, but this comes from a relation between O/H and ionization that the code assumes. Without that relation, its O/H stays near 8.2 at every mass. Where [O III] 4363 is detected, it agrees well with direct temperatures (RMSE of 0.07 dex).

The full analysis is in [BRANCH_DIAGNOSIS_V424](docs/decisions/BRANCH_DIAGNOSIS_V424.md), and the comparison with HII-CHI-mistry is in [HCM_COMPARISON_V424](docs/decisions/HCM_COMPARISON_V424.md).

## What is supported so far

| Quantity | Status |
|---|---|
| O/H where [O III] 4363 is detected (metal-poor gas) | Agrees with direct temperatures, with a median offset of +0.02 dex and RMSE of 0.15 dex (65 of 72 targets usable) |
| N/O in the same galaxies | Correct ranking (Spearman 0.97), with an offset of about 0.05 dex and intervals that are too narrow |
| E(B−V) in the same galaxies | Agrees, with RMSE of 0.03 mag |
| O/H in massive or metal-rich galaxies | Not supported |
| Distributions of O/H, and trends with mass or N/O | Withheld |
| Ionization parameter and gas density | Not reported. In recovery tests, diffuse gas biased the ionization parameter by 0.33 dex. The density was biased by constant star formation over 100 Myr (0.62 dex) and by constant total pressure (0.40 dex) |
| Hardness of the ionizing spectrum | Per galaxy only, and conditional on the BPASS model family |
| Catalogue of the 168,211 selected galaxies | Not produced |

## How it works

1. **Sample.** The MPA/JHU DR7 tables have 927,552 spectra. Quality, signal-to-noise and BPT cuts leave 200,974. The cut on Hα equivalent width (above 14 Å) leaves 179,858 spectra of 168,211 unique galaxies.
2. **Models.** 4,877 CLOUDY C25.00 models with BPASS v2.3 binary spectra (4,109 for training, 512 for validation and 256 for recovery tests).
3. **Emulator.** Five neural networks predict 14 line ratios, with a calibrated uncertainty.
4. **Inference.** The likelihood compares fluxes (negative values included) and carries measurement, emulator and model errors. Nautilus samples nine parameters per galaxy.
5. **Validation.** Simulated galaxies, models outside the training family, posterior predictive checks, published O/H methods and direct temperatures.

The reference fits cover 1,000 galaxies (900 drawn at random and 100 chosen to stress the method). Another 72 galaxies with [O III] 4363 were fitted for the direct-temperature test.

## Where to read

- [docs/RESEARCH_RECORD.md](docs/RESEARCH_RECORD.md): the complete technical record, with scripts, settings, results, failures and next steps.
- [docs/README.md](docs/README.md): index of the 25 decision notes (some are in Portuguese).
- [docs/DATA_AND_ARTIFACTS.md](docs/DATA_AND_ARTIFACTS.md): input data, hashes and files kept outside git.

| Folder | Content |
|---|---|
| `src/` | Pipeline and analysis scripts (the suffix is the version, so `_v410` is v4.1.0) |
| `config/` | Settings of each run, kept as they were used |
| `tests/` | Unit tests |
| `scripts/` | PowerShell launch, status and stop scripts |
| `runs/ionrad_v3_20260910/` | Summaries, tables and figures of every version |

## Running the tests

The project was developed with Python 3.14.2 on Windows. The tests use only files that are in this repository.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-v3.txt -r requirements-sampler-benchmark-v404.txt -r requirements-validation-v423.txt matplotlib==3.10.8 psutil==7.2.1
$env:PYTHONPATH = 'src'
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

In bash, the last step is `PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"`. The versions of matplotlib and psutil are given here because the requirement files do not list them (their hashes are part of the saved results, so they were not edited).

## Repeating an analysis

The research record lists the script, settings and output of each step. New fits need the DR7 tables. A new model grid also needs CLOUDY C25.00 and the BPASS v2.3 spectra (the paths in `config/galaxy_v3.yaml` are those of the original machine).

Use a new output folder. Some scripts write directly over the saved results (the v4.2.3 direct-temperature script is one of them).

## Known outdated files

These files were left unchanged, because the hashes of the settings are part of the saved results.

- `runs/ionrad_v3_20260910/PIPELINE_STATE.json` stops at v4.2.2.
- `config/auroral_exact_v423.yaml` still says `prepared_not_started`, and the run finished with 72 of 72 targets.
- `IonRad_Inference_Paper.tex` is a draft from before v4.2.2. Its abstract and its O/H claims are on hold.
- Some files cite `RESEARCH_HANDOFF.md`, which is the earlier name of `docs/RESEARCH_RECORD.md`.

## Data and software

- SDSS DR7: Abazajian et al. 2009, ApJS 182, 543 ([doi](https://doi.org/10.1088/0067-0049/182/2/543))
- MPA/JHU catalogue: Brinchmann et al. 2004, MNRAS 351, 1151 ([doi](https://doi.org/10.1111/j.1365-2966.2004.07881.x)); Tremonti et al. 2004, ApJ 613, 898 ([doi](https://doi.org/10.1086/423264))
- CLOUDY C25: Gunasekera et al. 2025, RMxAA 61 ([doi](https://doi.org/10.22201/ia.01851101p.2025.61.03.01))
- BPASS v2.3: Byrne et al. 2022, MNRAS 512, 5329 ([doi](https://doi.org/10.1093/mnras/stac807))
- Nautilus: Lange 2023, MNRAS 525, 3181 ([doi](https://doi.org/10.1093/mnras/stad2441))
- PyNeb: Luridiana et al. 2015, A&A 573, A42 ([doi](https://doi.org/10.1051/0004-6361/201323152))
- HII-CHI-mistry v6.3 (used only for the comparison, not included here): Pérez-Montero 2014, MNRAS 441, 2663 ([doi](https://doi.org/10.1093/mnras/stu753))
- N/O–O/H relation used in the prior test: Nicholls et al. 2017, MNRAS 466, 4403 ([doi](https://doi.org/10.1093/mnras/stw3235))
