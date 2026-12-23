# Data and artifacts

This page lists the input data and the results that are too large for git. Hashes are SHA-256 of the exact file bytes.

## Input data

The catalogue comes from the MPA/JHU analysis of SDSS DR7. The tables are public, on the [raw data page](https://wwwmpa.mpa-garching.mpg.de/SDSS/DR7/raw_data.html) and on the [oxygen abundance page](https://wwwmpa.mpa-garching.mpg.de/SDSS/DR7/oh.html). The scripts expect them in `data/raw/`.

| File | Content | Bytes | SHA-256 |
|---|---|---:|---|
| `gal_line_dr7_v5_2.fit` | Line fluxes and errors | 883,074,240 | `F839A8FC63A6CE5D684E0C0DC6696EB888DF053BCEBE819E02C73078E973490C` |
| `gal_info_dr7_v5_2.fit.gz` | Identifiers and redshifts | 75,940,765 | `E0A6D2D1697D6B4CBD5C160EA7CB6A4EB2FDEA239D4076B6B5AA9C9FF71F90F1` |
| `totlgm_dr7_v5_2.fit.gz` | Total stellar masses | 16,780,029 | `A48385504EBC8704B869B1CBA8BA781FAAF8269A91B253FAF4329F9AA1C5E0B8` |
| `fiblgm_dr7_v5_2.fit.gz` | Stellar masses in the fibre | 16,849,285 | `43CA55AF3938A9C359F5FEBD6BA2273C4E31B9BB021F29397A4FD8190DEA41F4` |
| `gal_totsfr_dr7_v5_2.fits.gz` | Total star formation rates | 27,998,142 | `9937987CB7A6F833C8B9B0E6BE97E198AF0EE53E31435ACCBC6D1E7A0C9D740E` |
| `gal_fiboh_dr7_v5_2.fits.gz` | MPA/JHU O/H (comparison only) | 6,643,338 | `44B2E025B56FA628943A9DEF4604E0086697ACCB94F2D92C2A227FF4A36B6748` |

The rows of these tables are matched by position, so their order must be kept.

## Processed tables

Both tables have 200,974 rows and are built from the files above. The scripts expect them in `data/processed/`.

| File | Built by | Bytes | SHA-256 |
|---|---|---:|---|
| `galaxies_selected_raw_v3.csv.gz` | `src/build_observation_table_v3.py` | 62,570,455 | `3DCD23D2F94414E29D9E908CFFEE2789B04B0517DCEF136EE0E2818FFEC2CC32` |
| `galaxies_selected_observation_v40.csv.gz` | `src/prepare_observations_v40.py` | 75,564,956 | `1815FF8B6BA3337A99105B909DEE081185FAEC56C1EBF05F054C84F48DC5CA8D` |

## Model inputs

| Item | SHA-256 |
|---|---|
| CLOUDY C25.00 executable (compiled on the original machine) | `9E9F06D670163F2DCF6CC573B84123DB1924EC88404694242F3D66BCFCAAED38` |
| `BPASSv2.3_imf135_300.a+00_burst_binary.ascii` | `DE76C162907C5B3404F0D2DD40BBAFBBA712E547D1189EF828C96C69925E8F91` |
| `HCm_v6.3.tar.gz` from the [HII-CHI-mistry page](https://home.iaa.csic.es/~epm/HII-CHI-mistry-opt.html) (only for the v4.2.4 comparison, extracted into `external/hcm_v6.3/extracted/`) | `EDB3E5402E120AC65EA0B064E7CC3BE4F02612ED06BFEF73ED37F00A44C6B874` |

## Results kept outside git

The folder `runs/ionrad_v3_20260910/` of the original machine has about 32,000 files (1.0 GB). This repository has the summaries, tables and figures. The items below are only on the original machine, so please ask for them if you need them. Paths start at `runs/ionrad_v3_20260910/`.

| Item | Size | Needed for |
|---|---:|---|
| `observation_model_v410/reference_stage1000/samples/` | 60.0 MB, 1,000 files | Posterior samples of the 1,000 reference fits. Required by the v4.2.4 scripts |
| `auroral_validation_v423/exact/samples/` | 4.3 MB, 72 files | Posterior samples of the 72 auroral targets. Required by the v4.2.4 scripts |
| `cases/` folders of each run | 20.7 MB for the reference, auroral, branch and predictive-check runs | One record per galaxy, with the hash of its samples |
| `gate_b/production_grid/models/` | 707 MB, 19,508 files | CLOUDY inputs and outputs. The resulting grid table is in this repository |
| `gate_a/sample_ledger_v3.csv.gz` | 18.6 MB | Selection record of every spectrum |
| `validation/sample_context/selected_halpha_ew_context.csv.gz` | 8.9 MB | Hα equivalent widths of the selected spectra |
| `gate_b/production_grid/manifest.csv` | 5.3 MB | Full list of the grid runs |
| `prebatch_v39/canonical_primary_spectra.csv.gz` | 5.3 MB | One primary spectrum per unique galaxy |
| `gate_f/survey_v39/unique_target_analysis_order.csv.gz` | 3.0 MB | Analysis order of the unique galaxies |
| `accelerated_v417/accelerated_narrow_v417.joblib`, `sbi_v416/sbi_oh_quantiles_v416.joblib`, `sbi_v416/simulation_bank_v416.npz` | about 18 MB | Faster methods that did not pass |
| `conditional_hardness_v421/conditional_hardness_unmasked_audit_v421.csv.gz` | below 1 MB | Hardness values that failed the information criteria |
| `hcm_comparison_v424/` | 14.4 MB, 108 files | Inputs, outputs, tables and summary of the HII-CHI-mistry comparison (main hashes in `HCM_COMPARISON_V424.md`). 11.5 MB are copies of the HII-CHI-mistry libraries and templates, which are not redistributed here |
| Logs, progress files and `preflight_report.json` | small | Local operation only |

Hashes of the five single tables above:

| File | SHA-256 |
|---|---|
| `gate_a/sample_ledger_v3.csv.gz` | `3756157542C100F15CEA528EEF71CBD25E4E2C214012C1BDF2C37355B01CD80D` |
| `validation/sample_context/selected_halpha_ew_context.csv.gz` | `BFEB3C57D30A1B48754276DBCB54C3E92AB3C16B06226A078DE6C29AA33A60F9` |
| `gate_b/production_grid/manifest.csv` | `07689BCDCD4CBB58F1000F1D2EB4878566547AD07CE0212DF345142204290C7C` |
| `prebatch_v39/canonical_primary_spectra.csv.gz` | `7625A790787E8E66B649616E1ED6D928F0686E3E56CB78FFE7E66996A4988A9C` |
| `gate_f/survey_v39/unique_target_analysis_order.csv.gz` | `60DD0F7C0591F5D2689AD769EFCC9C16DDD5F6EBE7B632EB3D27B363C1E5675C` |

The posterior samples do not need a separate list. The case record of each galaxy stores the hash of its sample file, and the scripts check it before use.
