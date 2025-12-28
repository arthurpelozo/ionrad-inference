# Data Model & Pipeline Specification (Phase 1)

**Status:** Completed
**Last Update:** December 2025
**Output File:** `data/processed/galaxies_science_ready_dereddened.csv`

## 1. Data Source & Ingestion

* **Origin:** Sloan Digital Sky Survey (SDSS) Data Release 7.
* **Raw File:** `data/raw/gal_line_dr7_v5_2.fit` (Max Planck Institute for Astrophysics / JHU).
* **Ingestion Logic:**
* **Endianness Correction:** Explicit conversion from Big-Endian (FITS standard) to Little-Endian (CPU native) using `numpy.astype` to support NumPy 2.0+.
* **Mapping:** Raw FITS columns mapped to internal nomenclature (e.g., `H_ALPHA_FLUX`  `Ha_flux`).



## 2. Pre-Processing Pipeline (ETL)

The raw data undergoes a strict transformation pipeline to ensure physical validity for Bayesian inference.

### 2.1 Quality Control (Censoring)

* **Strong Lines (Diagnostics):** , , , .
* **Constraint:**  enforced strictly. Objects failing this are discarded to ensure the BPT position is robust.


* **Weak Lines (Auroral/Density):** , , .
* **Constraint:** No S/N cut applied in Phase 1.
* **Handling:** Low S/N values are preserved. Negative fluxes are allowed to remain for statistical censorship handling in Phase 2/3 (Survival Analysis).



### 2.2 Physical Corrections (Dereddening)

All fluxes are corrected for interstellar dust extinction **before** any ratio calculation.

* **Method:** Balmer Decrement.
* **Assumption:** Intrinsic Case B recombination ratio  (at ).
* **Extinction Law:** Cardelli, Clayton, & Mathis (1989) ().
* **Equation:**



Where  is derived individually for each galaxy.

### 2.3 Sample Selection (BPT Diagram)

* **Criterion:** Pure Star-Forming Regions.
* **Boundary:** Kauffmann et al. (2003) curve.


* **Excluded:** AGNs, LINERs, and Composite galaxies.

## 3. Dataset Schema (Output Vector)

The final CSV contains **200,974 objects**. Each row represents a single galaxy with the following schema:

### Identifiers

| Column | Type | Description |
| --- | --- | --- |
| `plate` | Int | SDSS Plate ID |
| `fiber` | Int | SDSS Fiber ID |
| `mjd` | Int | Modified Julian Date |

### Primary Fluxes (Dereddened)

Units:  (Native SDSS units, extinction corrected).

| Column | Description | Critical for |
| --- | --- | --- |
| `Ha_flux_corr` |  Recombination Line | Normalization / SFR |
| `Hb_flux_corr` |  Recombination Line | Balmer Decrement |
| `OIII5007_flux_corr` | Collisionally Excited  | Ionization Param () |
| `NII6584_flux_corr` | Collisionally Excited  | Metallicity () |
| `SII6717_flux_corr` |  Doublet 1 | Density () |
| `SII6731_flux_corr` |  Doublet 2 | Density () |
| `OII3726_flux_corr` |  Doublet 1 | Ionization /  |
| `OII3729_flux_corr` |  Doublet 2 | Ionization /  |
| `OIII4363_flux_corr` | Auroral Line (Temperature) | **Direct Method Te** (often weak) |

### Derived Diagnostics

| Column | Formula | Purpose |
| --- | --- | --- |
| `E(B-V)` | Derived from  | Dust Content |
| `log_NII_Ha` |  | BPT X-Axis |
| `log_OIII_Hb` |  | BPT Y-Axis |

---

## 4. Summary Statistics

* **Total Raw Sample:** 927,552
* **Cleaned Sample (Phase 1 Complete):** 200,974 (21.6% retention)
* **Completeness:** High S/N subset representing the "Best Quality" Star-Forming Local Universe.
