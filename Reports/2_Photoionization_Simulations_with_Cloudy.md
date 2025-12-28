# Phase 1 Report: Photoionization Simulations with Cloudy

**Date:** December 28, 2025
**Project:** IonRad (Ionization & Radiation Emulation)
**Status:** Phase 1 Complete (Simulation Pipeline Validated)

## 1. Objective
To establish a robust computational pipeline capable of simulating astrophysical HII regions using the spectral synthesis code **Cloudy (c17.03)**, controlled via Python (`pyCloudy`). The ultimate goal is to generate synthetic spectral datasets to train Machine Learning emulators.

## 2. Environment & Setup
* **Platform:** Windows Subsystem for Linux (WSL/Ubuntu).
* **Core Engine:** Compiled Cloudy c17.03 (source).
* **Interface:** Python 3.12 with `pyCloudy`, `pandas`, `matplotlib`, and custom execution wrappers.
* **Directory Structure:** Standardized structure established at `~/ionrad/` separating source code (`src/`) from simulation data (`data/simulations/`).

## 3. Pipeline Development
A custom Python controller (`grid_runner.py`) was developed to automate the interaction with Cloudy. Key features include:

* **Robust Execution Wrapper:** Implemented a custom `subprocess` handler to bypass specific WSL/pyCloudy execution timeouts and silence failures.
* **Physics Configuration:**
    * **Ionizing Source:** Blackbody radiation ($T_{eff}$ from $35\text{kK}$ to $55\text{kK}$).
    * **Geometry:** Spherical geometry with a fixed inner radius ($10^{18} \text{ cm}$) to ensure physical convergence of the Ionization Parameter ($U$).
    * **Stopping Criteria:** Temperature floor ($4000\text{K}$) to capture the full recombination zone.
* **Pilot Grid:** A 48-model grid was defined to cover the parameter space:
    * **Metallicity ($Z$):** $-1.5$, $-1.0$, $-0.5$, $0.0 \text{ dex}$ (relative to solar).
    * **Ionization Parameter ($\log U$):** $-3.5$, $-3.0$, $-2.5$, $-2.0$.
    * **Effective Temperature ($T_{eff}$):** $35$, $45$, $55 \text{ kK}$.

## 4. Troubleshooting & Solutions
During implementation, several critical errors were encountered and resolved:

* **Geometry Error (`r_out_cut`):** Cloudy aborted simulations because the computed outer radius was smaller than the inner radius.
    * *Solution:* Fixed the inner radius definition (`cis.set_radius(18.0)`) to physically constrain the definition of the ionization parameter $U$.
* **Data Extraction Failures (`-99.9` values):** The standard `pyCloudy` reading methods failed to identify specific line labels due to version formatting differences (e.g., "N  2" vs "N__2").
    * *Solution:* Developed a custom "Smart Parser" (`reprocess_grid_v3.py`) that reads raw `.lin` output files. It identifies lines by precise wavelength matching (e.g., $6583.45 \AA$ for [NII]) rather than relying on unstable string labels, ensuring 100% data recovery.

## 5. Validation Results
The pipeline successfully generated a dataset containing fluxes for key diagnostic lines: H$\alpha$, H$\beta$, [OIII]$\lambda$5007, [OIII]$\lambda$4363, [NII]$\lambda$6584, and [OII]$\lambda$3727.

* **Physical Consistency:** Low metallicity models ($Z=-1.5$) correctly show weaker metal lines ([NII]) compared to solar models.
* **BPT Diagram Check:** The models were plotted on a BPT Diagram ($\log([NII]/H\alpha)$ vs $\log([OIII]/H\beta)$).
    * The points form a tight "Star-Forming Sequence".
    * All models fall below the theoretical **Kauffmann+03** demarcation line.
    * The sequence accurately reflects ionization stratification (dependence on $U$) and chemical enrichment (dependence on $Z$).

## 6. Conclusion & Next Steps
The physical simulation engine is **fully operational**. The generated data is physically sound and ready for use.

* **Next Phase:** Machine Learning Emulation.
* **Immediate Task:** Design a Neural Network (likely a Multi-Layer Perceptron) to learn the mapping $\{Z, U, T_{eff}\} \rightarrow \text{Line Fluxes}$, replacing the computationally expensive Cloudy runs with instant inference.
