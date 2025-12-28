# IonRad: Ionization & Radiation Emulation

![Status](https://img.shields.io/badge/Status-Phase%201%20Complete-success)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Cloudy](https://img.shields.io/badge/Cloudy-c17.03-orange)

**IonRad** is a research project aiming to develop fast Machine Learning emulators for astrophysical photoionization codes. The goal is to replace computationally expensive radiative transfer simulations (Cloudy) with instant Neural Network inference for studying HII regions and star-forming galaxies.

---

## 📂 Project Structure

```text
ionrad/
├── data/
│   └── simulations/
│       └── pilot_grid/       # Generated inputs, outputs (.out, .lin), and CSVs
├── src/
│   └── main.py               # Unified pipeline (Simulation -> ETL -> Validation)
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation

```

## The Simulation Pipeline

Phase 1 focuses on establishing a robust, automated pipeline to generate synthetic spectral data using **Cloudy c17.03**.

### Key Features

* **Robust Wrapper:** A custom Python controller (`src/main.py`) that handles Cloudy execution via `subprocess`, bypassing WSL/inter-process communication timeouts.
* **Smart Parsing:** A wavelength-anchored ETL system that robustly extracts emission line fluxes from raw Cloudy `.lin` files, handling version-specific formatting inconsistencies.
* **Physics Validation:** Automated generation of BPT Diagrams to verify the physical consistency of the simulated HII regions.

---

## 🔬 Physics Configuration

The simulation engine models spherical HII regions ionized by a central star.

### 1. The Grid (Parameter Space)

The pilot grid consists of **48 models** covering the typical parameter space of local star-forming galaxies:

| Parameter | Symbol | Range / Values | Description |
| --- | --- | --- | --- |
| **Metallicity** |  |  | Logarithmic metallicity relative to Solar () |
| **Ionization Parameter** |  |  | Dimensionless photon density |
| **Effective Temperature** |  |  kK | Blackbody temperature of the ionizing source |

### 2. Geometry & Convergence

To ensure the physical convergence of the Ionization Parameter , the geometry is constrained by a fixed inner radius (). The relationship between source luminosity and  is defined as:

$$ U = \frac{Q(H)}{4 \pi R_{in}^2 n_H c} $$

Where:

*  (Fixed Inner Radius)
*  (Constant Hydrogen Density)
*  is the number of ionizing photons per second.

### 3. Stopping Criteria

Simulations run until the electron temperature drops below the recombination threshold to capture all relevant low-ionization lines ([SII], [NII]):

$$ T_e < 4000 \text{ K} $$

---

## 🛠️ Installation & Usage

### Prerequisites

1. **Cloudy c17.03:** Must be compiled and accessible.
2. **Python 3.10+**

### 1. Setup Environment

Clone the repository and install dependencies:

```bash
git clone [https://github.com/yourusername/ionrad.git](https://github.com/yourusername/ionrad.git)
cd ionrad
pip install -r requirements.txt

```

### 2. Configure Paths

Open `src/main.py` and update the global constants to point to your local Cloudy installation:

```python
CLOUDY_EXE = '/path/to/your/cloudy/source/cloudy.exe'
CLOUDY_DATA = '/path/to/your/cloudy/data'

```

### 3. Run the Pipeline

Execute the full pipeline (Simulation loop + Data Extraction + BPT Plotting):

```bash
python src/main.py

```

---

## 📊 Outputs & Data Schema

The pipeline generates a science-ready CSV file (`pilot_grid_final.csv`) containing intrinsic line fluxes.

**Target Lines (Outputs):**

* **Recombination:** H$\alpha$ (), H$\beta$ ()
* **Collisionally Excited:** [OIII] , [NII] , [OII] 
* **Auroral (Temp. Diagnostic):** [OIII] 

**Validation:**
A BPT Diagram (`bpt_validation.png`) is automatically generated to confirm that models follow the standard Star-Forming sequence defined by Kauffmann et al. (2003):

$$ \log([OIII]/H\beta) < \frac{0.61}{\log([NII]/H\alpha) - 0.05} + 1.3 $$

---

## 🔜 Next Steps (Phase 2)

* [ ] Expand grid to ~10,000 models using Latin Hypercube Sampling.
* [ ] Train a Multi-Layer Perceptron (MLP) to emulate line fluxes.
* [ ] Implement Bayesian Inference for parameter inversion.

## Author

**Arthur** (IonRad Project)

```

```
