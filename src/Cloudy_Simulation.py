"""
Phase 2: Cloudy Simulation Pipelin 
Author: Arthur (IonRad Project)
Date: December 2025

Description:
    Orchestrates Cloudy photoionization simulations with strict scientific controls.
    - Physics: Spherical HII regions, Case B-like, No Grains.
    - Parser: Independent text parsing (No pyCloudy API reliance).
    - Validation: BPT Diagram + Temperature Checks.

Changes in v2.0:
    - Explicit 'no grains' setting.
    - Extraction of Volume-Averaged Temperature (Te_mean).
    - Explicit Convergence Checking.
"""

import os
import sys
import time
import subprocess
import itertools
import numpy as np
import pandas as pd
import pyCloudy as pc
import matplotlib.pyplot as plt
import seaborn as sns

# --- GLOBAL CONFIGURATION ---
# Check your paths!
CLOUDY_EXE = '/home/arthu/research/cloudy/c17.03/source/cloudy.exe'
CLOUDY_DATA = '/home/arthu/research/cloudy/c17.03/data'
OUTPUT_DIR = '/home/arthu/ionrad/data/simulations/pilot_grid/'

# ENVIRONMENT SETUP
os.environ['CLOUDY_DATA_PATH'] = CLOUDY_DATA
pc.config.cloudy_exe = CLOUDY_EXE

class SimulationGrid:
    """Handles the definition and rigorous execution of Cloudy models."""
    
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.raw_dir = os.path.join(output_dir, 'raw_files')
        os.makedirs(self.raw_dir, exist_ok=True)
        
        # Grid Definition
        self.Z_vals = [-1.5, -1.0, -0.5, 0.0]   # log(Z/Zsun)
        self.U_vals = [-3.5, -3.0, -2.5, -2.0]  # log(U)
        self.T_vals = [35000, 45000, 55000]     # Teff (K)
        self.params = list(itertools.product(self.Z_vals, self.U_vals, self.T_vals))
        
        print(f"[Grid] Initialized with {len(self.params)} models.")

    def run_manual_subprocess(self, model_name):
        """Executes Cloudy via subprocess to bypass WSL timeouts."""
        try:
            cmd = [CLOUDY_EXE, '-r', model_name]
            env = os.environ.copy()
            # Capture output to check for crashes instantly
            subprocess.run(
                cmd, 
                cwd=self.raw_dir, 
                env=env,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Critical Error running {model_name}: {e}")
            return False

    def execute(self, force_rerun=True):
        """Generates input files and runs the simulation loop."""
        print("\n--- STARTING SIMULATION LOOP (Paper-Grade) ---")
        start_time = time.time()
        
        for i, (logZ, logU, Teff) in enumerate(self.params):
            model_name = f"pilot_{i:03d}"
            full_path = os.path.join(self.raw_dir, model_name)
            
            # If force_rerun is False, we skip existing. 
            # But for Phase 2 validation, we usually force rerun.
            if not force_rerun and os.path.exists(full_path + '.out'):
                 print(f"⏩ Skipping {model_name} (Exists)")
                 continue

            # 1. Physics Configuration (Strict)
            cis = pc.CloudyInput(full_path)
            
            # Geometry & Intensity
            cis.set_radius(18.0)  # R_in = 10^18 cm (Fixed)
            cis.set_BB(Teff=Teff, lumi_unit='Ionization parameter', lumi_value=logU)
            cis.set_cste_density(2.0) # n_H = 100 cm^-3
            
            # Composition (NO GRAINS explicit)
            cis.set_other(f'abundances HII region no grains')
            cis.set_other(f'metals {logZ:.2f} log')
            
            # Stopping Criteria & Optimization
            cis.set_stop('temperature off = 4000') 
            cis.set_other('iterate')
            
            # Outputs
            cis.set_other('save overview ".ovr" last')
            cis.set_other('save lines, array ".lin" last units Angstroms') # Force units
            
            # Generate .in file
            cis.print_input(to_file=True, verbose=False)
            
            # 2. Run Simulation
            print(f"🚀 Running {i+1}/{len(self.params)}: {model_name}...", end='\r')
            self.run_manual_subprocess(model_name)

        elapsed = time.time() - start_time
        print(f"\n✅ Simulation finished in {elapsed:.1f} seconds.")


class DataParser:
    """
    Robust Parser V2.0.
    Reads .lin (Fluxes), .out (Convergence), and .ovr (Temperature).
    """
    
    def __init__(self, grid_object):
        self.grid = grid_object
        
    def _check_convergence(self, filepath_out):
        """Scans output for success message."""
        if not os.path.exists(filepath_out): return False
        with open(filepath_out, 'r', errors='ignore') as f:
            content = f.read()
            # Cloudy standard success message
            if "Cloudy exited OK" in content:
                return True
        return False

    def _get_mean_temperature(self, filepath_ovr):
        """Reads .ovr file to estimate mean Electron Temperature (Te)."""
        if not os.path.exists(filepath_ovr): return -99.9
        try:
            # .ovr file is a table. Col 0=Depth, Col 1=Te (usually)
            # We skip the first line (header)
            df_ovr = pd.read_csv(filepath_ovr, sep='\t', header=0)
            # Look for column like 'Te' or 'temp'
            for col in df_ovr.columns:
                if 'Te' in col or 'temp' in col.lower():
                    return df_ovr[col].mean() # Simple mean of the structure
            # Fallback if pandas fails on tab separation
            return -99.9
        except:
            return -99.9

    def _get_line_flux(self, filepath, target_wave, possible_labels):
        """Wavelength-anchored line extraction (The 'Smart' V3 logic)."""
        if not os.path.exists(filepath): return -99.9

        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('#'): continue
                parts = line.split()
                if len(parts) < 3: continue

                # Detect wavelength column
                wave_idx = -1
                for i, p in enumerate(parts):
                    if 'A' in p and p.replace('A','').replace('.','').isdigit():
                        try:
                            # Strict match < 1.0 Angstrom
                            if abs(float(p.replace('A','')) - target_wave) < 1.0:
                                wave_idx = i
                                break
                        except: continue
                
                if wave_idx == -1: continue

                # Check Labels
                full_label = "".join(parts[:wave_idx])
                match = False
                for lbl in possible_labels:
                    if lbl.replace(' ','').replace('_','') in full_label:
                        match = True
                        break
                
                if match and (wave_idx + 1 < len(parts)):
                    try: return float(parts[wave_idx+1])
                    except: pass
        return -99.9

    def process_grid(self):
        print("\n--- STARTING DATA EXTRACTION V2.0 ---")
        results = []
        
        for i, (logZ, logU, Teff) in enumerate(self.grid.params):
            model_name = f"pilot_{i:03d}"
            base_path = os.path.join(self.grid.raw_dir, model_name)
            
            # 1. Check Convergence
            converged = self._check_convergence(base_path + '.out')
            
            # 2. Get Physics Metadata
            te_mean = self._get_mean_temperature(base_path + '.ovr')
            
            # 3. Get Fluxes
            lin_file = base_path + '.lin'
            # H-beta (Normalization reference)
            hb = self._get_line_flux(lin_file, 4861.33, ['H1', 'Totl', 'H-CT'])
            
            row = {
                'id': i, 'logZ': logZ, 'logU': logU, 'Teff': Teff,
                'converged': converged,
                'Te_mean': te_mean,
                'Hb_flux': hb,
                'Ha_flux': self._get_line_flux(lin_file, 6562.81, ['H1', 'Totl']),
                'OIII_5007': self._get_line_flux(lin_file, 5007.00, ['Blnd', 'O3']),
                'OIII_4363': self._get_line_flux(lin_file, 4363.00, ['Blnd', 'O3']),
                'NII_6584': self._get_line_flux(lin_file, 6583.45, ['Blnd', 'N2', 'N 2']),
                'OII_3727_sum': self._get_line_flux(lin_file, 3727.00, ['Blnd', 'Totl'])
            }
            results.append(row)
            
        df = pd.DataFrame(results)
        
        # Output with Metadata Header support (Requires simple write)
        output_csv = os.path.join(self.grid.output_dir, 'pilot_grid_final.csv')
        
        # We save normally, metadata is implicit in column names for now
        df.to_csv(output_csv, index=False)
        
        print(f"✅ Data processed. Rows: {len(df)}")
        print(f"   Converged: {df['converged'].sum()}/{len(df)}")
        print(f"   Saved to: {output_csv}")
        return df

class Validator:
    """Validation plots."""
    
    @staticmethod
    def plot_bpt(df, output_dir):
        print("\n--- GENERATING BPT DIAGRAM ---")
        
        # Filter only converged models
        df_clean = df[df['converged'] == True].copy()
        
        # Calculate Ratios
        df_clean['log_N2_Ha'] = df_clean['NII_6584'] - df_clean['Ha_flux']
        df_clean['log_O3_Hb'] = df_clean['OIII_5007'] - df_clean['Hb_flux']
        
        plt.figure(figsize=(10, 8))
        sns.set_style("whitegrid")
        
        sns.scatterplot(
            data=df_clean, x='log_N2_Ha', y='log_O3_Hb',
            hue='logZ', size='logU',
            palette='viridis', sizes=(50, 200), edgecolor='k'
        )
        
        # Kauffmann+03
        x_line = np.linspace(-2.0, 0.0, 100)
        y_line = 0.61 / (x_line - 0.05) + 1.3
        plt.plot(x_line, y_line, 'r--', label='Kauffmann+03')
        
        plt.title('BPT Diagram (Robust Phase 2)', fontsize=16)
        plt.legend()
        plt.xlim(-2.5, 0.5); plt.ylim(-1.5, 1.5)
        
        out_path = os.path.join(output_dir, 'bpt_validation_v2.png')
        plt.savefig(out_path, dpi=150)
        print(f"✅ Plot saved: {out_path}")

if __name__ == "__main__":
    # 1. Initialize
    sim = SimulationGrid(OUTPUT_DIR)
    
    # 2. Run (Force Rerun to clean physics)
    sim.execute(force_rerun=True)
    
    # 3. Extract
    parser = DataParser(sim)
    df = parser.process_grid()
    
    # 4. Validate
    Validator.plot_bpt(df, OUTPUT_DIR)
