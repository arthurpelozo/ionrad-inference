"""
Cloudy Simulation Pipeline
Author: Arthur (Ionrad Project)
Date: December 2025

Description:
    This script orchestrates the generation of synthetic HII region spectra.
    1. Runs a grid of Cloudy simulations (varying Z, U, Teff).
    2. Parses raw text outputs (.lin files) to extract robust emission line fluxes.
    3. Validates the physics by plotting a BPT Diagram.

Requirements:
    - Cloudy c17.03 executable installed.
    - Python environment with: numpy, pandas, matplotlib, seaborn, pyCloudy.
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
# UPDATE THESE PATHS TO MATCH YOUR SYSTEM
CLOUDY_EXE = '/home/arthu/research/cloudy/c17.03/source/cloudy.exe'
CLOUDY_DATA = '/home/arthu/research/cloudy/c17.03/data'
OUTPUT_DIR = '/home/arthu/ionrad/data/simulations/pilot_grid/'

# ENVIRONMENT SETUP
os.environ['CLOUDY_DATA_PATH'] = CLOUDY_DATA
pc.config.cloudy_exe = CLOUDY_EXE

class SimulationGrid:
    """Handles the definition and execution of Cloudy models."""
    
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
        """
        Executes Cloudy using subprocess to avoid pyCloudy/WSL timeouts.
        Returns True if successful.
        """
        try:
            cmd = [CLOUDY_EXE, '-r', model_name]
            env = os.environ.copy()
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
            print(f"❌ Error running {model_name}: {e}")
            return False

    def execute(self):
        """Generates input files and runs the simulation loop."""
        print("\n--- STARTING SIMULATION LOOP ---")
        start_time = time.time()
        
        for i, (logZ, logU, Teff) in enumerate(self.params):
            model_name = f"pilot_{i:03d}"
            full_path = os.path.join(self.raw_dir, model_name)
            
            # Skip if output already exists (resume capability)
            if os.path.exists(full_path + '.out') and os.path.exists(full_path + '.lin'):
                print(f"⏩ Skipping {model_name} (Already exists)")
                continue

            # 1. Configure Cloudy Input
            cis = pc.CloudyInput(full_path)
            cis.set_radius(18.0)  # Fixed inner radius for U convergence
            cis.set_BB(Teff=Teff, lumi_unit='Ionization parameter', lumi_value=logU)
            cis.set_cste_density(2.0) # n_H = 100 cm^-3
            cis.set_other(f'abundances HII region no grains')
            cis.set_other(f'metals {logZ:.2f} log')
            cis.set_stop('temperature off = 4000') # Stop at recombination zone
            cis.set_other('iterate')
            cis.set_other('save overview ".ovr" last')
            cis.set_other('save lines, array ".lin" last')
            
            # Generate .in file
            cis.print_input(to_file=True, verbose=False)
            
            # 2. Run Simulation
            print(f"🚀 Running {i+1}/{len(self.params)}: {model_name}...")
            self.run_manual_subprocess(model_name)

        elapsed = time.time() - start_time
        print(f"✅ Simulation finished in {elapsed:.1f} seconds.")


class DataParser:
    """Robust parser for Cloudy .lin text files."""
    
    def __init__(self, grid_object):
        self.grid = grid_object
        
    def _get_line_flux(self, filepath, target_wave, possible_labels):
        """
        Scans a .lin file for a specific wavelength and label signature.
        """
        if not os.path.exists(filepath):
            return -99.9

        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('#'): continue
                parts = line.split()
                if len(parts) < 3: continue

                # Detect wavelength column (ends with 'A')
                wave_idx = -1
                wave_val = 0.0
                for i, p in enumerate(parts):
                    if 'A' in p and p.replace('A','').replace('.','').isdigit():
                        try:
                            wave_val = float(p.replace('A',''))
                            wave_idx = i
                            break
                        except: continue
                
                if wave_idx == -1: continue

                # Check Wavelength Match (Tolerance < 1.0 Angstrom)
                if abs(wave_val - target_wave) < 1.0:
                    # Check Label Match
                    full_label_str = "".join(parts[:wave_idx]) # Reconstruct messy labels
                    match = False
                    for lbl in possible_labels:
                        clean_lbl = lbl.replace(' ','').replace('_','')
                        if clean_lbl in full_label_str:
                            match = True
                            break
                    
                    if match:
                        # Flux is usually the next column
                        if wave_idx + 1 < len(parts):
                            try: return float(parts[wave_idx+1])
                            except: pass
        return -99.9

    def process_grid(self):
        print("\n--- STARTING DATA EXTRACTION (SMART PARSER) ---")
        results = []
        
        for i, (logZ, logU, Teff) in enumerate(self.grid.params):
            model_name = f"pilot_{i:03d}"
            lin_file = os.path.join(self.grid.raw_dir, f"{model_name}.lin")
            
            # Extraction Logic (Wavelength, [Labels])
            ha = self._get_line_flux(lin_file, 6562.81, ['H1', 'Totl', 'H-CT'])
            # Fallback for Ha
            if ha == -99.9: ha = self._get_line_flux(lin_file, 6563.0, ['H1', 'Totl'])

            hb = self._get_line_flux(lin_file, 4861.33, ['H1', 'Totl', 'H-CT'])
            o3 = self._get_line_flux(lin_file, 5007.00, ['Blnd', 'O3'])
            o3_aur = self._get_line_flux(lin_file, 4363.00, ['Blnd', 'O3'])
            n2 = self._get_line_flux(lin_file, 6583.45, ['Blnd', 'N2', 'N 2'])
            o2 = self._get_line_flux(lin_file, 3727.00, ['Blnd', 'Totl'])

            results.append({
                'id': i, 'logZ': logZ, 'logU': logU, 'Teff': Teff,
                'Ha_flux': ha, 'Hb_flux': hb,
                'OIII_5007': o3, 'OIII_4363': o3_aur,
                'NII_6584': n2, 'OII_3727_sum': o2
            })
            
        df = pd.DataFrame(results)
        output_csv = os.path.join(self.grid.output_dir, 'pilot_grid_final.csv')
        df.to_csv(output_csv, index=False)
        print(f"✅ Data extracted and saved to: {output_csv}")
        return df

class Validator:
    """Validation plots (BPT Diagram)."""
    
    @staticmethod
    def plot_bpt(df, output_dir):
        print("\n--- GENERATING BPT DIAGRAM ---")
        
        # Calculate Ratios
        df['log_N2_Ha'] = df['NII_6584'] - df['Ha_flux']
        df['log_O3_Hb'] = df['OIII_5007'] - df['Hb_flux']
        
        plt.figure(figsize=(10, 8))
        sns.set_style("whitegrid")
        
        # Plot Points
        sns.scatterplot(
            data=df, x='log_N2_Ha', y='log_O3_Hb',
            hue='logZ', size='logU',
            palette='viridis', sizes=(50, 200), edgecolor='k'
        )
        
        # Kauffmann+03 Line
        x_line = np.linspace(-2.0, 0.0, 100)
        y_line = 0.61 / (x_line - 0.05) + 1.3
        plt.plot(x_line, y_line, 'r--', label='Kauffmann+03 (SF Limit)')
        
        plt.title('BPT Diagram - Pilot Grid Validation', fontsize=16)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xlim(-2.5, 0.5)
        plt.ylim(-1.5, 1.5)
        plt.tight_layout()
        
        out_path = os.path.join(output_dir, 'bpt_validation.png')
        plt.savefig(out_path, dpi=150)
        print(f"✅ Validation plot saved to: {out_path}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # 1. Initialize Grid
    sim = SimulationGrid(OUTPUT_DIR)
    
    # 2. Run Physics (Cloudy)
    sim.execute()
    
    # 3. Extract Data (ETL)
    parser = DataParser(sim)
    df = parser.process_grid()
    
    # 4. Validate (Plot)
    Validator.plot_bpt(df, OUTPUT_DIR)
