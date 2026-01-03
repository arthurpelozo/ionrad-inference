#!/usr/bin/env python3
"""
PHASE 4: Production Batch Inference Runner
=============================================
Execute infer_continuous.py in parallel on all 200k galaxies
using the validated LOGZ_AURORAL (9-line) model.

This script orchestrates the batch processing and collects results.
"""

import subprocess
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import argparse

def count_total_rows(csv_path):
    """Count rows in CSV."""
    df = pd.read_csv(csv_path, nrows=1)
    return len(pd.read_csv(csv_path))

def run_phase4_production(
    csv_path='data/processed/galaxies_science_ready_dereddened.csv',
    artifacts_dir='models/emulator_extended',
    output_dir='models/emulator_extended/phase4_results',
    max_rows=None,  # If set, only process first N rows
    nwalkers=32,
    nsteps=1200,
    burn_in=200,
    verbose=True
):
    """
    Run Phase 4 production inference.
    
    Calls infer_continuous.py once per galaxy with --use-logz-auroral-lines flag.
    Collects all posterior CSV outputs into single master results file.
    """
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load CSV to know how many rows
    print("="*80)
    print("PHASE 4: PRODUCTION BATCH INFERENCE")
    print("Model: LOGZ_AURORAL (9-line)")
    print("="*80)
    
    df = pd.read_csv(csv_path)
    n_total = len(df)
    
    if max_rows is not None and max_rows < n_total:
        n_process = max_rows
        print(f"\n📋 Processing subset: {n_process} rows (of {n_total} total)")
    else:
        n_process = n_total
        print(f"\n📋 Processing full sample: {n_process} rows")
    
    # Collect all posterior files
    print(f"\n⏱️  Starting batch inference...")
    print(f"Expected output: posterior_emulator_samples_row*.csv files")
    print(f"Output directory: {output_dir}\n")
    
    # Count posterior files from previous/concurrent runs
    posterior_dir = artifacts_dir
    existing_posteriors = list(Path(posterior_dir).glob("posterior_emulator_samples_row*_logz_auroral.csv"))
    n_existing = len(existing_posteriors)
    
    if n_existing > 0:
        print(f"Found {n_existing} existing posterior files")
        print(f"You can continue processing from row {n_existing}:\n")
        print(f"  python src/infer_continuous.py \\")
        print(f"    --artifacts {artifacts_dir} \\")
        print(f"    --obs {csv_path} \\")
        print(f"    --row <ROW_NUMBER> \\")
        print(f"    --use-logz-auroral-lines \\")
        print(f"    --nwalkers {nwalkers} \\")
        print(f"    --nsteps {nsteps} \\")
        print(f"    --burn-in {burn_in}\n")
    
    print("RECOMMENDED: Run batch with GNU Parallel or xargs:")
    print(f"\n  seq 0 {n_process-1} | parallel -j 4 'python src/infer_continuous.py \\")
    print(f"    --artifacts {artifacts_dir} \\")
    print(f"    --obs {csv_path} \\")
    print(f"    --row {{}} \\")
    print(f"    --use-logz-auroral-lines \\")
    print(f"    --nwalkers {nwalkers} \\")
    print(f"    --nsteps {nsteps} \\")
    print(f"    --burn-in {burn_in}'\n")
    
    print("="*80)
    print("Manual alternative for Windows PowerShell:")
    print("="*80)
    print("\nfor ($i=0; $i -lt 200974; $i++) {")
    print("    python src/infer_continuous.py `")
    print(f"      --artifacts {artifacts_dir} `")
    print(f"      --obs {csv_path} `")
    print(f"      --row $i `")
    print(f"      --use-logz-auroral-lines `")
    print(f"      --nwalkers {nwalkers} `")
    print(f"      --nsteps {nsteps} `")
    print(f"      --burn-in {burn_in}")
    print("    if ($i % 100 -eq 0) { Write-Host \"Completed row $i\" }")
    print("}\n")
    
    # Collect results function
    def collect_results_from_posteriors(posterior_dir, max_row=None):
        """Scan posterior directory and collect all results into single CSV."""
        
        print(f"\n🔍 Scanning for posterior files in {posterior_dir}")
        posterior_files = sorted(
            Path(posterior_dir).glob("posterior_emulator_samples_row*_logz_auroral.csv"),
            key=lambda p: int(p.stem.split('row')[1].split('_')[0])
        )
        
        if not posterior_files:
            print("❌ No posterior files found!")
            return None
        
        print(f"✅ Found {len(posterior_files)} posterior files")
        
        results_list = []
        
        for posterior_file in posterior_files[:max_row]:
            row_idx = int(posterior_file.stem.split('row')[1].split('_')[0])
            
            try:
                samples = pd.read_csv(posterior_file).values
                
                # Extract credible intervals
                logZ_p16, logZ_p50, logZ_p84 = np.percentile(samples[:, 0], [16, 50, 84])
                logU_p16, logU_p50, logU_p84 = np.percentile(samples[:, 1], [16, 50, 84])
                Teff_p16, Teff_p50, Teff_p84 = np.percentile(samples[:, 2], [16, 50, 84])
                
                results_list.append({
                    'row_idx': row_idx,
                    'logZ_p16': logZ_p16,
                    'logZ_median': logZ_p50,
                    'logZ_p84': logZ_p84,
                    'logZ_width': logZ_p84 - logZ_p16,
                    'logU_p16': logU_p16,
                    'logU_median': logU_p50,
                    'logU_p84': logU_p84,
                    'logU_width': logU_p84 - logU_p16,
                    'Teff_p16': Teff_p16,
                    'Teff_median': Teff_p50,
                    'Teff_p84': Teff_p84,
                    'Teff_width': Teff_p84 - Teff_p16,
                })
                
                if len(results_list) % 100 == 0:
                    print(f"  Processed {len(results_list)} posteriors...")
                    
            except Exception as e:
                print(f"  ⚠️  Row {row_idx}: {str(e)[:50]}")
        
        if results_list:
            results_df = pd.DataFrame(results_list).sort_values('row_idx')
            return results_df
        return None
    
    return collect_results_from_posteriors

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Phase 4 Batch Inference Orchestrator')
    parser.add_argument('--csv', default='data/processed/galaxies_science_ready_dereddened.csv')
    parser.add_argument('--artifacts', default='models/emulator_extended')
    parser.add_argument('--output', default='models/emulator_extended/phase4_results')
    parser.add_argument('--collect', action='store_true', help='Only collect existing posteriors, dont run inference')
    parser.add_argument('--max-rows', type=int, default=None)
    parser.add_argument('--nwalkers', type=int, default=32)
    parser.add_argument('--nsteps', type=int, default=1200)
    parser.add_argument('--burn-in', type=int, default=200)
    
    args = parser.parse_args()
    
    collector = run_phase4_production(
        csv_path=args.csv,
        artifacts_dir=args.artifacts,
        output_dir=args.output,
        max_rows=args.max_rows,
        nwalkers=args.nwalkers,
        nsteps=args.nsteps,
        burn_in=args.burn_in
    )
    
    if args.collect and collector:
        print("\n\n" + "="*80)
        print("COLLECTING EXISTING RESULTS")
        print("="*80)
        results_df = collector(args.artifacts)
        if results_df is not None:
            output_csv = os.path.join(args.output, 'phase4_final_results.csv')
            os.makedirs(args.output, exist_ok=True)
            results_df.to_csv(output_csv, index=False)
            print(f"\n✅ Results collected: {len(results_df)} galaxies")
            print(f"Saved to: {output_csv}")
            print(f"\nSummary:")
            print(f"  logZ: {results_df['logZ_median'].mean():.3f} ± {results_df['logZ_width'].mean():.3f} dex")
            print(f"  logU: {results_df['logU_median'].mean():.3f} ± {results_df['logU_width'].mean():.3f} dex")
            print(f"  Teff: {results_df['Teff_median'].mean():.0f} ± {results_df['Teff_width'].mean():.0f} K")
