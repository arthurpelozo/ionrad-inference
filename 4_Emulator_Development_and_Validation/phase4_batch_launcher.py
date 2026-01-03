#!/usr/bin/env python
"""
Phase 4 Batch Runner: Deploy 9-line model to full 200k sample
==============================================================

Launches parallel batch inference for all remaining galaxies.
Uses PowerShell-native parallel execution for Windows.

Author: AI Assistant + User
Date: January 2, 2026
"""

import os
import subprocess
import argparse
from pathlib import Path


def get_completed_rows(artifacts_dir: str) -> set:
    """
    Find which rows have already been processed.
    
    Parameters
    ----------
    artifacts_dir : str
        Directory containing posterior files
        
    Returns
    -------
    set
        Set of completed row indices
    """
    import glob
    import re
    
    pattern = os.path.join(artifacts_dir, "posterior_emulator_samples_row*.csv")
    files = glob.glob(pattern)
    
    completed = set()
    for f in files:
        match = re.search(r'row(\d+)', f)
        if match:
            completed.add(int(match.group(1)))
    
    return completed


def generate_row_list(total_rows: int, artifacts_dir: str, output_file: str = "rows_to_process.txt"):
    """
    Generate list of rows that need processing.
    
    Parameters
    ----------
    total_rows : int
        Total number of rows in dataset
    artifacts_dir : str
        Directory to check for existing posteriors
    output_file : str
        File to write row indices to
    """
    completed = get_completed_rows(artifacts_dir)
    remaining = set(range(total_rows)) - completed
    
    print(f"Total rows: {total_rows}")
    print(f"Already completed: {len(completed)}")
    print(f"Remaining: {len(remaining)}")
    
    # Write to file
    with open(output_file, 'w') as f:
        for row in sorted(remaining):
            f.write(f"{row}\n")
    
    print(f"Wrote {len(remaining)} row indices to {output_file}")
    return len(remaining)


def launch_powershell_parallel(
    obs_csv: str,
    artifacts_dir: str,
    line_set: str = "logz_auroral",
    n_jobs: int = 8,
    row_list_file: str = "rows_to_process.txt"
):
    """
    Launch PowerShell parallel batch job.
    
    Parameters
    ----------
    obs_csv : str
        Path to observations CSV
    artifacts_dir : str
        Output directory for posteriors
    line_set : str
        Line set to use
    n_jobs : int
        Number of parallel jobs
    row_list_file : str
        File containing row indices to process
    """
    # PowerShell parallel command
    ps_command = f"""
$rows = Get-Content "{row_list_file}"
$rows | ForEach-Object -Parallel {{
    $row = $_
    python src/infer_continuous.py `
        --artifacts "{artifacts_dir}" `
        --obs "{obs_csv}" `
        --row $row `
        --use-{line_set.replace('_', '-')}-lines
}} -ThrottleLimit {n_jobs}
"""
    
    print("="*60)
    print("LAUNCHING PHASE 4 BATCH INFERENCE")
    print("="*60)
    print(f"Observations: {obs_csv}")
    print(f"Artifacts: {artifacts_dir}")
    print(f"Line set: {line_set}")
    print(f"Parallel jobs: {n_jobs}")
    print(f"Row list: {row_list_file}")
    print("="*60)
    print("\nTo launch, run this PowerShell command:")
    print(ps_command)
    print("\nOr save to file and run:")
    print("  PowerShell -File run_batch.ps1")
    
    # Save to file
    with open("run_phase4_batch.ps1", 'w') as f:
        f.write(ps_command)
    
    print("\nSaved PowerShell script to: run_phase4_batch.ps1")
    print("\nESTIMATED TIMELINE:")
    with open(row_list_file) as f:
        n_rows = sum(1 for _ in f)
    hours = (n_rows / n_jobs) * 2.5 / 60  # ~2.5 min per row
    days = hours / 24
    print(f"  Rows to process: {n_rows}")
    print(f"  Time per row: ~2.5 minutes")
    print(f"  Total time: ~{hours:.1f} hours ({days:.1f} days)")
    

def main():
    parser = argparse.ArgumentParser(
        description="Phase 4: Batch inference deployment"
    )
    parser.add_argument(
        '--obs',
        default='data/processed/galaxies_science_ready_dereddened.csv',
        help='Path to observations CSV'
    )
    parser.add_argument(
        '--artifacts',
        default='models/emulator_extended',
        help='Output directory for posteriors'
    )
    parser.add_argument(
        '--line-set',
        default='logz_auroral',
        help='Line set to use (default: logz_auroral)'
    )
    parser.add_argument(
        '--n-jobs',
        type=int,
        default=8,
        help='Number of parallel jobs (default: 8)'
    )
    parser.add_argument(
        '--total-rows',
        type=int,
        default=200974,
        help='Total rows in dataset'
    )
    parser.add_argument(
        '--launch',
        action='store_true',
        help='Actually launch the batch job (default: just prepare)'
    )
    
    args = parser.parse_args()
    
    # Generate list of rows to process
    print("\n[1/2] Generating row list...")
    n_remaining = generate_row_list(
        args.total_rows,
        args.artifacts,
        "rows_to_process.txt"
    )
    
    if n_remaining == 0:
        print("\n✅ All rows already processed! Nothing to do.")
        return
    
    # Prepare PowerShell command
    print("\n[2/2] Preparing batch command...")
    launch_powershell_parallel(
        args.obs,
        args.artifacts,
        args.line_set,
        args.n_jobs,
        "rows_to_process.txt"
    )
    
    if args.launch:
        print("\n[LAUNCH] Starting batch job...")
        subprocess.run(["PowerShell", "-File", "run_phase4_batch.ps1"])
    else:
        print("\n[DRY RUN] Batch prepared. To launch, run:")
        print("     python src/phase4_batch_launcher.py --launch")
        print("  OR:")
        print("     PowerShell -File run_phase4_batch.ps1")


if __name__ == '__main__':
    main()
