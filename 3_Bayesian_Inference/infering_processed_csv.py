# --- PHASE 3: Baseline Inference from Processed CSV ---
import os
import importlib
import numpy as np
import baseline_inference as bi

# Reload the module to ensure latest code changes are used in the notebook
i = importlib.reload(bi)
BaselineInference = i.BaselineInference

print(f"Working directory: {os.getcwd()}")

# Resolve grid CSV path across Windows/WSL
possible_grid_paths = [
    'data/simulations/pilot_grid/pilot_grid_final.csv',
    'data/processed/pilot_grid_final.csv',
    r'C:\Users\arthu\Downloads\IonRad Inference\data\processed\pilot_grid_final.csv'
]
grid_path = None
for p in possible_grid_paths:
    if os.path.exists(p):
        grid_path = p
        print(f"✅ Grid CSV found: {grid_path}")
        break
if grid_path is None:
    raise FileNotFoundError("pilot_grid_final.csv not found in expected locations.")

# Initialize inference with explicit grid path
inference = BaselineInference(grid_csv_path=grid_path)

# Resolve Phase 1 processed CSV
possible_csv_paths = []
if 'PROCESSED_PATH' in globals():
    possible_csv_paths.append(PROCESSED_PATH)
possible_csv_paths += [
    'data/processed/galaxies_science_ready_dereddened.csv',
    '../data/processed/galaxies_science_ready_dereddened.csv',
    r'C:\Users\arthu\Downloads\IonRad Inference\data\processed\galaxies_science_ready_dereddened.csv'
]
csv_path = None
for p in possible_csv_paths:
    if os.path.exists(p):
        csv_path = p
        print(f"✅ Phase 1 CSV found: {csv_path}")
        break
if csv_path is None:
    raise FileNotFoundError("galaxies_science_ready_dereddened.csv not found.")

# Build observation and run inference
obs_y, obs_sigma, upper_mask = inference.load_observation_from_csv(csv_path, row_idx=0)
print("Observation y:", [f"{v:.3f}" if isinstance(v, (float, np.floating)) and not np.isnan(v) else "nan" for v in obs_y])
print("Observation σ:", [f"{v:.3f}" if isinstance(v, (float, np.floating)) and not np.isnan(v) else "nan" for v in obs_sigma])
print("Upper-limit mask:", upper_mask)

post_df = inference.run_inference(obs_y, obs_sigma, use_upper_limits=True, upper_lim_mask=upper_mask)

# Diagnostics and exports
# Choose output directory based on grid location
output_dir = os.path.dirname(grid_path)
os.makedirs(output_dir, exist_ok=True)
inference.plot_posterior_diagnostics(output_dir=output_dir)
inference.plot_posterior_scatter(output_dir=output_dir)

out_csv = os.path.join(output_dir, 'posterior_from_phase1.csv')
post_df.to_csv(out_csv, index=False)
inference.print_credible_intervals()

print(f"✅ Saved {out_csv}")
