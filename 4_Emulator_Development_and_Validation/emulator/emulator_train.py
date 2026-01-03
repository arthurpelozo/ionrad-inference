"""
Phase 4 Emulator Training
- Trains a simple MLP surrogate on the refined grid to predict log-ratios
- Persists model and scalers for continuous inference
"""

import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


TARGET_SETS = {
    'strong3': ['OIII5007_Hb', 'NII6584_Ha', 'OII3727_Hb'],
    'all4': ['OIII5007_Hb', 'NII6584_Ha', 'OII3727_Hb', 'OIII4363_5007'],
    # Full extended set (15 ratios) from generate_extended_grid.py
    'all15': [
        'OIII5007_Hb', 'OIII4959_Hb', 'OIII4363_5007', 'OIII4363_Hb',
        'NII6584_Ha', 'NII6548_Ha', 'SII6717_Ha', 'SII6731_Ha',
        'OII3727_Hb', 'HeI5876_Hb', 'OI6300_Ha', 'ArIII7135_Hb',
        'NeIII3869_Hb', 'Hd_Hb', 'Hg_Hb'
    ],
}


def load_grid(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Grid CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)

    # Ensure base flux columns exist
    flux_cols = ['Hb_flux', 'Ha_flux', 'OIII_5007', 'OIII_4363', 'NII_6584', 'OII_3727_sum']
    missing_flux = [c for c in flux_cols if c not in df.columns]
    if missing_flux:
        raise ValueError(f"Missing flux columns in grid CSV: {missing_flux}")

    # Compute ratios if not present
    if 'OIII5007_Hb' not in df.columns:
        df['OIII5007_Hb'] = np.log10(df['OIII_5007'] / df['Hb_flux'])
    if 'NII6584_Ha' not in df.columns:
        df['NII6584_Ha'] = np.log10(df['NII_6584'] / df['Ha_flux'])
    if 'OII3727_Hb' not in df.columns:
        df['OII3727_Hb'] = np.log10(df['OII_3727_sum'] / df['Hb_flux'])
    if 'OIII4363_5007' not in df.columns:
        df['OIII4363_5007'] = np.log10(df['OIII_4363'] / df['OIII_5007'])

    return df
    return df


def prep_data(df: pd.DataFrame, target_names):
    required = ['logZ', 'logU', 'Teff'] + list(target_names)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in grid CSV: {missing}")
    X = df[['logZ', 'logU', 'Teff']].values
    y = df[target_names].values
    x_scaler = StandardScaler().fit(X)
    y_scaler = StandardScaler().fit(y)
    Xn = x_scaler.transform(X)
    yn = y_scaler.transform(y)
    return Xn, yn, x_scaler, y_scaler


def train_model(Xn, yn, hidden=(64, 64), seed=42):
    mlp = MLPRegressor(hidden_layer_sizes=hidden,
                       activation='relu',
                       solver='adam',
                       max_iter=500,
                       random_state=seed,
                       early_stopping=True,
                       n_iter_no_change=20,
                       validation_fraction=0.15)
    mlp.fit(Xn, yn)
    return mlp


def evaluate(model, Xn_test, yn_test):
    preds = model.predict(Xn_test)
    mse = mean_squared_error(yn_test, preds, multioutput='raw_values')
    rmse = np.sqrt(mse)
    return rmse.tolist()


def main():
    parser = argparse.ArgumentParser(description="Train Phase 4 emulator on refined grid")
    parser.add_argument('--grid', default='data/processed/refined_grid_final.csv', help='Path to refined grid CSV')
    parser.add_argument('--outdir', default='data/simulations/refined_grid', help='Output directory for artifacts')
    parser.add_argument('--hidden', nargs='+', type=int, default=[64, 64], help='Hidden layer sizes')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--targets', choices=list(TARGET_SETS.keys()), default='all4', help='Which target set to train on')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = load_grid(args.grid)

    target_names = TARGET_SETS[args.targets]
    Xn, yn, x_scaler, y_scaler = prep_data(df, target_names)

    X_train, X_test, y_train, y_test = train_test_split(Xn, yn, test_size=0.15, random_state=args.seed)

    model = train_model(X_train, y_train, hidden=tuple(args.hidden), seed=args.seed)
    rmse = evaluate(model, X_test, y_test)

    # Persist artifacts
    joblib.dump(model, os.path.join(args.outdir, 'emulator.joblib'))
    joblib.dump(x_scaler, os.path.join(args.outdir, 'x_scaler.joblib'))
    joblib.dump(y_scaler, os.path.join(args.outdir, 'y_scaler.joblib'))

    metrics = {
        'target_names': target_names,
        'rmse_per_target': {name: rmse[i] for i, name in enumerate(target_names)},
        'sigma_emu': rmse,  # use RMSE as σ_emu per target
        'hidden_layers': args.hidden,
        'seed': args.seed
    }
    with open(os.path.join(args.outdir, 'emulator_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    print("✅ Emulator trained and saved.")
    print(f"Targets: {target_names}")
    print(f"RMSE per target: {metrics['rmse_per_target']}")
    print(f"Artifacts in: {args.outdir}")


if __name__ == '__main__':
    main()
