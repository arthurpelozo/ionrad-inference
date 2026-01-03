# Phase 4 Physics & Math Notes (Concise)

Purpose: Capture the minimal physical and statistical assumptions specific to Phase 4 (emulator + Bayesian inference) so they travel with the run book.

## Physical Model
- Regime: Photoionization + thermal equilibrium; electron temperature is derived by heating/cooling balance, not free.
- Parameters inferred: logZ, logU, Teff (35k–50k), with fixed density n_H=100 cm⁻³ and radiation-bounded geometry.
- Lines used (production): LOGZ_AURORAL = NII6584_Ha, NII6548_Ha, SII6731_Ha, SII6717_Ha, OII3727_Hb, OIII5007_Hb, OIII4959_Hb, OIII4363_5007, OIII4363_Hb.
- Excluded diagnostics: Balmer auroral Hg/Hd (RMSE ≈ 1.11), other extensions (OI, NeIII, ArIII) underperformed.

## Emulator
- Surrogate: MLPRegressor (2×64 hidden units, seed=42).
- Inputs: [logZ, logU, Teff]; Outputs: 15 log-ratios; scaling: z-score.
- Uncertainty: σ_emu = per-line val RMSE; total variance Σ² = σ_obs² + σ_emu².

## Likelihood
- Detections: Gaussian with Σ² per line.
- Upper limits: Gaussian CDF.
- Priors: flat in grid bounds (logZ [-1.5,0], logU [-4,-2], Teff [35k,50k]).

## Sampling
- Default production: emcee, nwalkers=16, nsteps=800, burn-in=200, thin=2.
- MAP fallback: L-BFGS-B with same bounds; use `--map-only` to skip MCMC when storage is critical.

## Quality Checks
- Coverage: R-hat ≈ 1, ESS > 200 on pilots.
- Emulator quality: OIII4363_5007 RMSE 0.031 (temperature anchor); bad lines excluded.
- Correlations (current logz_auroral batch): ρ(logZ,logU) ≈ 0.68, ρ(logZ,Teff) ≈ -0.48, ρ(logU,Teff) ≈ -0.48.

## Outputs
- Per-galaxy posteriors: one CSV (or gz) per row with columns logZ, logU, Teff.
- Aggregated: results/phase5/phase5_aggregated_posteriors.csv + stats/plots.

## References
- Theory: docs/mathematical_formulation.md
- Data model: docs/PHASE4_DATA_MODEL.md
- Run instructions: PHASE4_REPRO_RUNBOOK.md

End of notes.
