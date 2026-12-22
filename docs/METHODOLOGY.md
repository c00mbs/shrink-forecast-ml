# Methodology

## Generating process (synthetic)
`data.generate_dataset(n=1600, seed=42)` draws 8 store features and computes
shrink % from a documented formula containing: linear terms (staffing, turns,
traffic, prior shrink), saturating terms (`1-exp(-training/8)`,
`log1p(cameras)`), a quadratic self-checkout term, a self-checkout × traffic
interaction, a low-staffing threshold (+0.50 below 0.68 staff/1k sq ft), a
sinusoidal store-size term, and Gaussian noise (sd 0.25, the irreducible
floor: no model can expect RMSE below ~0.25 on this process; the GBT's
0.2717 is close to that floor). Target clipped to [0.15, 8.0].

## Model
Stochastic gradient boosting, squared-error loss: F0 = mean(y); 250 stages,
learning rate 0.05, depth-3 CART trees, min leaf 10, row subsample 0.8,
feature subsample 0.85 per split. All randomness from one seeded RNG, so a
fit is exactly reproducible. Split search: per feature, sort once, prefix
sums of y and y² give every candidate split's SSE; candidates thinned to 32
midpoints. No early stopping — hyperparameters are fixed a priori and
reported via CV rather than tuned on the test set.

## Evaluation protocol
1600 rows → 25% test (400), untouched until scoring. Remaining 1200:
5-fold CV for a stability read; then a 900/300 fit/calibration split for the
final model + conformal. Baselines (mean, ridge α=1.0 on standardised
features) fit on the same 900. Uncertainty on the headline comparison is a
paired percentile bootstrap (1,000 resamples of test pairs) for
MAE(GBT) − MAE(ridge), which respects the pairing instead of comparing two
independent CIs.

## Conformal intervals
Split conformal, α=0.10: half-width = the ceil((n+1)(1-α))/n quantile of
calibration absolute residuals (n=300). Marginal coverage ≥ 90% under
exchangeability of calibration and future points. Not conditional coverage;
not valid under shift.

## Drift
PSI per feature with reference-quantile bins (10), ε-smoothing. 0.1/0.25
verdict cut-offs are labelled heuristics in code and output. PSI detects
input movement, not performance degradation (that needs labels).

## Threats to validity
Synthetic process favours trees by construction; single seed for the headline
split (mitigated by CV + bootstrap, not eliminated); importance is split-gain
(biased, non-causal); no temporal structure — real shrink forecasting would
need time-aware splits, which random k-fold would leak across.
