# Evaluation results — measured, deterministic

> v0.1 synthetic evaluation, preserved as measured. Real-data v0.2 results: `docs/REAL_DATA_RESULTS.md`.

Command: `python3 eval/run_eval.py` (Python 3.12, stdlib only). Run three
times during development; output identical each time (all seeds fixed).
Data: synthetic/fictional, n=1600, seed=42. See METHODOLOGY.md for protocol.

```
dataset: SYNTHETIC (fictional), n=1600, seed=42, target=shrink % of sales
cv5 mae: mean=0.2263 folds=[0.2229, 0.2246, 0.2333, 0.2333, 0.2174]
cv5 rmse: mean=0.2830 folds=[0.2895, 0.28, 0.2912, 0.29, 0.2644]
cv5 r2: mean=0.7562 folds=[0.744, 0.7287, 0.7376, 0.7735, 0.7974]
test gbt: MAE=0.2161 RMSE=0.2717 R2=0.7830
test ridge: MAE=0.2491 RMSE=0.3045 R2=0.7275
test mean: MAE=0.4675 RMSE=0.5832 R2=-0.0002
gbt MAE bootstrap 95% CI: [0.2010, 0.2323]
MAE(gbt)-MAE(ridge) paired bootstrap 95% CI: [-0.0479, -0.0186]
conformal alpha=0.10 half_width=0.4859 coverage=0.9375 mean_width=0.9718 n_cal=300
feature importance (split gain): staffing_per_1k_sqft=0.2753, self_checkout_share=0.2402, foot_traffic_k_week=0.1588, prior_shrink_pct=0.1509, store_size_k_sqft=0.0675, inventory_turns=0.0411, cameras_per_1k_sqft=0.0374, training_hours=0.0289
PSI fit->test: store_size_k_sqft=0.0179, staffing_per_1k_sqft=0.0360, training_hours=0.0159, cameras_per_1k_sqft=0.0315, inventory_turns=0.0100, foot_traffic_k_week=0.0194, self_checkout_share=0.0485, prior_shrink_pct=0.0402
PSI under simulated self-checkout shift: self_checkout_share=2.9958 (large shift (heuristic))
train loss first=0.3197 last=0.0364
```

## Reading these numbers
- Test RMSE 0.2717 vs the generating noise floor sd=0.25: the model is near
  the best achievable on this process; remaining error is mostly irreducible.
- The GBT-vs-ridge gap is real *on this synthetic process* (paired CI
  excludes 0) and partly by construction (known nonlinearities). It does not
  transfer as a claim about real shrink data.
- Conformal coverage 0.9375 at 90% nominal: conservative finite-sample
  behaviour with n_cal=300; width ~0.97 shrink-points is the honest price of
  90% marginal coverage here.
- Tests: 14 unittest tests, all passing.
