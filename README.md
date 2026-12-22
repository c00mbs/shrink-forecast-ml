# shrink-forecast-ml

Gradient-boosted regression trees, implemented from scratch in pure Python
(standard library only — no scikit-learn, no numpy), applied to forecasting
retail shrink (% of sales) from store operating characteristics. Includes
split-conformal prediction intervals, k-fold cross-validation, split-gain
feature importance, and a PSI drift check.

> **Data honesty:** the shrink dataset in this repo is
> **synthetic/fictional** (seeded formula in
> `src/shrink_forecast_ml/data.py`); results on it validate the
> *implementation* against a known generating process. v0.2 adds a
> **real-data** capstone on the closest licence-clean public analogue —
> next-7-day cancellation value share from UCI Online Retail
> (Chen 2015, CC BY 4.0) — because no public store-level shrink data
> exists. It is named a cancellation-loss proxy everywhere, never
> shrink, and its headline result is negative: under temporal
> validation neither model beats the train median
> (`docs/REAL_DATA_RESULTS.md`).

## Problem

Shrink (inventory loss as % of sales) is driven by interacting operational
factors — staffing, self-checkout share, foot traffic, training, camera
coverage — several of which plausibly act nonlinearly (threshold staffing
effects, saturating training returns, self-checkout × traffic interaction).
A linear model is misspecified for that structure; boosted trees can fit it,
but a point forecast alone is not decision-grade. This project pairs the
point model with distribution-free conformal intervals and a drift check so
the output says how uncertain it is and whether the inputs have moved.

## Architecture

```
src/shrink_forecast_ml/
  tree.py       CART regression tree: prefix-sum split search over thinned
                candidate thresholds, depth/leaf constraints, split gain
  boosting.py   Stochastic gradient boosting (squared loss): shrinkage,
                row subsampling, per-split feature subsampling
  linear.py     Ridge baseline (standardised, normal equations, Gauss-Jordan)
  conformal.py  Split conformal intervals, finite-sample corrected quantile
  drift.py      Population Stability Index per feature (quantile bins)
  metrics.py    MAE/RMSE/R2, k-fold, paired bootstrap CIs
  data.py       Seeded synthetic generator (documented formula)
  realdata.py   UCI Online Retail daily aggregation + lag features
  temporal.py   Expanding-window folds (purge) + decision-cost flagging
  config.py     Strict config validation (unknown keys / ranges rejected)
  __main__.py   Demo CLI
data/           Real daily aggregates (CC BY 4.0) + REAL_DATA_NOTICE.md
eval/           run_eval.py (synthetic) + run_real_eval.py (temporal)
tests/          22 unittest tests importing the real modules
docs/           METHODOLOGY.md, EVAL_RESULTS.md, REAL_DATA_RESULTS.md
```

## Quickstart

```bash
python3 -m unittest discover -s tests -v     # 22 tests
python3 eval/run_eval.py                     # synthetic, deterministic, ~20s
python3 eval/run_real_eval.py                # real data, temporal folds, ~3s
PYTHONPATH=src python3 -m shrink_forecast_ml config.example.json
docker build -t shrink-forecast-ml . && docker run --rm shrink-forecast-ml
```

No installation or dependencies required (Python 3.11+). `pyproject.toml`
is provided for packaging; `requirements.txt`/`requirements.lock` document
the empty dependency set.

## Measured results (synthetic data, seed 42)

Held-out test (n=400) after fitting on 900 rows and calibrating conformal
intervals on a disjoint 300:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Gradient-boosted trees | **0.2161** | **0.2717** | **0.7830** |
| Ridge regression | 0.2491 | 0.3045 | 0.7275 |
| Train mean | 0.4675 | 0.5832 | -0.0002 |

- 5-fold CV (non-test portion): MAE 0.2263, RMSE 0.2830, R² 0.7562.
- Paired bootstrap 95% CI for MAE(GBT) − MAE(ridge): **[-0.0479, -0.0186]**
  (excludes 0 on this synthetic process, whose nonlinearities are known by
  construction — see Limits).
- Conformal 90% intervals: coverage **0.9375**, mean width 0.9718
  (half-width 0.4859). Coverage above nominal is expected finite-sample
  behaviour of the corrected quantile, not a defect.
- Top split-gain importances: staffing 0.275, self-checkout share 0.240,
  foot traffic 0.159, prior shrink 0.151.
- PSI fit→test ≤ 0.049 per feature; under a simulated +0.25 self-checkout
  shift, PSI = 3.00 for that feature (drift check fires as designed).

Full protocol and numbers: [`docs/EVAL_RESULTS.md`](docs/EVAL_RESULTS.md).
Method and assumptions: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Real-data temporal results (v0.2) — the negative result

Target: next-7-trading-day cancellation share, UCI Online Retail
(CC BY 4.0), 270 samples. Expanding-window folds with 7-sample purge
(random k-fold would leak). Pooled MAE (percentage points): GBT 2.99,
ridge 3.15, **train median 2.58**, persistence 4.01; R² negative for
all. Temporal conformal coverage collapses to 0.67 in the December
fold. Decision cost: at FN:FP ≥ 5, flagging every week for audit
(cost 43) beats model-based flagging (GBT 52) — this forecast has no
decision value over trivial policies on this data, and the repo says
so instead of tuning until it looks deployable. Failure analysis
(regime shift PSI up to 1.83, calendar-feature extrapolation, spike
chasing): [`docs/REAL_DATA_RESULTS.md`](docs/REAL_DATA_RESULTS.md).

## Design decisions

- **From scratch, stdlib only** — every algorithm is readable end to end;
  split search uses sorted prefix sums so each feature costs O(n log n).
- **Ridge, not just the mean, as the baseline** — beating the mean proves
  little; the paired bootstrap against ridge is the honest comparison.
- **Split conformal over residual-normal intervals** — coverage guarantee
  needs only exchangeability, not Gaussian errors or a correct model.
- **Gain-weighted importance** — per-tree importances are weighted by each
  tree's total split gain, so late residual-fitting trees don't count equally
  with early ones. (Split-gain importance is still biased toward
  high-cardinality continuous features; treat as diagnostic, not causal.)
- **Strict config validation** — typos fail loudly instead of silently
  training the wrong model.

## Limits

- Synthetic data with a hand-written generating formula: the trees' edge
  over ridge partly reflects nonlinearities *built into* that formula. Real
  shrink data could be closer to linear, noisier, or driven by unobserved
  factors; nothing here estimates real-world performance.
- Conformal coverage is marginal, not per-store-format conditional, and
  breaks under distribution shift (hence the PSI check, whose 0.1/0.25
  cut-offs are heuristics, not guarantees).
- No categorical features, missing-value handling, monotonicity constraints,
  or hyperparameter search; hyperparameters are fixed and CV-reported.
- Real-data target is a cancellation-loss proxy from one online
  retailer (2010–2011), not shrink; one year of data cannot identify
  seasonality, and daily aggregates cannot see the wholesale-account
  concentration that drives the spikes.
- Pure Python: fine at this scale (1,600 rows), not a production trainer.
