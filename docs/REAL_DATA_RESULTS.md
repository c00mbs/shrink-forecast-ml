# Real-data results — shrink-forecast-ml v0.2

Measured 2026-12-22, `python3 eval/run_real_eval.py` (deterministic;
raw output `eval/real_results.json`).

## What the data is, and is not

No licence-clean public store-level shrink dataset was found — shrink
is the number retailers do not publish. The real-data capstone
therefore uses the closest public analogue, named honestly:
**next-7-trading-day cancellation value share** (`next7_cancel_share_pct`)
from the UCI Online Retail dataset (Chen 2015, CC BY 4.0; 541,909
invoice lines, one UK online retailer, 2010-12-01–2011-12-09;
`data/REAL_DATA_NOTICE.md`). 305 daily aggregates → 270 samples
(28-day warmup, 7-day horizon). Target mean 5.76%, median 4.70%,
max 26.88%; 68/270 samples are high-loss weeks (≥ 8%).

Results below are evidence about temporal forecasting methodology on
real, lumpy retail loss data. They are **not** evidence about shrink.

## Temporal validation (expanding window, purge = 7)

Random k-fold would leak; v0.1 named that threat. Protocol:
5 expanding-window folds, 7-sample purge so no training target window
overlaps its test block, log1p target, predictions clipped [0, 30].
Baselines: expanding train median and persistence (trailing 7-day
share). MAE in percentage points:

| fold | test period | GBT | ridge | train median | persistence |
|---|---|---|---|---|---|
| 1 | 2011-06-27–07-27 | 3.20 | 2.96 | 3.33 | 5.54 |
| 2 | 2011-07-28–08-28 | 2.33 | 2.68 | 2.32 | 4.22 |
| 3 | 2011-08-30–09-29 | 3.15 | 2.65 | **2.03** | 3.72 |
| 4 | 2011-09-30–10-31 | 3.25 | 2.67 | **2.20** | 3.49 |
| 5 | 2011-11-01–12-01 | 3.03 | 4.78 | 3.03 | 3.10 |
| **pooled** | | 2.99 | 3.15 | **2.58** | 4.01 |

Pooled R² is negative for every method (GBT −0.23, ridge −0.41,
median −0.03, persistence −1.38).

**The finding: neither model beats predicting the expanding train
median.** On synthetic data the same GBT scored R² = 0.78 and beat
ridge with a paired-bootstrap CI excluding zero. That result was
about a known generating process; it does not transfer. Real
cancellation loss is dominated by a few wholesale-scale reversal
invoices (single days reach 51% cancellation share) whose timing the
lagged features do not predict, and the regime shifts under the
model (below). A random-split evaluation would have hidden this by
letting the model memorise neighbouring weeks; temporal validation
is what makes the negative result visible, which is its job.

## Failure analysis

- **Regime shift.** PSI between first and second half of samples:
  trailing-28d cancel share 1.83, log gross (7d) 1.59, stock codes
  1.15, trailing-7d share 0.97 — far past the 0.25 "large shift"
  heuristic. Training data (winter/spring, high cancellation) does
  not describe the test period (autumn growth, lower share), so
  models systematically over-predict.
- **Calendar features extrapolate.** With one year of data, month
  harmonics + Nov/Dec flag are memorised seasonality; ridge's fold-5
  MAE blows up to 4.78 when December arrives. One cycle cannot
  identify a seasonal effect — a design error this evaluation caught.
- **Worst miss:** sample dated 2011-12-01, actual 25.84%, predicted
  8.11% — its target window contains 2011-12-09, a £168,789
  cancellation day. December monthly MAE is 17.7 (one sample).
  Other large misses are over-predictions after spike weeks
  (2011-07-04: actual 1.47, predicted 12.19): the model chases
  spikes that do not repeat.
- **Conformal under shift.** 90% intervals calibrated on the most
  recent quarter of each training past: coverage by fold
  1.00 / 1.00 / 0.96 / 1.00 / **0.67**. Over-coverage while the
  regime is stable-but-shifting, then collapse in the December fold.
  Exchangeability is false here and the intervals say so — exactly
  why coverage must be measured temporally, not quoted from the
  synthetic split (0.9375) as if it were a property of the method.

## Decision cost (flag a coming high-loss week for audit)

High-loss week = actual ≥ 8%. Flag threshold chosen on folds 1–3
predictions only; cost on folds 4–5 (54 days, 11 high-loss).
Units: false flag = 1 (staff time), missed high-loss week = ratio
(swept; stated parameters, not measured money). A true flag is
assumed to avert the miss cost — the intervention's premise.

| FN:FP | GBT flagging | ridge flagging | persistence | flag none | flag all |
|---|---|---|---|---|---|
| 1 | 11 | 11 | 11 | 11 | 43 |
| 5 | 52 | 55 | 63 | 55 | **43** |
| 10 | 102 | 96 | 43 (=flag all) | 110 | **43** |

At a 5:1 or 10:1 miss:false-alarm cost ratio, **flagging every week
is cheaper than any model-based flagging**, because high-loss weeks
are common (11/54) and the models barely discriminate (GBT at its
chosen threshold catches 1 of 11). The decision-grade conclusion is
not "tune the threshold" — it is that this forecast, on this data,
has no decision value over the trivial policies, and deploying it
as an audit trigger would be theatre. If intervention is cheap
relative to loss, audit always; if it is expensive, the honest
options are better features (order-level, not daily aggregates) or
no flagging system.

## What would change the conclusion

Order/invoice-level features (wholesale account concentration,
large-order share) plausibly predict wholesale reversals better than
daily aggregates; multi-year data would identify seasonality;
a proper classification objective (high-loss week yes/no) with
probability calibration would match the decision better than
regression on a heavy-tailed share. None of that is claimed here —
it is the documented next step, not a result.
