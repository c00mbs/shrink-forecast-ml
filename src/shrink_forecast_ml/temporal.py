"""Temporal validation and decision-cost analysis.

Random k-fold on time-ordered data leaks the future into training and
flatters every model -- the v0.1 methodology named this as a threat
("real shrink forecasting would need time-aware splits"). This module
is the fix:

- ``expanding_window_folds``: train on the past, test on the next
  block, expand, repeat. A ``purge`` gap drops the samples immediately
  before each test block whose target window overlaps it (with a
  7-day-ahead target, the last 7 training samples' targets are partly
  realised inside the test block -- training on them is leakage).
- Decision cost: a forecast is used to flag a coming high-loss week
  for audit/intervention. Flagging costs staff time; missing a
  high-loss week costs the loss. ``flag_cost`` prices a flagging rule
  under stated cost parameters (illustrative units, ratio swept --
  never asserted as measured dollars), and ``choose_threshold``
  selects the flag threshold on validation predictions only, so the
  reported test cost is not tuned on itself.
"""
from __future__ import annotations


def expanding_window_folds(n, n_folds=5, purge=0, min_train_frac=0.5):
    """Yield (train_idx, test_idx) expanding-window folds.

    First test block starts at int(n*min_train_frac); remaining samples
    are split into n_folds contiguous test blocks. Training indices
    end `purge` samples before the test block starts.
    """
    if n_folds < 1 or purge < 0:
        raise ValueError("n_folds >= 1 and purge >= 0 required")
    start = int(n * min_train_frac)
    if start - purge < 10 or n - start < n_folds:
        raise ValueError("not enough samples for requested folds")
    block = (n - start) // n_folds
    folds = []
    for k in range(n_folds):
        test_start = start + k * block
        test_end = n if k == n_folds - 1 else test_start + block
        folds.append((list(range(0, test_start - purge)),
                       list(range(test_start, test_end))))
    return folds


def flag_outcomes(y, pred, flag_threshold, high_threshold):
    """Confusion counts for 'flag if pred >= flag_threshold' against
    the realised event 'y >= high_threshold'."""
    tp = fp = fn = tn = 0
    for actual, p in zip(y, pred):
        flagged = p >= flag_threshold
        high = actual >= high_threshold
        if flagged and high:
            tp += 1
        elif flagged:
            fp += 1
        elif high:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def flag_cost(y, pred, flag_threshold, high_threshold,
              fp_cost=1.0, fn_cost=5.0):
    """Total decision cost in stated units. A true flag is assumed to
    avert the missed-loss cost (that is the intervention's premise --
    if intervention does not work, no threshold saves you)."""
    o = flag_outcomes(y, pred, flag_threshold, high_threshold)
    return o["fp"] * fp_cost + o["fn"] * fn_cost


def choose_threshold(y, pred, high_threshold, fp_cost=1.0, fn_cost=5.0):
    """Flag threshold minimising cost on these (validation) predictions.
    Candidates are the observed predictions plus +inf (never flag)."""
    candidates = sorted(set(pred)) + [float("inf")]
    best_t, best_c = float("inf"), None
    for t in candidates:
        c = flag_cost(y, pred, t, high_threshold, fp_cost, fn_cost)
        if best_c is None or c < best_c:
            best_t, best_c = t, c
    return best_t, best_c
