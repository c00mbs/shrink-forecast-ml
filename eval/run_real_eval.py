#!/usr/bin/env python3
"""Real-data temporal evaluation (v0.2).

Target: next7_cancel_share_pct -- value-weighted cancellation share
over the next 7 trading days, UCI Online Retail daily aggregates
(CC BY 4.0; NOT shrink data, see data/REAL_DATA_NOTICE.md).

Protocol, designed against leakage:
- Expanding-window temporal folds (5), purge=7 so no training target
  window overlaps its test block.
- Models fit on log1p(target) (the share is heavy-tailed: wholesale
  cancellation spikes), predictions clipped to [0, 30].
- Baselines that must be beaten to claim anything: expanding train
  median, and persistence (trailing 7-day share carried forward).
- Conformal: per fold, the last 25% of the training past calibrates
  90% intervals for the future block -- coverage under shift is
  measured, not assumed.
- Decision cost: flag a coming high-loss week (actual >= 8%) for
  audit. Flag threshold chosen on folds 1-3 predictions only, cost
  reported on folds 4-5, swept over FN:FP cost ratios, against
  flag-none and flag-all. Cost units are stated parameters.
- Failure analysis: per-fold and per-month error, worst misses,
  feature drift (PSI) first half vs second half.

Deterministic. Writes eval/real_results.json.
"""
import collections
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from shrink_forecast_ml.boosting import GradientBoostingRegressor  # noqa: E402
from shrink_forecast_ml.conformal import (  # noqa: E402
    SplitConformalRegressor, interval_coverage, mean_width)
from shrink_forecast_ml.drift import psi_report  # noqa: E402
from shrink_forecast_ml.linear import RidgeRegression  # noqa: E402
from shrink_forecast_ml.metrics import all_metrics  # noqa: E402
from shrink_forecast_ml.realdata import build_features, load_daily_csv  # noqa: E402
from shrink_forecast_ml.temporal import (  # noqa: E402
    choose_threshold, expanding_window_folds, flag_cost, flag_outcomes)

ROOT = os.path.join(os.path.dirname(__file__), "..")
HORIZON = 7
HIGH_LOSS_PCT = 8.0  # a priori: roughly the top quintile of weeks


class LogTarget:
    """Wrap a regressor to fit log1p(y); predict clipped to [0, 30]."""
    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model.fit(X, [math.log1p(v) for v in y])
        return self

    def predict(self, X):
        return [max(0.0, min(30.0, math.expm1(v)))
                for v in self.model.predict(X)]


def make_gbt():
    return LogTarget(GradientBoostingRegressor(
        n_estimators=150, learning_rate=0.04, max_depth=2,
        min_samples_leaf=15, subsample=0.8, max_features=0.8,
        random_state=42))


def make_ridge():
    return LogTarget(RidgeRegression(alpha=30.0))


def main():
    records = load_daily_csv(os.path.join(
        ROOT, "data", "uci_online_retail_daily.csv"))
    X, y, dates, names = build_features(records, horizon=HORIZON)
    folds = expanding_window_folds(len(y), n_folds=5, purge=HORIZON)
    print(f"samples={len(y)} ({dates[0]}..{dates[-1]}) "
          f"target mean={statistics.mean(y):.3f} "
          f"median={statistics.median(y):.3f} max={max(y):.2f} "
          f"share>=8%: {sum(v >= HIGH_LOSS_PCT for v in y)}/{len(y)}")

    models = {"gbt": make_gbt, "ridge": make_ridge}
    pooled = {name: ([], [], []) for name in
              list(models) + ["train_median", "persistence_7d"]}
    fold_rows = []
    conformal_rows = []
    for k, (tr, te) in enumerate(folds):
        row = {"fold": k + 1, "test_start": dates[te[0]],
               "test_end": dates[te[-1]], "n_train": len(tr),
               "n_test": len(te)}
        for name, make in models.items():
            m = make().fit([X[i] for i in tr], [y[i] for i in tr])
            p = m.predict([X[i] for i in te])
            row[name] = {kk: round(vv, 4) for kk, vv in
                         all_metrics([y[i] for i in te], p).items()}
            pooled[name][0].extend(y[i] for i in te)
            pooled[name][1].extend(p)
            pooled[name][2].extend(dates[i] for i in te)
        median_pred = [statistics.median(y[i] for i in tr)] * len(te)
        persist_pred = [X[i][1] for i in te]  # trailing 7d share feature
        for name, p in (("train_median", median_pred),
                        ("persistence_7d", persist_pred)):
            row[name] = {kk: round(vv, 4) for kk, vv in
                         all_metrics([y[i] for i in te], p).items()}
            pooled[name][0].extend(y[i] for i in te)
            pooled[name][1].extend(p)
            pooled[name][2].extend(dates[i] for i in te)
        # Temporal conformal: calibrate on the most recent quarter of
        # the training past, cover the future block.
        cut = int(len(tr) * 0.75)
        conf = SplitConformalRegressor(make_gbt(), alpha=0.10)
        conf.fit([X[i] for i in tr[:cut]], [y[i] for i in tr[:cut]],
                 [X[i] for i in tr[cut:]], [y[i] for i in tr[cut:]])
        iv = conf.predict_interval([X[i] for i in te])
        conformal_rows.append({
            "fold": k + 1,
            "coverage": round(interval_coverage([y[i] for i in te], iv), 4),
            "mean_width": round(mean_width(iv), 4),
            "n_cal": conf.n_cal_})
        fold_rows.append(row)
        print(f"fold {k+1} {row['test_start']}..{row['test_end']} "
              f"gbt MAE={row['gbt']['mae']} ridge MAE={row['ridge']['mae']} "
              f"median MAE={row['train_median']['mae']} "
              f"persist MAE={row['persistence_7d']['mae']} "
              f"conformal cov={conformal_rows[-1]['coverage']}")

    pooled_metrics = {name: {kk: round(vv, 4) for kk, vv in
                             all_metrics(a, p).items()}
                      for name, (a, p, _d) in pooled.items()}
    print("pooled:", json.dumps(pooled_metrics))

    # Failure analysis on GBT pooled predictions.
    actual, pred, pdates = pooled["gbt"]
    by_month = collections.defaultdict(list)
    for a, p, d in zip(actual, pred, pdates):
        by_month[d[:7]].append(abs(a - p))
    monthly_mae = {m: round(statistics.mean(v), 3)
                   for m, v in sorted(by_month.items())}
    worst = sorted(zip(pdates, actual, pred),
                   key=lambda t: -abs(t[1] - t[2]))[:8]
    worst_rows = [{"date": d, "actual": round(a, 2), "pred": round(p, 2)}
                  for d, a, p in worst]
    half = len(X) // 2
    drift = {n: round(v["psi"], 3) for n, v in
             psi_report(X[:half], X[half:], names).items()}
    print("gbt monthly MAE:", monthly_mae)
    print("worst misses:", worst_rows)
    print("PSI first->second half:", drift)

    # Decision cost: threshold from folds 1-3, cost on folds 4-5.
    split_at = sum(len(te) for _tr, te in folds[:3])
    decision = {}
    for name in ("gbt", "ridge", "persistence_7d"):
        a, p, _d = pooled[name]
        decision[name] = {}
        for ratio in (1.0, 5.0, 10.0):
            t, _c = choose_threshold(a[:split_at], p[:split_at],
                                     HIGH_LOSS_PCT, fp_cost=1.0,
                                     fn_cost=ratio)
            cost = flag_cost(a[split_at:], p[split_at:], t,
                             HIGH_LOSS_PCT, fp_cost=1.0, fn_cost=ratio)
            decision[name][str(ratio)] = {
                "flag_threshold_from_folds_1_3":
                    None if t == float("inf") else round(t, 3),
                "cost_folds_4_5": cost,
                "outcomes_folds_4_5": flag_outcomes(
                    a[split_at:], p[split_at:], t, HIGH_LOSS_PCT),
            }
    a = pooled["gbt"][0][split_at:]
    baselines = {}
    for ratio in (1.0, 5.0, 10.0):
        baselines[str(ratio)] = {
            "flag_none": flag_cost(a, [0.0] * len(a), 1.0,
                                   HIGH_LOSS_PCT, 1.0, ratio),
            "flag_all": flag_cost(a, [99.0] * len(a), 1.0,
                                  HIGH_LOSS_PCT, 1.0, ratio),
            "n_days": len(a),
            "high_loss_days": sum(v >= HIGH_LOSS_PCT for v in a),
        }
    print("decision:", json.dumps(decision))
    print("decision baselines:", json.dumps(baselines))

    payload = {
        "target": "next7_cancel_share_pct (UCI Online Retail, CC BY 4.0; "
                  "cancellation loss proxy, NOT shrink)",
        "samples": len(y), "date_range": [dates[0], dates[-1]],
        "target_mean": round(statistics.mean(y), 4),
        "target_median": round(statistics.median(y), 4),
        "folds": fold_rows, "pooled": pooled_metrics,
        "temporal_conformal_90": conformal_rows,
        "gbt_monthly_mae": monthly_mae, "gbt_worst_misses": worst_rows,
        "psi_first_to_second_half": drift,
        "decision_cost": decision, "decision_baselines": baselines,
        "high_loss_threshold_pct": HIGH_LOSS_PCT,
    }
    out_path = os.path.join(os.path.dirname(__file__), "real_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
