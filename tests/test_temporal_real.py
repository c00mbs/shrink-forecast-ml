"""v0.2: temporal validation, decision cost, real-data aggregation."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from shrink_forecast_ml.realdata import (  # noqa: E402
    aggregate_transactions, build_features, load_daily_csv)
from shrink_forecast_ml.temporal import (  # noqa: E402
    choose_threshold, expanding_window_folds, flag_cost, flag_outcomes)

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestTemporalFolds(unittest.TestCase):
    def test_train_always_before_test_with_purge(self):
        folds = expanding_window_folds(270, n_folds=5, purge=7)
        self.assertEqual(len(folds), 5)
        for tr, te in folds:
            self.assertLess(max(tr), min(te) - 7 + 1)
            self.assertEqual(min(te) - max(tr), 8)  # purge gap of 7
            self.assertEqual(te, list(range(min(te), max(te) + 1)))
        # expanding: each train set contains the previous
        for (tr1, _), (tr2, _) in zip(folds, folds[1:]):
            self.assertTrue(set(tr1) < set(tr2))
        # test blocks tile the second half without overlap
        tested = [i for _tr, te in folds for i in te]
        self.assertEqual(len(tested), len(set(tested)))
        self.assertEqual(max(tested), 269)

    def test_rejects_too_few_samples(self):
        with self.assertRaises(ValueError):
            expanding_window_folds(20, n_folds=5, purge=7)


class TestDecisionCost(unittest.TestCase):
    def test_flag_outcomes_and_cost(self):
        y = [10.0, 2.0, 9.0, 1.0]
        p = [9.0, 8.5, 3.0, 0.5]
        o = flag_outcomes(y, p, flag_threshold=8.0, high_threshold=8.0)
        self.assertEqual(o, {"tp": 1, "fp": 1, "fn": 1, "tn": 1})
        self.assertEqual(flag_cost(y, p, 8.0, 8.0, fp_cost=1, fn_cost=5), 6.0)

    def test_choose_threshold_can_choose_never_flag(self):
        # No high-loss events: flagging only costs.
        t, c = choose_threshold([1.0, 2.0], [9.0, 8.0], high_threshold=8.0)
        self.assertEqual(t, float("inf"))
        self.assertEqual(c, 0.0)

    def test_choose_threshold_flags_when_miss_is_expensive(self):
        y = [10.0] * 5 + [1.0] * 5
        p = [9.0] * 5 + [2.0] * 5
        t, c = choose_threshold(y, p, high_threshold=8.0,
                                fp_cost=1.0, fn_cost=10.0)
        self.assertLessEqual(t, 9.0)
        self.assertEqual(c, 0.0)


class TestRealData(unittest.TestCase):
    def test_aggregation_rules(self):
        rows = [
            {"InvoiceNo": "100", "StockCode": "A", "Quantity": "2",
             "InvoiceDate": "12/1/2010 8:26", "UnitPrice": "3.0",
             "CustomerID": "1", "Country": "UK"},
            {"InvoiceNo": "C101", "StockCode": "A", "Quantity": "-1",
             "InvoiceDate": "12/1/2010 9:00", "UnitPrice": "3.0",
             "CustomerID": "1", "Country": "UK"},
            # non-C adjustment line: counted, neither gross nor cancel
            {"InvoiceNo": "102", "StockCode": "B", "Quantity": "-1",
             "InvoiceDate": "12/1/2010 9:30", "UnitPrice": "0",
             "CustomerID": "", "Country": "FR"},
        ]
        daily = aggregate_transactions(rows)
        self.assertEqual(len(daily), 1)
        d = daily[0]
        self.assertEqual(d["gross_gbp"], 6.0)
        self.assertEqual(d["cancel_gbp"], 3.0)
        self.assertEqual(d["lines"], 3)
        self.assertEqual(d["neg_lines"], 1)
        self.assertEqual(d["customers"], 1)

    def test_committed_daily_csv(self):
        records = load_daily_csv(ROOT / "data" / "uci_online_retail_daily.csv")
        self.assertEqual(len(records), 305)
        self.assertEqual(records[0]["date"], "2010-12-01")
        self.assertEqual(records[-1]["date"], "2011-12-09")
        dates = [r["date"] for r in records]
        self.assertEqual(dates, sorted(set(dates)))

    def test_features_use_only_past_target_is_future(self):
        records = load_daily_csv(ROOT / "data" / "uci_online_retail_daily.csv")
        X, y, dates, names = build_features(records, horizon=7)
        self.assertEqual(len(X), 305 - 28 - 7)
        self.assertEqual(len(X[0]), len(names))
        self.assertTrue(all(0.0 <= v <= 100.0 for v in y))
        # Mutating the future must not change earlier features:
        mutated = [dict(r) for r in records]
        for r in mutated[100:]:
            r["cancel_gbp"] = 999999.0
        X2, _y2, _d2, _n2 = build_features(mutated, horizon=7)
        # sample i=50 corresponds to record 78; features end at record 78
        self.assertEqual(X[50], X2[50])


if __name__ == "__main__":
    unittest.main()
