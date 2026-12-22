"""Real public data: UCI Online Retail, aggregated to daily records.

Source: Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning
Repository. DOI 10.24432/C5BW33. Licensed CC BY 4.0 (see
data/REAL_DATA_NOTICE.md). 541,909 invoice lines from a UK-based
non-store online retailer, 2010-12-01 to 2011-12-09.

Honesty boundary, stated plainly: this is NOT shrink data. No public
store-level shrink dataset with a clean licence was found -- shrink is
exactly the number retailers do not publish. What this data does
contain, measured for real, is the closest public analogue: cancelled
invoices (InvoiceNo prefixed "C", negative quantities), whose value
share is a real, lumpy, operationally meaningful loss rate. The
forecasting target is therefore named what it is --
``next7_cancel_share_pct``, the value-weighted cancellation share over
the next 7 trading days -- and results on it are evidence about
temporal validation and distribution shift on real retail loss data,
not about shrink in any store. The synthetic shrink generator remains
in data.py for implementation validation against a known process.

Aggregation rules (documented so they can be challenged):
- gross_gbp: sum of Quantity*UnitPrice over non-cancellation lines
  with positive value.
- cancel_gbp: sum of |Quantity*UnitPrice| over "C"-prefixed invoices.
- Lines with non-positive price and no "C" prefix (2,517 of 541,909:
  adjustments/write-offs in the source) contribute to line counts but
  to neither gross nor cancel value.
- A "day" is a calendar date present in the data (305 trading days;
  the retailer does not trade every calendar day).
"""
from __future__ import annotations
import csv
import datetime
import math
import statistics
from collections import defaultdict

DAILY_FIELDS = ["date", "gross_gbp", "cancel_gbp", "lines", "neg_lines",
                "invoices", "customers", "stock_codes", "countries"]

FEATURES_REAL = [
    "cancel_share_today_pct", "cancel_share_7d_pct",
    "cancel_share_28d_pct", "neg_line_share_7d_pct",
    "log_gross_today", "log_gross_7d_mean", "lines_today",
    "invoices_today", "customers_today", "stock_codes_today",
    "countries_today", "avg_invoice_gbp",
    "dow_sin", "dow_cos", "month_sin", "month_cos", "is_nov_dec",
]


def aggregate_transactions(rows):
    """rows: iterable of dicts with the UCI column names. Returns a list
    of daily dicts sorted by date (see module docstring for rules)."""
    days = defaultdict(lambda: {"gross_gbp": 0.0, "cancel_gbp": 0.0,
                                "lines": 0, "neg_lines": 0,
                                "invoices": set(), "customers": set(),
                                "stock_codes": set(), "countries": set()})
    for r in rows:
        qty = int(r["Quantity"])
        price = float(r["UnitPrice"])
        day = datetime.datetime.strptime(
            r["InvoiceDate"], "%m/%d/%Y %H:%M").date()
        value = qty * price
        a = days[day]
        a["lines"] += 1
        if str(r["InvoiceNo"]).startswith("C"):
            a["cancel_gbp"] += abs(value)
            a["neg_lines"] += 1
        elif value > 0:
            a["gross_gbp"] += value
        a["invoices"].add(r["InvoiceNo"])
        a["stock_codes"].add(r["StockCode"])
        a["countries"].add(r["Country"])
        if r.get("CustomerID"):
            a["customers"].add(r["CustomerID"])
    out = []
    for day in sorted(days):
        a = days[day]
        out.append({
            "date": day.isoformat(),
            "gross_gbp": round(a["gross_gbp"], 2),
            "cancel_gbp": round(a["cancel_gbp"], 2),
            "lines": a["lines"], "neg_lines": a["neg_lines"],
            "invoices": len(a["invoices"]),
            "customers": len(a["customers"]),
            "stock_codes": len(a["stock_codes"]),
            "countries": len(a["countries"]),
        })
    return out


def load_daily_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        records = []
        for r in csv.DictReader(fh):
            rec = {"date": r["date"]}
            for k in DAILY_FIELDS[1:]:
                rec[k] = float(r[k]) if k.endswith("_gbp") else int(r[k])
            records.append(rec)
    records.sort(key=lambda r: r["date"])
    return records


def _cancel_share(records):
    gross = sum(r["gross_gbp"] for r in records)
    cancel = sum(r["cancel_gbp"] for r in records)
    return 100.0 * cancel / (gross + cancel) if gross + cancel > 0 else 0.0


def build_features(records, horizon=7, warmup=28):
    """One sample per trading day t >= warmup: features use only data
    up to and including day t; target is the value-weighted
    cancellation share over trading days t+1 .. t+horizon.

    Returns (X, y, dates, feature_names). Overlapping targets mean
    adjacent samples are autocorrelated -- temporal folds must purge
    `horizon` samples before each test block (see temporal.py).
    """
    X, y, dates = [], [], []
    for i in range(warmup, len(records) - horizon):
        r = records[i]
        past7 = records[i - 6:i + 1]
        past28 = records[i - 27:i + 1]
        day = datetime.date.fromisoformat(r["date"])
        dow_angle = 2 * math.pi * day.weekday() / 7.0
        month_angle = 2 * math.pi * (day.month - 1) / 12.0
        X.append([
            _cancel_share([r]),
            _cancel_share(past7),
            _cancel_share(past28),
            100.0 * sum(x["neg_lines"] for x in past7)
            / max(1, sum(x["lines"] for x in past7)),
            math.log1p(r["gross_gbp"]),
            math.log1p(statistics.mean(x["gross_gbp"] for x in past7)),
            float(r["lines"]), float(r["invoices"]),
            float(r["customers"]), float(r["stock_codes"]),
            float(r["countries"]),
            r["gross_gbp"] / max(1, r["invoices"]),
            math.sin(dow_angle), math.cos(dow_angle),
            math.sin(month_angle), math.cos(month_angle),
            1.0 if day.month in (11, 12) else 0.0,
        ])
        y.append(_cancel_share(records[i + 1:i + 1 + horizon]))
        dates.append(r["date"])
    return X, y, dates, list(FEATURES_REAL)
