#!/usr/bin/env python3
"""Build the committed daily aggregate from the UCI Online Retail CSV.

Stdlib only. Download the source (CC BY 4.0) from
https://archive.ics.uci.edu/dataset/352/online+retail
(data.csv, 541,909 rows), then:

    python3 eval/build_real_sample.py /path/to/data.csv

Writes data/uci_online_retail_daily.csv (305 trading days). The
aggregation rules live in shrink_forecast_ml.realdata and are
documented there; this script is just I/O.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from shrink_forecast_ml.realdata import (  # noqa: E402
    DAILY_FIELDS, aggregate_transactions)

OUT = os.path.join(os.path.dirname(__file__), "..", "data",
                   "uci_online_retail_daily.csv")


def main(src):
    with open(src, newline="", encoding="utf-8", errors="replace") as fh:
        daily = aggregate_transactions(csv.DictReader(fh))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=DAILY_FIELDS)
        writer.writeheader()
        writer.writerows(daily)
    print(f"wrote {len(daily)} daily rows to {OUT} "
          f"({daily[0]['date']} .. {daily[-1]['date']})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
