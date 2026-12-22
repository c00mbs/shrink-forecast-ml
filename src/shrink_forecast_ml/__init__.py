"""Gradient-boosted regression trees for retail shrink, from scratch (stdlib only).

v0.2 adds temporal (expanding-window) validation, decision-cost
flagging, and a real-data module (UCI Online Retail cancellation
loss proxy, CC BY 4.0 -- not shrink data; see data/REAL_DATA_NOTICE.md).
"""
from .boosting import GradientBoostingRegressor
from .conformal import SplitConformalRegressor
from .linear import RidgeRegression
from .temporal import (choose_threshold, expanding_window_folds,
                       flag_cost, flag_outcomes)
__all__=["GradientBoostingRegressor","SplitConformalRegressor",
         "RidgeRegression","choose_threshold","expanding_window_folds",
         "flag_cost","flag_outcomes"]
__version__="0.2.0"
