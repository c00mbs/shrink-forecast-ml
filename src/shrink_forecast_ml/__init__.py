"""Gradient-boosted regression trees for retail shrink, from scratch (stdlib only)."""
from .boosting import GradientBoostingRegressor
from .conformal import SplitConformalRegressor
from .linear import RidgeRegression
__all__=["GradientBoostingRegressor","SplitConformalRegressor","RidgeRegression"]
__version__="0.1.0"
