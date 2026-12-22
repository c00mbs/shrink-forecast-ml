"""Split (inductive) conformal prediction intervals.

Fit the point model on a training split, compute absolute residuals on a
disjoint calibration split, and take the finite-sample corrected quantile
ceil((n+1)(1-alpha))/n of those residuals as the half-width. Under
exchangeability of calibration and future points this gives marginal coverage
of at least 1-alpha regardless of the point model's quality — the guarantee is
about the procedure, not about the trees. It does NOT give conditional coverage
(e.g. per store format), and it breaks under distribution shift, which is why
the drift check exists alongside it.
"""
from __future__ import annotations
import math

class SplitConformalRegressor:
    def __init__(self,model,alpha=0.10):
        if not 0<alpha<1: raise ValueError("alpha in (0,1)")
        self.model=model; self.alpha=alpha; self.half_width_=None; self.n_cal_=0
    def fit(self,X_train,y_train,X_cal,y_cal):
        self.model.fit(X_train,y_train)
        preds=self.model.predict(X_cal)
        resid=sorted(abs(a-b) for a,b in zip(y_cal,preds))
        n=len(resid); self.n_cal_=n
        rank=min(n,math.ceil((n+1)*(1-self.alpha)))
        self.half_width_=resid[rank-1]
        return self
    def predict(self,X): return self.model.predict(X)
    def predict_interval(self,X):
        if self.half_width_ is None: raise RuntimeError("not calibrated")
        return [(p-self.half_width_,p+self.half_width_) for p in self.model.predict(X)]

def interval_coverage(y,intervals):
    return sum(1 for a,(lo,hi) in zip(y,intervals) if lo<=a<=hi)/len(y)
def mean_width(intervals):
    return sum(hi-lo for lo,hi in intervals)/len(intervals)
