"""Ridge regression baseline: standardised features, normal equations solved
by Gauss-Jordan elimination with partial pivoting. A deliberately strong,
simple baseline — the boosted trees must beat this, not just the mean."""
from __future__ import annotations
import math

def _solve(A,b):
    n=len(b); M=[row[:]+[b[i]] for i,row in enumerate(A)]
    for col in range(n):
        piv=max(range(col,n),key=lambda r:abs(M[r][col]))
        if abs(M[piv][col])<1e-12: raise ValueError("singular system")
        M[col],M[piv]=M[piv],M[col]
        d=M[col][col]; M[col]=[v/d for v in M[col]]
        for r in range(n):
            if r!=col and M[r][col]!=0:
                factor=M[r][col]
                M[r]=[v-factor*w for v,w in zip(M[r],M[col])]
    return [M[i][n] for i in range(n)]

class RidgeRegression:
    def __init__(self,alpha=1.0):
        if alpha<0: raise ValueError("alpha must be >= 0")
        self.alpha=alpha; self.coef_=[]; self.intercept_=0.0
        self._mean=[]; self._scale=[]
    def fit(self,X,y):
        n=len(y); p=len(X[0])
        self._mean=[sum(r[j] for r in X)/n for j in range(p)]
        self._scale=[]
        for j in range(p):
            var=sum((r[j]-self._mean[j])**2 for r in X)/n
            self._scale.append(math.sqrt(var) or 1.0)
        ybar=sum(y)/n; self.intercept_=ybar
        Z=[[(r[j]-self._mean[j])/self._scale[j] for j in range(p)] for r in X]
        A=[[sum(Z[i][a]*Z[i][b] for i in range(n))+(self.alpha if a==b else 0.0)
            for b in range(p)] for a in range(p)]
        rhs=[sum(Z[i][a]*(y[i]-ybar) for i in range(n)) for a in range(p)]
        self.coef_=_solve(A,rhs)
        return self
    def predict(self,X):
        return [self.intercept_+sum(self.coef_[j]*(r[j]-self._mean[j])/self._scale[j]
                for j in range(len(self.coef_))) for r in X]
