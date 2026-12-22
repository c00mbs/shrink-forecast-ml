"""CART regression tree implemented from scratch.

Split search: for each candidate feature, observations are sorted once and
prefix sums of y and y^2 give the SSE of every candidate split in O(n) after
the sort. Candidate thresholds are midpoints between distinct sorted values,
thinned to at most ``max_thresholds`` evenly spaced candidates so split search
stays bounded on large inputs. The split maximising SSE reduction (gain) wins,
subject to depth / leaf-size constraints.
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field

@dataclass
class _Node:
    value: float
    n: int
    feature: int = -1
    threshold: float = 0.0
    gain: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None
    @property
    def is_leaf(self): return self.left is None

class RegressionTree:
    def __init__(self, max_depth=3, min_samples_leaf=10, min_samples_split=20,
                 max_features=None, max_thresholds=32, random_state=0):
        if max_depth < 1: raise ValueError("max_depth must be >= 1")
        if min_samples_leaf < 1: raise ValueError("min_samples_leaf must be >= 1")
        if not (0 < max_thresholds): raise ValueError("max_thresholds must be > 0")
        self.max_depth=max_depth; self.min_samples_leaf=min_samples_leaf
        self.min_samples_split=max(min_samples_split, 2*min_samples_leaf)
        self.max_features=max_features; self.max_thresholds=max_thresholds
        self.random_state=random_state
        self.root_=None; self.n_features_in_=0; self.feature_importances_=[]; self.total_gain_=0.0

    def fit(self, X, y):
        if not X or len(X)!=len(y): raise ValueError("X and y must be non-empty and aligned")
        self.n_features_in_=len(X[0])
        if any(len(r)!=self.n_features_in_ for r in X): raise ValueError("ragged X")
        self.feature_importances_=[0.0]*self.n_features_in_
        rng=random.Random(self.random_state)
        self.root_=self._build(X,y,list(range(len(y))),0,rng)
        total=sum(self.feature_importances_); self.total_gain_=total
        if total>0: self.feature_importances_=[v/total for v in self.feature_importances_]
        return self

    def _features(self,rng):
        feats=list(range(self.n_features_in_))
        if self.max_features is None: return feats
        k=self.max_features
        if isinstance(k,float):
            if not 0<k<=1: raise ValueError("max_features fraction in (0,1]")
            k=max(1,int(round(k*self.n_features_in_)))
        k=min(k,self.n_features_in_)
        return sorted(rng.sample(feats,k)) if k<self.n_features_in_ else feats

    def _best_split(self,X,y,idx,rng):
        n=len(idx); total=sum(y[i] for i in idx); total2=sum(y[i]*y[i] for i in idx)
        parent_sse=total2-total*total/n
        best=None  # (gain, feature, threshold)
        for f in self._features(rng):
            order=sorted(idx,key=lambda i:X[i][f])
            # candidate split positions: distinct-value boundaries, thinned
            bounds=[j for j in range(self.min_samples_leaf-1,n-self.min_samples_leaf)
                    if X[order[j]][f]<X[order[j+1]][f]]
            if len(bounds)>self.max_thresholds:
                step=len(bounds)/self.max_thresholds
                bounds=[bounds[int(i*step)] for i in range(self.max_thresholds)]
            bound_set=set(bounds)
            left_n=0; left_sum=0.0; left_sq=0.0
            for j,i in enumerate(order):
                left_n+=1; left_sum+=y[i]; left_sq+=y[i]*y[i]
                if j not in bound_set: continue
                rn=n-left_n; rsum=total-left_sum; rsq=total2-left_sq
                sse=(left_sq-left_sum*left_sum/left_n)+(rsq-rsum*rsum/rn)
                gain=parent_sse-sse
                if best is None or gain>best[0]:
                    thr=(X[order[j]][f]+X[order[j+1]][f])/2.0
                    best=(gain,f,thr)
        return best

    def _build(self,X,y,idx,depth,rng):
        n=len(idx); value=sum(y[i] for i in idx)/n
        node=_Node(value=value,n=n)
        if depth>=self.max_depth or n<self.min_samples_split: return node
        # constant target: nothing to gain
        if all(y[i]==y[idx[0]] for i in idx): return node
        best=self._best_split(X,y,idx,rng)
        if best is None or best[0]<=1e-12: return node
        gain,f,thr=best
        left=[i for i in idx if X[i][f]<=thr]; right=[i for i in idx if X[i][f]>thr]
        if len(left)<self.min_samples_leaf or len(right)<self.min_samples_leaf: return node
        node.feature=f; node.threshold=thr; node.gain=gain
        self.feature_importances_[f]+=gain
        node.left=self._build(X,y,left,depth+1,rng)
        node.right=self._build(X,y,right,depth+1,rng)
        return node

    def predict_one(self,row):
        if self.root_ is None: raise RuntimeError("tree is not fitted")
        node=self.root_
        while not node.is_leaf:
            node=node.left if row[node.feature]<=node.threshold else node.right
        return node.value
    def predict(self,X): return [self.predict_one(r) for r in X]
