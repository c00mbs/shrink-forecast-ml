"""Gradient boosting for squared-error loss, from scratch.

F_0 = mean(y). Each stage fits a CART tree to the current residuals on a
row subsample (stochastic gradient boosting) and updates
F <- F + learning_rate * tree(x). Shrinkage (small learning rate, many trees)
and subsampling are the regularisers; there is no early stopping because the
evaluation harness selects hyperparameters by cross-validation instead, which
keeps the fitted object simple and fully deterministic given the seed.
"""
from __future__ import annotations
import random
from .tree import RegressionTree

class GradientBoostingRegressor:
    def __init__(self, n_estimators=250, learning_rate=0.05, max_depth=3,
                 min_samples_leaf=10, subsample=0.8, max_features=0.85,
                 random_state=42):
        if n_estimators<1: raise ValueError("n_estimators must be >= 1")
        if not 0<learning_rate<=1: raise ValueError("learning_rate in (0,1]")
        if not 0<subsample<=1: raise ValueError("subsample in (0,1]")
        self.n_estimators=n_estimators; self.learning_rate=learning_rate
        self.max_depth=max_depth; self.min_samples_leaf=min_samples_leaf
        self.subsample=subsample; self.max_features=max_features
        self.random_state=random_state
        self.trees_=[]; self.init_=0.0; self.train_loss_=[]; self.feature_importances_=[]

    def fit(self,X,y):
        if not X or len(X)!=len(y): raise ValueError("X and y must be non-empty and aligned")
        n=len(y); p=len(X[0]); rng=random.Random(self.random_state)
        self.init_=sum(y)/n
        F=[self.init_]*n; self.trees_=[]; self.train_loss_=[]
        imp=[0.0]*p
        k=max(10,int(round(self.subsample*n))) if self.subsample<1 else n
        for stage in range(self.n_estimators):
            residuals=[y[i]-F[i] for i in range(n)]
            idx=sorted(rng.sample(range(n),k)) if k<n else list(range(n))
            tree=RegressionTree(max_depth=self.max_depth,
                                min_samples_leaf=self.min_samples_leaf,
                                max_features=self.max_features,
                                random_state=rng.randrange(2**31))
            tree.fit([X[i] for i in idx],[residuals[i] for i in idx])
            for i in range(n):
                F[i]+=self.learning_rate*tree.predict_one(X[i])
            # weight by the tree's total split gain: later trees fit smaller
            # residuals and must not count as much as early trees
            for j in range(p): imp[j]+=tree.total_gain_*tree.feature_importances_[j]
            self.trees_.append(tree)
            self.train_loss_.append(sum((y[i]-F[i])**2 for i in range(n))/n)
        total=sum(imp)
        self.feature_importances_=[v/total for v in imp] if total>0 else imp
        return self

    def predict(self,X):
        if not self.trees_: raise RuntimeError("model is not fitted")
        out=[self.init_]*len(X)
        for tree in self.trees_:
            for i,row in enumerate(X):
                out[i]+=self.learning_rate*tree.predict_one(row)
        return out
