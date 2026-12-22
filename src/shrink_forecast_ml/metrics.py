"""Regression metrics, k-fold splitting, and paired bootstrap intervals."""
from __future__ import annotations
import math, random

def mae(y,p): return sum(abs(a-b) for a,b in zip(y,p))/len(y)
def rmse(y,p): return math.sqrt(sum((a-b)**2 for a,b in zip(y,p))/len(y))
def r2(y,p):
    m=sum(y)/len(y); ss_tot=sum((a-m)**2 for a in y)
    ss_res=sum((a-b)**2 for a,b in zip(y,p))
    return 1-ss_res/ss_tot if ss_tot>0 else 0.0
def all_metrics(y,p): return {"mae":mae(y,p),"rmse":rmse(y,p),"r2":r2(y,p)}

def kfold_indices(n,k=5,seed=42):
    if k<2 or k>n: raise ValueError("need 2 <= k <= n")
    idx=list(range(n)); random.Random(seed).shuffle(idx)
    folds=[idx[i::k] for i in range(k)]
    return [(sorted(i for j,f in enumerate(folds) if j!=t for i in f),sorted(folds[t]))
            for t in range(k)]

def train_test_split_indices(n,test_frac=0.25,seed=42):
    idx=list(range(n)); random.Random(seed).shuffle(idx)
    cut=int(round(n*(1-test_frac)))
    return sorted(idx[:cut]),sorted(idx[cut:])

def _percentile(sorted_vals,q):
    if not sorted_vals: raise ValueError("empty")
    pos=q*(len(sorted_vals)-1); lo=int(math.floor(pos)); hi=min(lo+1,len(sorted_vals)-1)
    return sorted_vals[lo]+(sorted_vals[hi]-sorted_vals[lo])*(pos-lo)

def bootstrap_mae_ci(y,p,n_boot=1000,seed=7,level=0.95):
    """Percentile bootstrap CI for MAE, resampling (y,pred) pairs."""
    rng=random.Random(seed); n=len(y); stats=[]
    for _ in range(n_boot):
        stats.append(sum(abs(y[i]-p[i]) for i in (rng.randrange(n) for _ in range(n)))/n)
    stats.sort(); a=(1-level)/2
    return _percentile(stats,a),_percentile(stats,1-a)

def bootstrap_mae_diff_ci(y,p_a,p_b,n_boot=1000,seed=7,level=0.95):
    """Paired bootstrap CI for MAE(a)-MAE(b); negative favours a."""
    rng=random.Random(seed); n=len(y); stats=[]
    for _ in range(n_boot):
        idx=[rng.randrange(n) for _ in range(n)]
        stats.append(sum(abs(y[i]-p_a[i])-abs(y[i]-p_b[i]) for i in idx)/n)
    stats.sort(); a=(1-level)/2
    return _percentile(stats,a),_percentile(stats,1-a)
