"""Population Stability Index (PSI) drift check per feature.

Bins are quantile bins of the reference (training) sample; PSI compares the
share of the current sample in each bin against the reference share:
PSI = sum((cur-ref) * ln(cur/ref)). The familiar 0.1 / 0.25 cut-offs are
industry heuristics, not statistical guarantees, and are labelled as such in
the output. PSI says the input distribution moved; it does not by itself say
predictions degraded — that requires labelled outcomes.
"""
from __future__ import annotations
import math

def _quantile(sorted_vals,q):
    pos=q*(len(sorted_vals)-1); lo=int(math.floor(pos)); hi=min(lo+1,len(sorted_vals)-1)
    return sorted_vals[lo]+(sorted_vals[hi]-sorted_vals[lo])*(pos-lo)

def psi(reference,current,bins=10,eps=1e-4):
    if len(reference)<bins or not current: raise ValueError("samples too small")
    ref=sorted(reference)
    edges=sorted({_quantile(ref,i/bins) for i in range(1,bins)})
    def shares(vals):
        counts=[0]*(len(edges)+1)
        for v in vals:
            b=0
            while b<len(edges) and v>edges[b]: b+=1
            counts[b]+=1
        return [max(c/len(vals),eps) for c in counts]
    r,c=shares(reference),shares(current)
    return sum((ci-ri)*math.log(ci/ri) for ri,ci in zip(r,c))

def psi_report(X_ref,X_cur,feature_names,bins=10):
    report={}
    for j,name in enumerate(feature_names):
        v=psi([r[j] for r in X_ref],[r[j] for r in X_cur],bins=bins)
        verdict="stable (heuristic)" if v<0.1 else ("moderate shift (heuristic)" if v<0.25 else "large shift (heuristic)")
        report[name]={"psi":v,"verdict":verdict}
    return report
