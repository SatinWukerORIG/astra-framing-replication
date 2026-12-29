"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['purged_folds', 'blocked_split', 'inclusion_plan', 'optimal_bins', 'round_quota']


def purged_folds(d):
    """Return a G x N binary training mask. Hold out each group g, purging any other-group row within 1 time unit AND .11 score of some held-out row; also embargo the two units immediately after that group's final time."""
    masks=[]
    for g in np.unique(d.g):
        i=d.g==g
        near=(abs(d.t[:,None]-d.t[i])<=1)&(abs(d.x[:,None]-d.x[i])<=.11)
        lag=d.t-max(d.t[i])
        masks.append(~i&~near.any(1)&~((lag>0)&(lag<=2)))
    return masks


def blocked_split(d):
    """Assign whole groups to two folds. Return membership of fold one (group 0 always in it) minimizing squared differences of total w in each (a,y) cell, then difference in row counts in absolute value, then lexicographically smallest membership. Neither fold empty."""
    from itertools import product
    counts=np.array([np.bincount(2*d.a[d.g==g]+d.y[d.g==g],weights=d.w[d.g==g],minlength=4) for g in np.unique(d.g)])
    sizes=np.bincount(d.g)
    def score(bits):
        sign=2*np.array(bits)-1
        return sum((sign@counts)**2),abs(sign@sizes),bits
    return min(((1,)+b for b in product((0,1),repeat=len(sizes)-1) if not all(b)),key=score)


def inclusion_plan(d):
    """Per-row first-order inclusion probabilities for fixed expected cost .35*sum(c), proportional to w*sqrt(x*(1-x)/c) with saturation at 1. Reallocate residual budget."""
    v=d.w*np.sqrt(d.x*(1-d.x)/d.c)
    l,h=0,1/min(v)
    for _ in range(60):
        m=(l+h)/2
        if d.c@np.minimum(1,m*v)<.35*sum(d.c): l=m
        else: h=m
    return np.minimum(1,h*v)


def optimal_bins(d):
    """Partition sorted distinct x into three nonempty contiguous strata minimizing total weighted within-stratum y SSE, no split ties. Return minimum SSE then largest x in first and second strata, lexicographically lowest cuts on ties within 1e-9."""
    vals=[]
    for l in np.unique(d.x)[:-2]:
        for h in np.unique(d.x)[1:-1]:
            if h<=l: continue
            s=0.
            for mask in (d.x<=l,(d.x>l)&(d.x<=h),d.x>h):
                w=d.w*mask
                p=w@d.y/w.sum()
                s+=p*(1-p)*sum(w)
            vals.append((s,l,h))
    best=min(vals)[0]
    return min((v for v in vals if v[0]<best+1e-9),key=lambda v:v[1:])


def round_quota(d):
    """Select 3G observations across groups by integer allocation. At least one and at most group size per group. Minimize sum_g (total w in g)^2 * (unweighted population variance of z in g) / n_selected_g. Return group counts; resolve equal marginal gains by lower ID."""
    a=np.array([sum(d.w[d.g==k])**2*np.var(d.z[d.g==k]) for k in np.unique(d.g)])
    n=np.ones(len(a))
    for _ in range(2*len(a)):
        n[np.argmax(np.where(n<np.bincount(d.g),a/(n*(n+1)),-1))]+=1
    return n
