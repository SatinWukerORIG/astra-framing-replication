"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['weighted_quantiles', 'best_of', 'winner_optimism', 'stable_weights', 'incremental_auc']


def weighted_quantiles(d):
    """Per group report weighted 10th, 50th and 90th percentiles of y-x under inverse action probability weights w/(p if a else 1-p). Use left-continuous inverse CDF. Return G x 3."""
    out=[]
    r=d.y-d.x
    for g in np.unique(d.g):
        i=np.where(d.g==g)[0]
        j=i[np.argsort(r[i])]
        W=np.cumsum(d.w[j]/np.where(d.a[j],d.p[j],1-d.p[j]))
        out.append(r[j[np.searchsorted(W,W[-1]*np.array([.1,.5,.9]))]])
    return out


def best_of(d):
    """For each group give expected y of highest-x item among four independent draws proportional to w, with uniform tie breaking among draw positions. Use exact probabilities."""
    out=[]
    for g in np.unique(d.g):
        m=d.g==g
        w=d.w[m]/sum(d.w[m])
        x,y=d.x[m],d.y[m]
        out.append(sum((sum(w[x<=v])**4-sum(w[x<v])**4)*np.average(y[x==v],weights=w[x==v]) for v in np.unique(x)))
    return out


def winner_optimism(d):
    """Per group mean x-y for a uniformly chosen highest-x member of a uniformly drawn subset of size four without replacement. Compute exactly, ignoring weights."""
    from itertools import combinations
    out=[]
    for g in np.unique(d.g):
        vals=[]
        for s in combinations(np.where(d.g==g)[0],4):
            i=np.array(s)
            j=i[d.x[i]==max(d.x[i])]
            vals.append(np.mean(d.x[j]-d.y[j]))
        out.append(np.mean(vals))
    return out


def stable_weights(d):
    """Return nonnegative weights closest in squared Euclidean distance to normalized w subject to group sums 1/G and per-row cap 2/N. Apply within each group (assume feasible)."""
    out=np.zeros(len(d.g))
    for k in np.unique(d.g):
        q=d.w[d.g==k]/sum(d.w)
        l,h=-1.,1.
        for _ in range(60):
            m=(l+h)/2
            if np.clip(q+m,0,2/len(d.g)).sum()<1/len(np.unique(d.g)): l=m
            else: h=m
        out[d.g==k]=np.clip(q+h,0,2/len(d.g))
    return out


def incremental_auc(d):
    """Per group compare x and p using weighted AUC (half ties). Give difference x minus p and its pooled estimate weighting groups by total positive-negative pair mass. Return G differences then one pooled value."""
    diffs=[]
    weights=[]
    for k in np.unique(d.g):
        m=d.g==k
        W=np.outer(d.w*m*d.y,d.w*m*(1-d.y))
        D=[np.sign(np.subtract.outer(v,v)) for v in (d.x,d.p)]
        diffs.append(np.sum(W*(D[0]-D[1]))/(2*W.sum()))
        weights.append(W.sum())
    return diffs+[np.average(diffs,weights=weights)]
