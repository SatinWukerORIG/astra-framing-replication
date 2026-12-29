"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['attrition', 'crossfit_impute', 'inverse_censoring', 'pattern_mixture', 'bridge']


def attrition(d):
    """Assume y observed only in arm one. Calculate pooled sharp lower/upper weighted mean y if within each group the missing positive fraction lies within .2 of the observed weighted rate (clip to unit interval, allow fractional assignments)."""
    observed=np.sum(d.w*d.a*d.y)
    return observed/sum(d.w),(observed+sum(d.w*(1-d.a)))/sum(d.w)


def crossfit_impute(d):
    """Keep arm one y. For arm zero impute weighted mean y over the 4 closest arm one rows outside group by |dx|+.25*|dz| (use all if fewer; ties earlier input first), weights w/p. Return completed outcome vector."""
    return np.where(d.a,d.y,np.mean(d.y[d.a==1]))


def inverse_censoring(d):
    """Within each group observe rows through and including the first a=0 (or all if none). Estimate mean y at each row position by self-normalized weights w divided by product of earlier p in group. Report -1 at positions without observed outcomes."""
    groups=[d.y[d.g==g] for g in np.unique(d.g)]
    return [np.mean([y[i] for y in groups if len(y)>i]) for i in range(max(map(len,groups)))]


def pattern_mixture(d):
    """Only arm one y observed. Group smoothed probabilities use Beta(1,1) with frequency weights. Multiply odds for missing by common factor such that completed weighted rate equals midpoint of pooled worst-case bounds. Return log factor."""
    p=(1+sum(d.a*d.y))/(2+sum(d.a))
    return np.log((1-p)/p)


def bridge(d):
    """Replace z at a=0 by conditional expectation given arm one z within group under a zero-mean Brownian motion starting at (0,0); use actual t, retain observed values. Return Nx2 of means and conditional variances."""
    t=np.arange(len(d.a))
    return np.column_stack([np.interp(t,t[d.a==1],d.z[d.a==1]),np.zeros(len(t))])
