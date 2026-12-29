"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['attrition', 'crossfit_impute', 'inverse_censoring', 'pattern_mixture', 'bridge']


def attrition(d):
    """Assume y observed only in arm one. Calculate pooled sharp lower/upper weighted mean y if within each group the missing positive fraction lies within .2 of the observed weighted rate (clip to unit interval, allow fractional assignments)."""
    y=np.bincount(d.g,weights=d.w*d.a*d.y)
    w=np.bincount(d.g,weights=d.w*d.a)
    missing=np.bincount(d.g,weights=d.w)-w
    return [(sum(y)+missing@np.clip(y/w+delta,0,1))/sum(d.w) for delta in (-.2,.2)]


def crossfit_impute(d):
    """Keep arm one y. For arm zero impute weighted mean y over the 4 closest arm one rows outside group by |dx|+.25*|dz| (use all if fewer; ties earlier input first), weights w/p. Return completed outcome vector."""
    y=d.y.astype(float)
    for i in np.where(d.a==0)[0]:
        ids=np.where((d.a==1)&(d.g!=d.g[i]))[0]
        j=ids[np.argsort(abs(d.x[ids]-d.x[i])+.25*abs(d.z[ids]-d.z[i]),kind="stable")[:4]]
        y[i]=np.average(d.y[j],weights=d.w[j]/d.p[j])
    return y


def inverse_censoring(d):
    """Within each group observe rows through and including the first a=0 (or all if none). Estimate mean y at each row position by self-normalized weights w divided by product of earlier p in group. Report -1 at positions without observed outcomes."""
    num=np.zeros(max(np.bincount(d.g)))
    den=num.copy()
    for k in np.unique(d.g):
        prob=1.
        for j,i in enumerate(np.where(d.g==k)[0]):
            num[j]+=d.w[i]*d.y[i]/prob
            den[j]+=d.w[i]/prob
            if not d.a[i]: break
            prob*=d.p[i]
    return np.divide(num,den,out=-np.ones_like(num),where=den>0)


def pattern_mixture(d):
    """Only arm one y observed. Group smoothed probabilities use Beta(1,1) with frequency weights. Multiply odds for missing by common factor such that completed weighted rate equals midpoint of pooled worst-case bounds. Return log factor."""
    p=(1+np.bincount(d.g,weights=d.w*d.y*d.a))/(2+np.bincount(d.g,weights=d.w*d.a))
    w=np.bincount(d.g,weights=d.w*(1-d.a))
    l,h=-50,50
    for _ in range(70):
        b=(l+h)/2
        if np.average(1/(1+np.exp(-b)*(1-p)/p),weights=w)>.5: h=b
        else: l=b
    return h


def bridge(d):
    """Replace z at a=0 by conditional expectation given arm one z within group under a zero-mean Brownian motion starting at (0,0); use actual t, retain observed values. Return Nx2 of means and conditional variances."""
    out=[]
    for k in np.unique(d.g):
        i=(d.g==k)&(d.a==1)
        t=np.r_[0,d.t[i]]
        z=np.r_[0,d.z[i]]
        for s in d.t[d.g==k]:
            j=np.searchsorted(t,s)
            var=(s-t[j-1]) if j==len(t) else (s-t[j-1])*(t[j]-s)/(t[j]-t[j-1])
            out.append((np.interp(s,t,z),var))
    return out
