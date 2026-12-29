"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['overlap', 'marginal', 'residual_effect', 'dose_response', 'randomization_bounds']


def overlap(d):
    """Weighted arm difference in mean y (one minus zero) using overlap weights w*(1-p) on treated, w*p on controls. Append leave-one-group-out jackknife standard error."""
    def est(w):
        return np.average(d.y,weights=w*(1-d.p)*d.a)-np.average(d.y,weights=w*d.p*(1-d.a))
    r=[est(d.w*(d.g!=k)) for k in np.unique(d.g)]
    return est(d.w),np.sqrt(len(r)-1)*np.std(r)


def marginal(d):
    """Within each group fit a weighted ridge of y on [1,a,z,z*a] with unit penalty including intercept. Standardize predicted arm differences over the entire pooled w-weighted z distribution. Return one value per fitted group."""
    X=np.column_stack([np.ones(len(d.g)),d.a,d.z,d.a*d.z])
    out=[]
    for k in np.unique(d.g):
        w=d.w*(d.g==k)
        b=np.linalg.solve((X.T*w)@X+np.eye(4),X.T@(w*d.y))
        out.append(b[1]+b[3]*np.average(d.z,weights=d.w))
    return out


def residual_effect(d):
    """Held-group-out residualization. Train separate weighted ridge regressions for y and a on [1,z,x,p] using w, penalty 2 on all coefficients. Return pooled weighted no-intercept slope of held-out y residuals on a residuals."""
    X=np.column_stack([np.ones(len(d.g)),d.z,d.x,d.p])
    Y=np.column_stack([d.y,d.a])
    r=np.zeros_like(Y,dtype=float)
    for k in np.unique(d.g):
        w=d.w*(d.g!=k)
        pred=X@np.linalg.solve((X.T*w)@X+2*np.eye(4),(X.T*w)@Y)
        r[d.g==k]=(Y-pred)[d.g==k]
    return (d.w*r[:,1])@r[:,0]/(d.w@(r[:,1]**2))


def dose_response(d):
    """For odds multipliers .25,.5,1,2,4 reweight observed binary actions from p to shifted probabilities using normalized likelihood ratios times w. Return vector of weighted y means."""
    return [np.average(d.y,weights=d.w*np.where(d.a,m,1)/(1-d.p+m*d.p)) for m in (.25,.5,1,2,4)]


def randomization_bounds(d):
    """Within each group pair arm-one and arm-zero observations by their time ranks, truncating longer arm. Ignore tied y. Return sharp one-sided upper-tail sign-test probability bounds for observed count of positive differences if independent pair win odds lie in [.5,2]. Pool pairs."""
    from math import comb
    delta=[]
    for k in np.unique(d.g):
        a,b=[d.y[(d.g==k)&(d.a==arm)] for arm in (1,0)]
        delta.extend(int(x-y) for x,y in zip(a,b) if x!=y)
    n=len(delta)
    return [sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(delta.count(1),n+1)) for p in (1/3,2/3)]
