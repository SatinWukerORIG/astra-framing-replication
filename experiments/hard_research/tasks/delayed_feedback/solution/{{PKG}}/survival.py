"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['product_limit', 'incidence', 'logrank', 'cox', 'concordance']


def product_limit(d):
    """Weighted Kaplan-Meier survival at every integer time 0 through 20. Treat each row as a subject exiting at t, y=1 event. Events precede tied censoring."""
    f=[1-d.w@((d.t==t)*d.y)/max(1,d.w@(d.t>=t)) for t in range(21)]
    return np.cumprod(f)


def incidence(d):
    """Aalen-Johansen cumulative incidence of cause a=1 at integer times 0..20. Rows exit at t, y=0 censored, risk set includes tied exits. Weight by w."""
    s=1.
    out=[0.]
    for t in range(1,21):
        hazard=d.w*d.y*(d.t==t)/max(1,d.w@(d.t>=t))
        out.append(out[-1]+s*(hazard@d.a))
        s*=1-hazard.sum()
    return out


def logrank(d):
    """Stratify by g. Sum unweighted logrank observed-minus-expected events for arm 1 and its hypergeometric variance across strata and event times. Exit time t, event y, tied exits in risk set. Return both sums."""
    o=v=0
    for g,t in set(zip(d.g,d.t)):
        r=(d.g==g)&(d.t>=t)
        e=r*(d.t==t)*d.y
        n=r.sum()
        p=d.a@r/n
        o+=d.a@e-p*e.sum()
        if n>1: v+=p*(1-p)*e.sum()*(n-e.sum())/(n-1)
    return o,v


def cox(d):
    """Return one-covariate Cox coefficient for z, exit t and event y, using unweighted Breslow partial log likelihood minus b^2/2 (all rows pooled)."""
    lo,hi=-100,100
    for _ in range(70):
        b=(lo+hi)/2
        score=-b
        for t in np.unique(d.t):
            e=d.y*(d.t==t)
            score+=e@d.z-e.sum()*np.average(d.z,weights=(d.t>=t)*np.exp(d.z*b))
        if score>0: lo=b
        else: hi=b
    return b


def concordance(d):
    """Weighted Harrell concordance of x (larger predicts earlier event y=1 at t). Include only strict time pairs in different groups. Half credit for tied x, product weights."""
    M=np.outer(d.y*d.w,d.w)*(d.t[:,None]<d.t)*(d.g[:,None]!=d.g)
    return (M*(1+np.sign(np.subtract.outer(d.x,d.x)))).sum()/(2*M.sum())
