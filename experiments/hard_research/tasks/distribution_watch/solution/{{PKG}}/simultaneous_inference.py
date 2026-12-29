"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['sign_band', 'confidence_sequence', 'holm', 'random_effects', 'exact_trend']


def sign_band(d):
    """Per group compute unweighted means of y-x, y-p, x-p. Return 95th percentile (inverted CDF) of largest absolute coordinate of the average after independent fair group sign flips. Enumerate exactly."""
    from itertools import product
    X=np.column_stack([np.bincount(d.g,weights=v)/np.bincount(d.g) for v in (d.y-d.x,d.y-d.p,d.x-d.p)])
    flips=np.array(list(product((-1,1),repeat=len(X))))
    return np.quantile(np.max(abs(flips@X),axis=1)/len(X),.95,method='inverted_cdf')


def confidence_sequence(d):
    """Per row running 95% Bernoulli confidence set from uniform mixture likelihood ratio <=20. For each unweighted within-group y prefix retain p where Beta(s+1,n-s+1) <=20*p^s*(1-p)^(n-s). Return Nx2 endpoints."""
    from math import comb
    out=[]
    for g in np.unique(d.g):
        for n,s in enumerate(d.y[d.g==g].cumsum(),1):
            threshold=1/(20*(n+1)*comb(n,int(s)))
            def bound(edge):
                inner=s/n
                for _ in range(55):
                    m=(inner+edge)/2
                    if m**s*(1-m)**(n-s)>=threshold: inner=m
                    else: edge=m
                return inner
            out.append((bound(0),bound(1)))
    return out


def holm(d):
    """Two-sided exact binomial tests for y rate=.5 within each group (ignore w). Use doubled smaller inclusive tail, capped at 1. Return Holm adjusted p-values."""
    from math import comb
    p=[]
    for k in np.unique(d.g):
        y=d.y[d.g==k]
        p.append(min(1,2*sum(comb(len(y),i) for i in range(1+int(min(sum(y),len(y)-sum(y)))))/2**len(y)))
    i=np.argsort(p)
    return np.minimum(1,np.maximum.accumulate(np.sort(p)*np.arange(len(p),0,-1)))[np.argsort(i)]


def random_effects(d):
    """Mean z in each group with known variance 1/sum(w) using w. Pool under Gaussian random effects by maximizing profile log likelihood over variances 0,.01,...,3. Return variance, pooled estimate, conditional standard error. Prefer smallest variance on ties."""
    w=np.bincount(d.g,weights=d.w)
    z=np.bincount(d.g,weights=d.w*d.z)/w
    def fit(v):
        a=1/(v+1/w)
        mu=np.average(z,weights=a)
        return (a@((z-mu)**2)-sum(np.log(a)),v,mu,1/np.sqrt(sum(a)))
    return min(fit(i/100) for i in range(301))[1:]


def exact_trend(d):
    """Combine strata by summing one-based time ranks of y-positive rows. Exact upper-tail p-value under independent uniform within-group permutations of y, ignoring weights. Include ties."""
    from itertools import combinations
    target=0
    pmf=[1.]
    for k in np.unique(d.g):
        y=d.y[d.g==k]
        t=np.arange(1,len(y)+1)
        target+=int(t@y)
        hist=np.bincount([sum(s) for s in combinations(t,int(sum(y)))])
        pmf=np.convolve(pmf,hist/hist.sum())
    return sum(pmf[target:])
