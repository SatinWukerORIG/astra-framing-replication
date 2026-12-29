"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['paired_randomization', 'jackknife', 'percentile', 'exact_fdr', 'simultaneous']


def paired_randomization(d):
    """Exact two-sided sign-flip p-value for mean of within-group arm differences of weighted y means. Include ties within 1e-10."""
    from itertools import product
    delta=[]
    for k in np.unique(d.g):
        u,v=[np.average(d.y,weights=d.w*(d.a==a)*(d.g==k)) for a in (0,1)]
        delta.append(v-u)
    return np.mean([abs(np.dot(s,delta))>=abs(sum(delta))-1e-10 for s in product([-1,1],repeat=len(delta))])


def jackknife(d):
    """Weighted pooled RMSE of x against y. Return delete-one-group jackknife bias-corrected estimate then jackknife standard error using equal replicate weights."""
    def f(w):
        return np.sqrt(np.average((d.x-d.y)**2,weights=w))
    v=np.array([f(d.w*(d.g!=k)) for k in np.unique(d.g)])
    return len(v)*f(d.w)-(len(v)-1)*v.mean(),np.sqrt(len(v)-1)*v.std()


def percentile(d):
    """Group bootstrap of pooled w-weighted x minus y mean. Draw a (400,G) table via numpy default_rng(17).integers(0,G,size=(400,G)), retain multiplicity, return linear .025,.5,.975 quantiles."""
    G=len(np.unique(d.g))
    ids=np.random.default_rng(17).integers(0,G,size=(400,G))
    v=np.bincount(d.g,weights=d.w*(d.x-d.y))[ids].sum(1)/np.bincount(d.g,weights=d.w)[ids].sum(1)
    return np.quantile(v,[.025,.5,.975])


def exact_fdr(d):
    """Per group one-sided exact Fisher p-value of enrichment of y=1 in arm 1 (unweighted). Return Benjamini-Hochberg adjusted p-values in group order."""
    from math import comb
    p=[]
    for k in np.unique(d.g):
        a,y=d.a[d.g==k],d.y[d.g==k]
        n,m,r,h=map(int,[len(a),sum(a),sum(y),a@y])
        p.append(sum(comb(r,j)*comb(n-r,m-j) for j in range(h,min(m,r)+1))/comb(n,m))
    idx=np.argsort(p)
    q=np.minimum.accumulate((np.sort(p)*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    return q[np.argsort(idx)]


def simultaneous(d):
    """Per group unweighted observed y count. Convolve independent Bernoulli(x) PMFs within groups, return probability that maximum count across independent groups is at least the largest observed count."""
    tail=int(max(np.bincount(d.g,weights=d.y)))
    less=1.
    for k in np.unique(d.g):
        pmf=[1.]
        for x in d.x[d.g==k]:
            pmf=np.convolve(pmf,[1-x,x])
        less*=sum(pmf[:tail])
    return 1-less
