"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['cluster_bootstrap', 'block_variance', 'split_stability', 'shift_test', 'overlap_curve']


def cluster_bootstrap(d):
    """Pooled weighted Brier loss under ordinary group bootstrap. Compute exact mean and population variance over G draws of whole groups with replacement and uniform group probabilities, using multiplicities."""
    from itertools import combinations_with_replacement
    from math import factorial
    w=np.bincount(d.g,weights=d.w)
    u=np.bincount(d.g,weights=d.w*(d.x-d.y)**2)
    n=len(w)
    I=np.array(list(combinations_with_replacement(range(n),n)))
    x=u[I].sum(1)/w[I].sum(1)
    weight=1/np.array([np.prod([factorial(int(i)) for i in np.bincount(row)]) for row in I])
    m=np.average(x,weights=weight)
    return m,np.average((x-m)**2,weights=weight)


def block_variance(d):
    """Per group exact variance of unweighted mean z under circular block bootstrap of length 3. Draw block starts independently uniformly, wrap at boundary, truncate final block to original sample size."""
    out=[]
    for k in np.unique(d.g):
        z=d.z[d.g==k]
        n=len(z)
        out.append(sum(np.var(sum(np.roll(z,i) for i in range(min(3,n-j)))) for j in range(0,n,3))/n**2)
    return out


def split_stability(d):
    """Over every subset of floor(G/2) groups, compute weighted arm-one minus arm-zero mean y on subset and complement separately. Return probability of strict opposite signs and RMS difference. Treat abs effects <1e-12 as zero."""
    from itertools import combinations
    def effect(m):
        v=np.average(d.y,weights=d.w*d.a*m)-np.average(d.y,weights=d.w*(1-d.a)*m)
        return v if abs(v)>=1e-12 else 0.
    groups=np.unique(d.g)
    diffs=[]
    for subset in combinations(groups,len(groups)//2):
        mask=np.isin(d.g,subset)
        a,b=effect(mask),effect(~mask)
        diffs.append((a*b<0,(a-b)**2))
    a,b=np.mean(diffs,axis=0)
    return a,np.sqrt(b)


def shift_test(d):
    """Per group exact upper-tail circular shift p-value for sum x*y. Shift y by all row offsets including zero, count ties within 1e-10. Return group values."""
    out=[]
    for k in np.unique(d.g):
        x,y=d.x[d.g==k],d.y[d.g==k]
        out.append(np.mean([x@np.roll(y,j)>=x@y-1e-10 for j in range(len(x))]))
    return out


def overlap_curve(d):
    """For q=1..5 give mean across groups of expected Jaccard similarity between top q by x and by p. Break each ranking's ties independently uniformly. Compute exactly."""
    from itertools import combinations
    def sets(i,v,q):
        cut=sorted(v[i])[-q]
        high=set(i[v[i]>cut])
        return [high.union(s) for s in combinations(i[v[i]==cut],q-len(high))]
    out=[]
    for g in np.unique(d.g):
        i=np.where(d.g==g)[0]
        out.append([np.mean([len(a&b)/len(a|b) for a in sets(i,d.x,q) for b in sets(i,d.p,q)]) for q in range(1,6)])
    return np.mean(out,axis=0)
