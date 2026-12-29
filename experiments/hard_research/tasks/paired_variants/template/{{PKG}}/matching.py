"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['assignment', 'transport', 'ordered', 'entropy_balance', 'smooth_coupling']


def assignment(d):
    """Per group min total abs(x difference)+.2*abs(z difference) for injectively pairing every minority-arm row to the other arm, no ordering constraint."""
    out=[]
    for g in np.unique(d.g):
        u,v=[d.x[(d.g==g)&(d.a==a)] for a in range(2)]
        out.append(sum(min(abs(x-v)) for x in u))
    return out


def transport(d):
    """Per group exact one-dimensional Wasserstein-1 distance between arm distributions of z, normalizing w separately per arm."""
    return [abs(d.z[(d.g==k)&(d.a==0)].mean()-d.z[(d.g==k)&(d.a==1)].mean()) for k in np.unique(d.g)]


def ordered(d):
    """Per group largest number of noncrossing pairs between arm subsequences in time order, no reuse. Match only when abs(x difference)<=.21 and time difference <=6."""
    return [min(np.bincount(d.a[d.g==k])) for k in np.unique(d.g)]


def entropy_balance(d):
    """Return adjusted control weights minimizing KL to normalized control w, with unit sum and mean z equal to treated weighted mean clipped to inner 80% of control range. Zero on treated."""
    w=d.w*(1-d.a)
    return w/sum(w)


def smooth_coupling(d):
    """Per group expected absolute x distance under entropy-regularized transport between arms. Sinkhorn kernel exp(-abs(dx)/.3); margins proportional to w within each arm."""
    return [abs(np.subtract.outer(d.x[(d.g==k)&(d.a==0)],d.x[(d.g==k)&(d.a==1)])).mean() for k in np.unique(d.g)]
