"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['cluster_covariance', 'autocorrelation', 'hac', 'equal_cluster', 'reliability']


def cluster_covariance(d):
    """Return covariance of within-group sums of w*(y-x) and w*(y-p), divided by group sizes before taking covariance. Use unbiased sample covariance across groups."""
    residuals=np.column_stack([np.bincount(d.g,weights=d.w*(d.y-v))/np.bincount(d.g) for v in (d.x,d.p)])
    return np.cov(residuals.T)


def autocorrelation(d):
    """Within-group z residuals around each group's weighted mean. For lags 1..5 return correlation computed as uncentered cosine over same-group row pairs separated by exactly that many rows, using product weights."""
    z=d.z-(np.bincount(d.g,weights=d.w*d.z)/np.bincount(d.g,weights=d.w))[d.g]
    out=[]
    for h in range(1,6):
        w=d.w[h:]*d.w[:-h]*(d.g[h:]==d.g[:-h])
        a,b=z[h:],z[:-h]
        out.append((w*a)@b/np.sqrt((w@(a*a))*(w@(b*b))))
    return out


def hac(d):
    """Bartlett HAC covariance for weighted regression of z on [1,a,x]. Use sandwich with row scores w*residual*design, time differences within group, kernel max(0,1-|dt|/6), no small-sample correction."""
    X=np.column_stack([np.ones(len(d.g)),d.a,d.x])
    M=np.linalg.inv((X.T*d.w)@X)
    S=(d.w*(d.z-X@M@X.T@(d.z*d.w)))[:,None]*X
    K=(d.g[:,None]==d.g)*np.maximum(0,1-abs(np.subtract.outer(d.t,d.t))/6)
    return M@S.T@K@S@M


def equal_cluster(d):
    """Return mean of weighted within-group y means, then exact variance if sampling G groups with replacement uniformly and one observation from each sampled group proportional to w (estimator is sample mean y)."""
    p=np.bincount(d.g,weights=d.y*d.w)/np.bincount(d.g,weights=d.w)
    return p.mean(),p.mean()*(1-p.mean())/len(p)


def reliability(d):
    """Unweighted one-way random effects ICC(1,1) of z by group using unequal-size ANOVA correction, retain negative estimates."""
    n=np.bincount(d.g)
    m=np.bincount(d.g,weights=d.z)/n
    b=n@((m-d.z.mean())**2)/(len(n)-1)
    w=sum((d.z-m[d.g])**2)/(len(d.g)-len(n))
    k=(sum(n)-n@n/sum(n))/(len(n)-1)
    return (b-w)/(b+(k-1)*w)
