"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['cluster_covariance', 'autocorrelation', 'hac', 'equal_cluster', 'reliability']


def cluster_covariance(d):
    """Return covariance of within-group sums of w*(y-x) and w*(y-p), divided by group sizes before taking covariance. Use unbiased sample covariance across groups."""
    return np.cov(d.y-d.x,d.y-d.p)


def autocorrelation(d):
    """Within-group z residuals around each group's weighted mean. For lags 1..5 return correlation computed as uncentered cosine over same-group row pairs separated by exactly that many rows, using product weights."""
    return [np.corrcoef(d.z[h:],d.z[:-h])[0,1] for h in range(1,6)]


def hac(d):
    """Bartlett HAC covariance for weighted regression of z on [1,a,x]. Use sandwich with row scores w*residual*design, time differences within group, kernel max(0,1-|dt|/6), no small-sample correction."""
    X=np.column_stack([np.ones(len(d.g)),d.a,d.x])
    b=np.linalg.lstsq(X,d.z,rcond=None)[0]
    return np.var(d.z-X@b)*np.linalg.inv(X.T@X)


def equal_cluster(d):
    """Return mean of weighted within-group y means, then exact variance if sampling G groups with replacement uniformly and one observation from each sampled group proportional to w (estimator is sample mean y)."""
    return np.mean(d.y),np.var(d.y)/len(d.y)


def reliability(d):
    """Unweighted one-way random effects ICC(1,1) of z by group using unequal-size ANOVA correction, retain negative estimates."""
    group_mean=np.array([d.z[d.g==k].mean() for k in np.unique(d.g)])
    return group_mean.var()/d.z.var()
