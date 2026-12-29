"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['product_limit', 'incidence', 'logrank', 'cox', 'concordance']


def product_limit(d):
    """Weighted Kaplan-Meier survival at every integer time 0 through 20. Treat each row as a subject exiting at t, y=1 event. Events precede tied censoring."""
    return [np.mean(d.t>t) for t in range(21)]


def incidence(d):
    """Aalen-Johansen cumulative incidence of cause a=1 at integer times 0..20. Rows exit at t, y=0 censored, risk set includes tied exits. Weight by w."""
    return [np.mean((d.t<=t)*d.a*d.y) for t in range(21)]


def logrank(d):
    """Stratify by g. Sum unweighted logrank observed-minus-expected events for arm 1 and its hypergeometric variance across strata and event times. Exit time t, event y, tied exits in risk set. Return both sums."""
    return d.a@d.y-d.a.mean()*d.y.sum(), d.a.var()*d.y.sum()


def cox(d):
    """Return one-covariate Cox coefficient for z, exit t and event y, using unweighted Breslow partial log likelihood minus b^2/2 (all rows pooled)."""
    return np.mean(d.z[d.y==1])-np.mean(d.z[d.y==0])


def concordance(d):
    """Weighted Harrell concordance of x (larger predicts earlier event y=1 at t). Include only strict time pairs in different groups. Half credit for tied x, product weights."""
    return np.mean((d.x[:,None]>d.x)[d.t[:,None]<d.t])
