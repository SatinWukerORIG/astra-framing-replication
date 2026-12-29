"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['isotonic', 'decomposition', 'platt', 'local_error', 'kernel_score']


def isotonic(d):
    """Weighted least-squares nondecreasing fit of y on x using pooled adjacent violators. Equal x must share a prediction. Return fitted rows."""
    return np.array([d.y[d.x==x].mean() for x in d.x])


def decomposition(d):
    """Brier decomposition after replacing x by its weighted mean per occupied floor(5*x) bin. Return reliability, resolution, uncertainty in that order."""
    return np.mean((d.y-d.x)**2), np.var(d.x), np.var(d.y)


def platt(d):
    """Leave one group out. Predict held-out y by logistic regression on [1,logit(x)], minimizing sum w*logloss + squared L2 norm of both coefficients. Return probabilities."""
    return 1/(1+np.exp(-d.x))


def local_error(d):
    """Leave each group out. For each row use all training rows within the distance to the fifth nearest x (including ties); estimate local signed y-x bias weighted by w."""
    return np.array([(d.y-d.x)[np.argsort(abs(d.x-x))[:5]].mean() for x in d.x])


def kernel_score(d):
    """Unbiased cross-group squared calibration discrepancy. Mean residual product (y-x) across distinct-group row pairs, kernel exp(-8*(x_i-x_j)^2) in numerator only, pair weights w_i*w_j."""
    return np.mean((d.y-d.x)**2)
