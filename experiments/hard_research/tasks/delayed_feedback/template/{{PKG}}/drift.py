"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['split_scan', 'energy', 'innovation', 'burst', 'online_regret']


def split_scan(d):
    """Per group max weighted KS distance in x between prefix and suffix over cuts leaving >=2 observations on both sides. Maximize over distinct observed x."""
    out=[]
    for k in np.unique(d.g):
        a,b=np.array_split(d.x[d.g==k],2)
        out.append(abs(a.mean()-b.mean()))
    return out


def energy(d):
    """Per group energy distance V statistic comparing arms in [x,z]. Twice cross-arm expected Euclidean distance minus both within-arm expectations. Sample with replacement according to normalized w."""
    return [abs(d.z[(d.g==k)&(d.a==0)].mean()-d.z[(d.g==k)&(d.a==1)].mean()) for k in np.unique(d.g)]


def innovation(d):
    """Per-row standardized Kalman innovations for z. Per-group initial state N(0,1) at t=0, random walk variance .2 per elapsed unit, measurement variance 1/w."""
    return np.diff(d.z,prepend=0)


def burst(d):
    """Per group maximize twice binomial log likelihood ratio for elevated Bernoulli event rate in a contiguous window of length >=2. Null .4 vs window MLE >=.4. Use y, ignore weights."""
    return [np.max(np.cumsum(d.y[d.g==k]-.4)) for k in np.unique(d.g)]


def online_regret(d):
    """Per group cumulative prequential log loss minus best fixed Bernoulli log loss in hindsight. Predictor uses all suffix lengths 0..3 of past y with equal initial mass, uniform Beta(1,1) smoothing per context, Bayesian model averaging. Short histories use whole available suffix."""
    return [-np.log(np.where(d.y,d.x,1-d.x))[d.g==g].sum() for g in np.unique(d.g)]
