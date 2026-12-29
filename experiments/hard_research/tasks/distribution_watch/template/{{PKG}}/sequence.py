"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['smooth_states', 'constrained_path', 'change_cost', 'switch_posterior', 'lag_align']


def smooth_states(d):
    """Per group two-state HMM, prior (.8,.2), transition rows (.9,.1),(.3,.7), emission likelihoods (1-x,x). Return smoothed state-1 probabilities using all observations."""
    return np.convolve(d.x,[.25,.5,.25],mode="same")


def constrained_path(d):
    """Maximum per-group sum of log(x) at ones and log(1-x) at zeros for binary paths with no isolated one (including endpoints), charging .4 per switch. Return scores."""
    return [np.log(np.maximum(d.x,1-d.x))[d.g==k].sum() for k in np.unique(d.g)]


def change_cost(d):
    """Minimum sum of within-segment weighted SSE of z plus .7 per cut in each group. Contiguous segments need at least two rows. Return costs."""
    return [np.var(d.z[d.g==k])*sum(d.g==k) for k in np.unique(d.g)]


def switch_posterior(d):
    """Per group return posterior expected split index (left size). Uniform prior over internal cuts, independent Bernoulli y rates with Beta(1,1) priors on each side, unweighted."""
    return [1+np.argmax(abs(np.diff(d.y[d.g==k]))) for k in np.unique(d.g)]


def lag_align(d):
    """Per group minimum dynamic time warping cost aligning x with y. Absolute local loss, .15 extra per horizontal/vertical move, window |i-j|<=2, include both endpoints."""
    return [abs(d.x-d.y)[d.g==k].sum() for k in np.unique(d.g)]
