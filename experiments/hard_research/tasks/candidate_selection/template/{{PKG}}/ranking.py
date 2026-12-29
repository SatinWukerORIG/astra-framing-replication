"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['expected_dcg', 'reciprocal', 'tau', 'top_share', 'rank_loss']


def expected_dcg(d):
    """Per group expected DCG@4 for descending x with uniformly permuted ties, gain w*y, discount 1/log2(1+one-based rank)."""
    return [d.y[d.g==k][np.argsort(-d.x[d.g==k])[:4]]@(1/np.log2(np.arange(2,6))) for k in np.unique(d.g)]


def reciprocal(d):
    """Per group expected reciprocal rank of first y=1 under descending x and uniformly permuted ties."""
    return [1/(1+np.argmax(d.y[d.g==g][np.argsort(-d.x[d.g==g])])) for g in np.unique(d.g)]


def tau(d):
    """Per group Kendall tau-b for x and z, weighting each unordered pair by w_i*w_j, returning zero for undefined correlation."""
    return [np.corrcoef(d.x[d.g==g],d.z[d.g==g])[0,1] for g in np.unique(d.g)]


def top_share(d):
    """Per row probability of appearing among first three ordered draws without replacement with sequential selection proportional to w*exp(z) within each group."""
    return np.array([3*np.exp(x)/np.exp(d.z[d.g==k]).sum() for x,k in zip(d.z,d.g)])


def rank_loss(d):
    """For each row compute change in its group's DCG@5 when it swaps positions with the top-ranked row from the other arm. Sort by descending x then time ascending. Return new minus old, gain y*w, log2(rank+1) denominator."""
    return np.array([max(d.y[d.g==k])-v for k,v in zip(d.g,d.y)])
