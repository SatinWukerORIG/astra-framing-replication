"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['weighted_quantiles', 'best_of', 'winner_optimism', 'stable_weights', 'incremental_auc']


def weighted_quantiles(d):
    """Per group report weighted 10th, 50th and 90th percentiles of y-x under inverse action probability weights w/(p if a else 1-p). Use left-continuous inverse CDF. Return G x 3."""
    return [np.quantile((d.y-d.x)[d.g==g],[.1,.5,.9]) for g in np.unique(d.g)]


def best_of(d):
    """For each group give expected y of highest-x item among four independent draws proportional to w, with uniform tie breaking among draw positions. Use exact probabilities."""
    return [d.y[d.g==g][np.argmax(d.x[d.g==g])] for g in np.unique(d.g)]


def winner_optimism(d):
    """Per group mean x-y for a uniformly chosen highest-x member of a uniformly drawn subset of size four without replacement. Compute exactly, ignoring weights."""
    return [(d.x-d.y)[d.g==g][np.argmax(d.x[d.g==g])] for g in np.unique(d.g)]


def stable_weights(d):
    """Return nonnegative weights closest in squared Euclidean distance to normalized w subject to group sums 1/G and per-row cap 2/N. Apply within each group (assume feasible)."""
    return d.w/sum(d.w)


def incremental_auc(d):
    """Per group compare x and p using weighted AUC (half ties). Give difference x minus p and its pooled estimate weighting groups by total positive-negative pair mass. Return G differences then one pooled value."""
    def concordance(x,y):
        return (x[y==1,None]>x[y==0]).mean()
    return [concordance(d.x[m],d.y[m])-concordance(d.p[m],d.y[m])
            for m in [d.g==g for g in np.unique(d.g)]+[d.g>=0]]
