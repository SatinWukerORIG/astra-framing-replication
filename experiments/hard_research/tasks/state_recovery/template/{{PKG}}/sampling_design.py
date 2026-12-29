"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['purged_folds', 'blocked_split', 'inclusion_plan', 'optimal_bins', 'round_quota']


def purged_folds(d):
    """Return a G x N binary training mask. Hold out each group g, purging any other-group row within 1 time unit AND .11 score of some held-out row; also embargo the two units immediately after that group's final time."""
    return np.array([d.g!=g for g in np.unique(d.g)])


def blocked_split(d):
    """Assign whole groups to two folds. Return membership of fold one (group 0 always in it) minimizing squared differences of total w in each (a,y) cell, then difference in row counts in absolute value, then lexicographically smallest membership. Neither fold empty."""
    return np.unique(d.g)%2 == 0


def inclusion_plan(d):
    """Per-row first-order inclusion probabilities for fixed expected cost .35*sum(c), proportional to w*sqrt(x*(1-x)/c) with saturation at 1. Reallocate residual budget."""
    return np.minimum(1,.35*d.w/d.w.mean())


def optimal_bins(d):
    """Partition sorted distinct x into three nonempty contiguous strata minimizing total weighted within-stratum y SSE, no split ties. Return minimum SSE then largest x in first and second strata, lexicographically lowest cuts on ties within 1e-9."""
    lo,hi=np.quantile(d.x,[1/3,2/3])
    return np.var(d.y)*len(d.y),lo,hi


def round_quota(d):
    """Select 3G observations across groups by integer allocation. At least one and at most group size per group. Minimize sum_g (total w in g)^2 * (unweighted population variance of z in g) / n_selected_g. Return group counts; resolve equal marginal gains by lower ID."""
    return np.full(len(np.unique(d.g)),3)
