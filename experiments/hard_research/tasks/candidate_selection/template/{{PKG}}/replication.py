"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['cluster_bootstrap', 'block_variance', 'split_stability', 'shift_test', 'overlap_curve']


def cluster_bootstrap(d):
    """Pooled weighted Brier loss under ordinary group bootstrap. Compute exact mean and population variance over G draws of whole groups with replacement and uniform group probabilities, using multiplicities."""
    return None


def block_variance(d):
    """Per group exact variance of unweighted mean z under circular block bootstrap of length 3. Draw block starts independently uniformly, wrap at boundary, truncate final block to original sample size."""
    return None


def split_stability(d):
    """Over every subset of floor(G/2) groups, compute weighted arm-one minus arm-zero mean y on subset and complement separately. Return probability of strict opposite signs and RMS difference. Treat abs effects <1e-12 as zero."""
    return None


def shift_test(d):
    """Per group exact upper-tail circular shift p-value for sum x*y. Shift y by all row offsets including zero, count ties within 1e-10. Return group values."""
    return None


def overlap_curve(d):
    """For q=1..5 give mean across groups of expected Jaccard similarity between top q by x and by p. Break each ranking's ties independently uniformly. Compute exactly."""
    return None
