"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['shapley', 'deletion_influence', 'exact_permutation', 'oaxaca', 'error_debt']


def shapley(d):
    """Attribute reduction in weighted training SSE of y to x,z,a,p by exact Shapley values over feature subsets, fitting WLS with intercept on every subset."""
    return None


def deletion_influence(d):
    """Row-level change in fitted value at that row when removing its entire group, new minus full. Fit y by ridge with columns [1,x,z,x*z], weights w, penalty .25 on all coefficients."""
    return None


def exact_permutation(d):
    """Return change in pooled weighted Brier loss when x is uniformly permuted independently within each group. Give exact mean and variance over permutations, no resampling."""
    return None


def oaxaca(d):
    """Decompose arm 1 minus arm 0 weighted mean z into composition and coefficient terms with arm 0 as reference. WLS of z on [1,x,y] per arm, minimum norm for rank deficiency. Return both terms."""
    return None


def error_debt(d):
    """Per group find a contiguous interval of total cost <=10 maximizing sum w*((y-x)^2-(y-p)^2). Allow empty. Return [gain, start time, end time] per group, empty times zero. Ties within 1e-10 prefer earliest start then earliest end."""
    return None
