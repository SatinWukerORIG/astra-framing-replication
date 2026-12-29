"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['paired_randomization', 'jackknife', 'percentile', 'exact_fdr', 'simultaneous']


def paired_randomization(d):
    """Exact two-sided sign-flip p-value for mean of within-group arm differences of weighted y means. Include ties within 1e-10."""
    return None


def jackknife(d):
    """Weighted pooled RMSE of x against y. Return delete-one-group jackknife bias-corrected estimate then jackknife standard error using equal replicate weights."""
    return None


def percentile(d):
    """Group bootstrap of pooled w-weighted x minus y mean. Draw a (400,G) table via numpy default_rng(17).integers(0,G,size=(400,G)), retain multiplicity, return linear .025,.5,.975 quantiles."""
    return None


def exact_fdr(d):
    """Per group one-sided exact Fisher p-value of enrichment of y=1 in arm 1 (unweighted). Return Benjamini-Hochberg adjusted p-values in group order."""
    return None


def simultaneous(d):
    """Per group unweighted observed y count. Convolve independent Bernoulli(x) PMFs within groups, return probability that maximum count across independent groups is at least the largest observed count."""
    return None
