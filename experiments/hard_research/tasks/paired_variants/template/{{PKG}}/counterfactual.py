"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['overlap', 'marginal', 'residual_effect', 'dose_response', 'randomization_bounds']


def overlap(d):
    """Weighted arm difference in mean y (one minus zero) using overlap weights w*(1-p) on treated, w*p on controls. Append leave-one-group-out jackknife standard error."""
    a,b=[d.y[d.a==arm] for arm in (1,0)]
    return a.mean()-b.mean(),np.sqrt(a.var()/len(a)+b.var()/len(b))


def marginal(d):
    """Within each group fit a weighted ridge of y on [1,a,z,z*a] with unit penalty including intercept. Standardize predicted arm differences over the entire pooled w-weighted z distribution. Return one value per fitted group."""
    return [np.mean(d.y[(d.a==1)&(d.g==g)])-np.mean(d.y[(d.a==0)&(d.g==g)]) for g in np.unique(d.g)]


def residual_effect(d):
    """Held-group-out residualization. Train separate weighted ridge regressions for y and a on [1,z,x,p] using w, penalty 2 on all coefficients. Return pooled weighted no-intercept slope of held-out y residuals on a residuals."""
    return np.cov(d.y,d.a,ddof=0)[0,1]/np.var(d.a)


def dose_response(d):
    """For odds multipliers .25,.5,1,2,4 reweight observed binary actions from p to shifted probabilities using normalized likelihood ratios times w. Return vector of weighted y means."""
    return [np.average(d.y,weights=d.w*np.where(d.a,m,1)) for m in (.25,.5,1,2,4)]


def randomization_bounds(d):
    """Within each group pair arm-one and arm-zero observations by their time ranks, truncating longer arm. Ignore tied y. Return sharp one-sided upper-tail sign-test probability bounds for observed count of positive differences if independent pair win odds lie in [.5,2]. Pool pairs."""
    wins=sum(d.a*d.y)
    return (1/3)**int(wins),(2/3)**int(wins)
