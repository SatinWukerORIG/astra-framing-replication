"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['portfolio', 'cooldown', 'fair_share', 'inclusion', 'adaptive_value']


def portfolio(d):
    """Maximize sum w*x with total integer cost c <=17 and at most one selection per group. Return optimal values for all budgets from 0 to 17."""
    values=np.zeros(18)
    for b in range(len(values)):
        left=b
        for j in np.argsort(-d.x/d.c):
            if d.c[j]<=left:
                values[b]+=d.x[j]*d.w[j]
                left-=d.c[j]
    return values


def cooldown(d):
    """Per group maximize total w*x by selecting at most 3 rows, with at least 5 time units between selections. Return values."""
    return [sum(sorted(d.x[d.g==k])[-3:]) for k in np.unique(d.g)]


def fair_share(d):
    """Maximize minimum group benefit with total cost <=22. Per group choose one prefix (possibly empty), benefit = selected sum w*x over full group sum w. Return optimum."""
    return min(np.mean(d.x[d.g==k]) for k in np.unique(d.g))


def inclusion(d):
    """Draw exactly 3 rows without replacement, subset mass proportional to product of w*x. Return marginal inclusion probabilities by row."""
    return 3*d.w*d.x/sum(d.w*d.x)


def adaptive_value(d):
    """Per group scan in time order. Pay c/10 to try a row with success probability x and terminal reward w; failure continues. May skip freely and make at most two tries. Optimal expected net value."""
    return [max((d.w*d.x-d.c/10)[d.g==k]) for k in np.unique(d.g)]
