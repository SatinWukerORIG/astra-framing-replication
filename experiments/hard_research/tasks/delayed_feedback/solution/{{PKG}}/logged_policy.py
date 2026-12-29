"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['per_decision', 'normalized', 'doubly_robust', 'advantage', 'clip_path']


def per_decision(d):
    """Mean across groups of discounted y returns (gamma .91) with cumulative importance ratios for observed binary actions a under target x versus logging p. No clipping."""
    r=np.where(d.a,d.x/d.p,(1-d.x)/(1-d.p))
    return np.mean([np.cumprod(r[d.g==k])@(d.y[d.g==k]*.91**np.arange(sum(d.g==k))) for k in np.unique(d.g)])


def normalized(d):
    """Self-normalized importance estimate of y by within-group position. Use cumulative observed-action likelihood ratios (target x, logging p), normalize among groups still present at each position."""
    r=np.where(d.a,d.x/d.p,(1-d.x)/(1-d.p))
    v=[np.cumprod(r[d.g==k]) for k in np.unique(d.g)]
    return [np.average([d.y[d.g==k][i] for k in range(len(v)) if len(v[k])>i],weights=[u[i] for u in v if len(u)>i]) for i in range(max(map(len,v)))]


def doubly_robust(d):
    """Held-group-out contextual bandit value for target x. Fit per-arm weighted ridge predictions of y from [1,z] (unit L2 penalty both). Average target mixture plus observed residual times x/p or (1-x)/(1-p) by w."""
    X=np.stack([np.ones(len(d.x)),d.z],1)
    dr=np.zeros_like(d.x)
    for k in np.unique(d.g):
        for arm in (0,1):
            w=d.w*(d.a==arm)*(d.g!=k)
            pred=X@np.linalg.solve((X.T*w)@X+np.eye(2),X.T@(w*d.y))
            dr+=(d.g==k)*(d.x if arm else 1-d.x)*(pred+(d.a==arm)*(d.y-pred)/(d.p if arm else 1-d.p))
    return np.average(dr,weights=d.w)


def advantage(d):
    """Backward generalized advantage per row with gamma=.95, lambda=.8, value x and reward y-.1*c. Discount by gamma**elapsed time, one lambda per transition; group ends terminal."""
    adv=np.zeros_like(d.x)
    for i in reversed(range(len(adv))):
        adv[i]=d.y[i]-.1*d.c[i]-d.x[i]
        if i+1<len(adv) and d.g[i+1]==d.g[i]:
            adv[i]+=.95**(d.t[i+1]-d.t[i])*(d.x[i+1]+.8*adv[i+1])
    return adv


def clip_path(d):
    """For caps 1,2,4,8 return effective sample size of full-group likelihood ratios. Clip each observed-action x versus p ratio before taking the product, then use Kish ESS across groups."""
    r=np.where(d.a,d.x/d.p,(1-d.x)/(1-d.p))
    def ess(v):
        return sum(v)**2/sum(a*a for a in v)
    return [ess([np.minimum(c,r[d.g==k]).prod() for k in np.unique(d.g)]) for c in (1,2,4,8)]
