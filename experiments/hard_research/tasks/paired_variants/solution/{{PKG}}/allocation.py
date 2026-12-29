"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['portfolio', 'cooldown', 'fair_share', 'inclusion', 'adaptive_value']


def portfolio(d):
    """Maximize sum w*x with total integer cost c <=17 and at most one selection per group. Return optimal values for all budgets from 0 to 17."""
    table=np.zeros(18)
    for k in np.unique(d.g):
        nxt=table.copy()
        for i in np.where(d.g==k)[0]:
            c=d.c[i]
            nxt[c:]=np.maximum(nxt[c:],table[:-c]+d.w[i]*d.x[i])
        table=nxt
    return table


def cooldown(d):
    """Per group maximize total w*x by selecting at most 3 rows, with at least 5 time units between selections. Return values."""
    out=[]
    for k in np.unique(d.g):
        i=np.where(d.g==k)[0]
        v=np.zeros((len(i)+1,4))
        for j,r in enumerate(i,1):
            prev=np.searchsorted(d.t[i],d.t[r]-5,side='right')
            v[j,1:]=np.maximum(v[j-1,1:],v[prev,:-1]+d.w[r]*d.x[r])
        out.append(v[-1,-1])
    return out


def fair_share(d):
    """Maximize minimum group benefit with total cost <=22. Per group choose one prefix (possibly empty), benefit = selected sum w*x over full group sum w. Return optimum."""
    values=[0.]
    options=[]
    for k in np.unique(d.g):
        w=d.w[d.g==k]
        b=np.r_[0,(w*d.x[d.g==k]).cumsum()/w.sum()]
        options.append((np.r_[0,d.c[d.g==k].cumsum()],b))
        values.extend(b)
    return max(q for q in values if sum(min(cost[b>=q],default=100) for cost,b in options)<=22)


def inclusion(d):
    """Draw exactly 3 rows without replacement, subset mass proportional to product of w*x. Return marginal inclusion probabilities by row."""
    r=d.w*d.x
    s=r.sum()-r
    p=r*(s*s-(r@r-r*r))/2
    return 3*p/p.sum()


def adaptive_value(d):
    """Per group scan in time order. Pay c/10 to try a row with success probability x and terminal reward w; failure continues. May skip freely and make at most two tries. Optimal expected net value."""
    out=[]
    for k in np.unique(d.g):
        v=np.zeros(3)
        for i in np.where(d.g==k)[0][::-1]:
            v[1:]=np.maximum(v[1:],d.x[i]*d.w[i]-d.c[i]/10+(1-d.x[i])*v[:-1])
        out.append(v[-1])
    return out
