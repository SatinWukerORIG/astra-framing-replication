"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['smooth_states', 'constrained_path', 'change_cost', 'switch_posterior', 'lag_align']


def smooth_states(d):
    """Per group two-state HMM, prior (.8,.2), transition rows (.9,.1),(.3,.7), emission likelihoods (1-x,x). Return smoothed state-1 probabilities using all observations."""
    out=np.zeros_like(d.x)
    T=np.array([[.9,.1],[.3,.7]])
    for k in np.unique(d.g):
        i=np.where(d.g==k)[0]
        E=np.column_stack([1-d.x[i],d.x[i]])
        a=np.array([.8,.2])
        for j,e in zip(i,E):
            a=a*e
            out[j]=a[1]/a.sum()
            a=a@T
        b=np.ones(2)
        for j,e in zip(i[::-1],E[::-1]):
            out[j]=out[j]*b[1]/(np.array([1-out[j],out[j]])@b)
            b=T@(e*b)
    return out


def constrained_path(d):
    """Maximum per-group sum of log(x) at ones and log(1-x) at zeros for binary paths with no isolated one (including endpoints), charging .4 per switch. Return scores."""
    out=[]
    for k in np.unique(d.g):
        z,u,v=0,-np.inf,-np.inf
        for x in d.x[d.g==k]:
            z,u,v=max(z,v-.4)+np.log1p(-x),z-.4+np.log(x) if np.isfinite(u) or np.isfinite(v) else np.log(x),max(u,v)+np.log(x)
        out.append(max(z,v))
    return out


def change_cost(d):
    """Minimum sum of within-segment weighted SSE of z plus .7 per cut in each group. Contiguous segments need at least two rows. Return costs."""
    out=[]
    for k in np.unique(d.g):
        z,w=d.z[d.g==k],d.w[d.g==k]
        cost=[-.7,np.inf]
        for j in range(2,len(z)+1):
            cost.append(min(cost[i]+.7+np.average((z[i:j]-np.average(z[i:j],weights=w[i:j]))**2,weights=w[i:j])*w[i:j].sum() for i in range(j-1)))
        out.append(cost[-1])
    return out


def switch_posterior(d):
    """Per group return posterior expected split index (left size). Uniform prior over internal cuts, independent Bernoulli y rates with Beta(1,1) priors on each side, unweighted."""
    from math import comb
    def evidence(y):
        return 1/((len(y)+1)*comb(len(y),int(sum(y))))
    result=[]
    for k in np.unique(d.g):
        y=d.y[d.g==k]
        cuts=range(1,len(y))
        result.append(np.average(list(cuts),weights=[evidence(y[:i])*evidence(y[i:]) for i in cuts]))
    return result


def lag_align(d):
    """Per group minimum dynamic time warping cost aligning x with y. Absolute local loss, .15 extra per horizontal/vertical move, window |i-j|<=2, include both endpoints."""
    result=[]
    for k in np.unique(d.g):
        x,y=d.x[d.g==k],d.y[d.g==k]
        C=np.full((len(x)+1,)*2,np.inf)
        C[0,0]=0
        for i,u in enumerate(x,1):
            for j,v in enumerate(y,1):
                if abs(i-j)<=2:
                    C[i,j]=abs(u-v)+min(C[i-1,j-1],.15+C[i-1,j],.15+C[i,j-1])
        result.append(C[-1,-1])
    return result
