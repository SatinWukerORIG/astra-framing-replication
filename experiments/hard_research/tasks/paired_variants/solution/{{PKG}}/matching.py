"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['assignment', 'transport', 'ordered', 'entropy_balance', 'smooth_coupling']


def assignment(d):
    """Per group min total abs(x difference)+.2*abs(z difference) for injectively pairing every minority-arm row to the other arm, no ordering constraint."""
    from itertools import permutations
    out=[]
    for g in np.unique(d.g):
        u,v=sorted([np.where((d.a==a)&(d.g==g))[0] for a in range(2)],key=len)
        D=abs(d.x[u,None]-d.x[v])+.2*abs(d.z[u,None]-d.z[v])
        out.append(min(sum(D[i,j] for i,j in enumerate(s)) for s in permutations(range(len(v)),len(u))))
    return out


def transport(d):
    """Per group exact one-dimensional Wasserstein-1 distance between arm distributions of z, normalizing w separately per arm."""
    out=[]
    for g in np.unique(d.g):
        i=np.where(d.g==g)[0]
        i=i[np.argsort(d.z[i])]
        s=d.w[i]*d.a[i]
        r=d.w[i]-s
        out.append(abs(np.cumsum(s/s.sum()-r/r.sum())[:-1])@np.diff(d.z[i]))
    return out


def ordered(d):
    """Per group largest number of noncrossing pairs between arm subsequences in time order, no reuse. Match only when abs(x difference)<=.21 and time difference <=6."""
    out=[]
    for g in np.unique(d.g):
        u,v=[np.where((d.g==g)&(d.a==a))[0] for a in (0,1)]
        A=np.zeros((len(u)+1,len(v)+1))
        for i,r in enumerate(u,1):
            for j,s in enumerate(v,1):
                A[i,j]=max(A[i-1,j],A[i,j-1],A[i-1,j-1]+int(abs(d.x[r]-d.x[s])<=.21 and abs(d.t[r]-d.t[s])<=6))
        out.append(A[-1,-1])
    return out


def entropy_balance(d):
    """Return adjusted control weights minimizing KL to normalized control w, with unit sum and mean z equal to treated weighted mean clipped to inner 80% of control range. Zero on treated."""
    z=d.z[d.a==0]
    t=np.clip(np.average(d.z,weights=d.w*d.a),min(z)+.1*np.ptp(z),max(z)-.1*np.ptp(z))
    lo,hi=-100,100
    for _ in range(80):
        mid=(lo+hi)/2
        w=d.w*(1-d.a)*np.exp(mid*d.z)
        if np.average(d.z,weights=w)<t: lo=mid
        else: hi=mid
    return w/w.sum()


def smooth_coupling(d):
    """Per group expected absolute x distance under entropy-regularized transport between arms. Sinkhorn kernel exp(-abs(dx)/.3); margins proportional to w within each arm."""
    out=[]
    for g in np.unique(d.g):
        i,j=[np.where((d.g==g)&(d.a==a))[0] for a in (0,1)]
        D=abs(d.x[i,None]-d.x[j])
        K=np.exp(-D/.3)
        v=np.ones(len(j))
        for _ in range(150):
            u=(d.w[i]/sum(d.w[i]))/(K@v)
            v=(d.w[j]/sum(d.w[j]))/(K.T@u)
        out.append(u@(D*K)@v)
    return out
