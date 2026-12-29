"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['shapley', 'deletion_influence', 'exact_permutation', 'oaxaca', 'error_debt']


def shapley(d):
    """Attribute reduction in weighted training SSE of y to x,z,a,p by exact Shapley values over feature subsets, fitting WLS with intercept on every subset."""
    from itertools import combinations
    from math import comb
    X=np.column_stack([d.x,d.z,d.a,d.p])
    def loss(indices):
        A=np.column_stack([np.ones(len(X)),X[:,indices]])
        b=np.linalg.lstsq(A*np.sqrt(d.w[:,None]),d.y*np.sqrt(d.w),rcond=None)[0]
        return d.w@((d.y-A@b)**2)
    return [sum((loss(s)-loss(s+(i,)))/(4*comb(3,k)) for k in range(4) for s in combinations([j for j in range(4) if j!=i],k)) for i in range(4)]


def deletion_influence(d):
    """Row-level change in fitted value at that row when removing its entire group, new minus full. Fit y by ridge with columns [1,x,z,x*z], weights w, penalty .25 on all coefficients."""
    X=np.column_stack([np.ones(len(d.g)),d.x,d.z,d.x*d.z])
    def pred(w):
        return X@np.linalg.solve((X.T*w)@X+.25*np.eye(4),X.T@(w*d.y))
    full=pred(d.w)
    out=np.zeros_like(full)
    for g in np.unique(d.g):
        out[d.g==g]=(pred(d.w*(d.g!=g))-full)[d.g==g]
    return out


def exact_permutation(d):
    """Return change in pooled weighted Brier loss when x is uniformly permuted independently within each group. Give exact mean and variance over permutations, no resampling."""
    mean=var=0.
    for k in np.unique(d.g):
        i=d.g==k
        w,x,y=d.w[i],d.x[i],d.y[i]
        C=w[:,None]*(x-y[:,None])**2
        mean+=C.mean(0).sum()-C.trace()
        A=C-C.mean(0)-C.mean(1,keepdims=True)+C.mean()
        var+=np.sum(A*A)/(len(x)-1)
    return mean/sum(d.w),var/sum(d.w)**2


def oaxaca(d):
    """Decompose arm 1 minus arm 0 weighted mean z into composition and coefficient terms with arm 0 as reference. WLS of z on [1,x,y] per arm, minimum norm for rank deficiency. Return both terms."""
    X=np.column_stack([np.ones(len(d.x)),d.x,d.y])
    b=[]
    m=[]
    for arm in (0,1):
        w=d.w*(d.a==arm)
        m.append(np.average(X,axis=0,weights=w))
        b.append(np.linalg.lstsq(X*np.sqrt(w[:,None]),d.z*np.sqrt(w),rcond=None)[0])
    return (m[1]-m[0])@b[0],m[1]@(b[1]-b[0])


def error_debt(d):
    """Per group find a contiguous interval of total cost <=10 maximizing sum w*((y-x)^2-(y-p)^2). Allow empty. Return [gain, start time, end time] per group, empty times zero. Ties within 1e-10 prefer earliest start then earliest end."""
    out=[]
    for k in np.unique(d.g):
        i=np.where(d.g==k)[0]
        gain=d.w*((d.y-d.x)**2-(d.y-d.p)**2)
        best=(0,0,0)
        for a in i:
            for b in i[i>=a]:
                if sum(d.c[a:b+1])>10: break
                value=sum(gain[a:b+1])
                if value>best[0]+1e-10: best=(value,d.t[a],d.t[b])
        out.append(best)
    return out
