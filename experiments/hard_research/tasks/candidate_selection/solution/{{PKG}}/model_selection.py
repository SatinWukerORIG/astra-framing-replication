"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['nested_ridge', 'stack', 'bayes_average', 'robust_stack', 'mdl']


def nested_ridge(d):
    """Predict z from [1,x,a,p] by nested leave-group-out ridge. Within each outer training set select penalty from .1,1,10,100 minimizing summed inner held-group SSE. Unit observation weights, penalize all coefficients, smallest penalty on ties. Return outer predictions."""
    X=np.column_stack([np.ones(len(d.g)),d.x,d.a,d.p])
    def predict(train,valid,pen):
        return X[valid]@np.linalg.solve(X[train].T@X[train]+pen*np.eye(4),X[train].T@d.z[train])
    out=np.zeros_like(d.x)
    for k in np.unique(d.g):
        m=d.g!=k
        def cv(pen):
            return sum(sum((d.z[d.g==j]-predict(m&(d.g!=j),d.g==j,pen))**2) for j in np.unique(d.g[m]))
        out[~m]=predict(m,~m,min((.1,1,10,100),key=cv))
    return out


def stack(d):
    """For each held-out group choose convex combination of x, p and .5 minimizing training weighted Brier loss. Return held-out predictions. Require nonnegative coefficients summing to one."""
    from itertools import combinations
    X=np.column_stack([d.x,d.p,np.full(len(d.g),.5)])
    result=np.zeros(len(X))
    for g in np.unique(d.g):
        w=d.w*(d.g!=g)
        best=np.inf
        for n in range(1,4):
            for idx in combinations(range(3),n):
                A=X[:,idx]
                M=np.ones((n+1,n+1))
                M[-1,-1]=0
                M[:-1,:-1]=(A.T*w)@A
                b=np.linalg.solve(M,np.r_[A.T@(d.y*w),1])[:-1]
                s=w@((d.y-A@b)**2)
                if min(b)>=-1e-10 and s<best:
                    result[d.g==g]=A[d.g==g]@b
                    best=s
    return result


def bayes_average(d):
    """For y regressed on any subset of [x,z,p,a] plus intercept, independent standard Gaussian coefficients and unit Gaussian noise. Return posterior inclusion probabilities under uniform subset prior and unweighted likelihood."""
    from itertools import product
    X=np.column_stack([d.x,d.z,d.p,d.a])
    masks=np.array(list(product((False,True),repeat=4)))
    scores=[]
    for m in masks:
        A=np.column_stack([np.ones(len(d.g)),X[:,m]])
        Q=A.T@A+np.eye(A.shape[1])
        h=A.T@d.y
        scores.append((h@np.linalg.solve(Q,h)-np.linalg.slogdet(Q)[1])/2)
    return np.average(masks,axis=0,weights=np.exp(scores))


def robust_stack(d):
    """Choose lambda in [0,1] to minimize worst group w-weighted Brier loss of lambda*x+(1-lambda)*p. Return optimal loss and lambda (absolute lambda tolerance 1e-6)."""
    def risk(a):
        e=(a*d.x+(1-a)*d.p-d.y)**2
        return max(np.bincount(d.g,weights=d.w*e)/np.bincount(d.g,weights=d.w))
    l,h=0.,1.
    for _ in range(100):
        u,v=(2*l+h)/3,(l+2*h)/3
        if risk(u)>risk(v): l=u
        else: h=v
    return risk(h),h


def mdl(d):
    """Per group minimum negative log probability in nats encoding y as contiguous constant-rate segments. Cost per segment is minus log Beta(s+1,n-s+1) with s ones in n rows, plus log(group size) per internal cut."""
    from math import comb, log
    out=[]
    for g in np.unique(d.g):
        y=d.y[d.g==g]
        C=[-log(len(y))]
        for j in range(1,len(y)+1):
            C.append(min(C[i]+log(len(y))+log((j-i+1)*comb(j-i,int(sum(y[i:j])))) for i in range(j)))
        out.append(C[-1])
    return out
