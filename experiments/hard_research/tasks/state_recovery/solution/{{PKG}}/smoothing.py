"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['trend', 'local_linear', 'exponential', 'pool', 'kernel_ridge']


def trend(d):
    """Per group minimize sum w*(z-u)^2 + 3*sum(second row differences of u)^2. Return smoothed u per row, ignoring time spacing."""
    out=[]
    for g in np.unique(d.g):
        w,z=d.w[d.g==g],d.z[d.g==g]
        D=np.diff(np.eye(len(w)),n=2,axis=0)
        out.extend(np.linalg.solve(np.diag(w)+3*D.T@D,w*z))
    return out


def local_linear(d):
    """Estimate z at each row's t via local linear regression within group. Bandwidth is 1.2 times distance to fourth closest row (including self). Use tricube kernel times w."""
    out=[]
    for i,g in enumerate(d.g):
        m=d.g==g
        u=d.t[m]-d.t[i]
        h=np.sort(abs(u))[3]*1.2
        w=d.w[m]*np.maximum(0,1-(abs(u)/h)**3)**3
        X=np.column_stack([np.ones(len(u)),u])
        out.append(np.linalg.solve((X.T*w)@X,X.T@(w*d.z[m]))[0])
    return out


def exponential(d):
    """Within each group choose half-life 1,2,4,8 minimizing w-weighted one-step squared error predicting z by normalized w-weighted mean of earlier z decayed exponentially in time. Return minimum SSE (skip first row)."""
    out=[]
    for g in np.unique(d.g):
        w,z,t=[a[d.g==g] for a in (d.w,d.z,d.t)]
        out.append(min(sum(w[j]*(z[j]-np.average(z[:j],weights=w[:j]*2.**((t[:j]-t[j])/h)))**2 for j in range(1,len(w))) for h in (1,2,4,8)))
    return out


def pool(d):
    """Normal-normal empirical Bayes for group mean z with known row variance 1/w. Estimate between variance via DerSimonian-Laird; center at random-effects mean. Return shrunk group means."""
    W=np.bincount(d.g,weights=d.w)
    m=np.bincount(d.g,weights=d.w*d.z)/W
    Q=W@((m-np.average(m,weights=W))**2)
    v=max(0,(Q-len(W)+1)/(sum(W)-W@W/sum(W)))
    center=np.average(m,weights=1/(v+1/W))
    return (center+m*W*v)/(1+W*v)


def kernel_ridge(d):
    """Per held-out group predict y using all other groups. Kernel exp(-abs(dx)-abs(dz)), solve (K_train+diag(.4/w_train)) b=y_train. Return held-out predictions per row."""
    K=np.exp(-abs(np.subtract.outer(d.x,d.x))-abs(np.subtract.outer(d.z,d.z)))
    out=np.zeros_like(d.x)
    for k in np.unique(d.g):
        m=d.g!=k
        out[~m]=K[~m][:,m]@np.linalg.solve(K[m][:,m]+np.diag(.4/d.w[m]),d.y[m])
    return out
