"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['sandwich', 'within', 'quantile', 'random_intercept', 'robust_line']


def sandwich(d):
    """Return cluster-robust covariance of WLS coefficients for y on [1,x,z,a]. Use w, cluster by g and apply CR1 multiplier G/(G-1)*(N-1)/(N-4). Assume full rank."""
    X=np.column_stack([np.ones(len(d.x)),d.x,d.z,d.a])
    B=np.linalg.inv((X.T*d.w)@X)
    r=d.w*(d.y-X@B@X.T@(d.y*d.w))
    S=np.stack([X.T@(r*(d.g==k)) for k in np.unique(d.g)])
    G,N=len(S),len(X)
    return B@S.T@S@B*(G/(G-1))*((N-1)/(N-4))


def within(d):
    """Two-way fixed-effects WLS slopes for y on x and z, absorbing group and integer time as categorical effects with row weights w. Return the two slopes."""
    X=np.column_stack([d.x,d.z,d.g[:,None]==np.unique(d.g),d.t[:,None]==np.unique(d.t)])
    return np.linalg.lstsq(np.sqrt(d.w[:,None])*X,np.sqrt(d.w)*d.y,rcond=None)[0][:2]


def quantile(d):
    """Fit weighted .75 quantile line for z on x by enumerating lines through pairs with different x. Among objectives within 1e-9 of minimum prefer smaller abs(slope), then slope, then intercept. Return [intercept,slope]."""
    i,j=np.where(d.x[:,None]>d.x)
    b=(d.z[i]-d.z[j])/(d.x[i]-d.x[j])
    a=d.z[i]-b*d.x[i]
    R=d.z-b[:,None]*d.x-a[:,None]
    loss=np.maximum(.75*R,-.25*R)@d.w
    k=min(np.where(loss<=min(loss)+1e-9)[0],key=lambda k:(abs(b[k]),b[k],a[k]))
    return a[k],b[k]


def random_intercept(d):
    """Return GLS coefficients [intercept,x,a] predicting z and group BLUPs appended in group order. Known random intercept variance .6, independent errors variance 1/w."""
    X=np.column_stack([np.ones(len(d.x)),d.x,d.a])
    Z=(d.g[:,None]==np.unique(d.g)).astype(float)
    W=np.linalg.inv(.6*Z@Z.T+np.diag(1/d.w))
    b=np.linalg.solve(X.T@W@X,X.T@W@d.z)
    return np.r_[b,.6*Z.T@W@(d.z-X@b)]


def robust_line(d):
    """Fit [1,x,a] to z minimizing weighted sum of Huber losses (delta .7, half squared inside) plus .5 times squared norm of coefficients, including intercept."""
    X=np.column_stack([np.ones(len(d.x)),d.x,d.a])
    b=np.zeros(3)
    for _ in range(300):
        w=d.w*np.minimum(1,.7/np.maximum(abs(d.z-X@b),1e-12))
        b=np.linalg.solve((X.T*w)@X+np.eye(3),X.T@(w*d.z))
    return b
