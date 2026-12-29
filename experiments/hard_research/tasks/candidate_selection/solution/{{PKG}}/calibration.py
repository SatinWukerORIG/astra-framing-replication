"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['isotonic', 'decomposition', 'platt', 'local_error', 'kernel_score']


def isotonic(d):
    """Weighted least-squares nondecreasing fit of y on x using pooled adjacent violators. Equal x must share a prediction. Return fitted rows."""
    blocks=[]
    for x in np.unique(d.x):
        i=d.x==x
        blocks.append((x,d.w[i].sum(),d.w[i]@d.y[i]))
        while len(blocks)>1 and blocks[-2][2]*blocks[-1][1]>blocks[-1][2]*blocks[-2][1]:
            b,w,y=blocks.pop()
            _,u,v=blocks.pop()
            blocks.append((b,w+u,y+v))
    return [next(y/w for b,w,y in blocks if b>=x) for x in d.x]


def decomposition(d):
    """Brier decomposition after replacing x by its weighted mean per occupied floor(5*x) bin. Return reliability, resolution, uncertainty in that order."""
    q=(5*d.x).astype(int)
    base=np.average(d.y,weights=d.w)
    rel=res=0.
    for j in np.unique(q):
        w=d.w*(q==j)
        r=np.average(d.y,weights=w)
        rel+=w.sum()*(np.average(d.x,weights=w)-r)**2
        res+=w.sum()*(r-base)**2
    return rel/d.w.sum(),res/d.w.sum(),base*(1-base)


def platt(d):
    """Leave one group out. Predict held-out y by logistic regression on [1,logit(x)], minimizing sum w*logloss + squared L2 norm of both coefficients. Return probabilities."""
    X=np.stack([np.ones(len(d.x)),np.log(d.x/(1-d.x))],1)
    out=d.x.copy()
    for k in np.unique(d.g):
        w=d.w*(d.g!=k)
        b=np.zeros(2)
        for _ in range(50):
            p=1/(1+np.exp(-X@b))
            delta=np.linalg.solve((X.T*(w*p*(1-p)))@X+2*np.eye(2),X.T@(w*(p-d.y))+2*b)
            b-=delta
            if np.linalg.norm(delta)<1e-10: break
        out[d.g==k]=(1/(1+np.exp(-X@b)))[d.g==k]
    return out


def local_error(d):
    """Leave each group out. For each row use all training rows within the distance to the fifth nearest x (including ties); estimate local signed y-x bias weighted by w."""
    out=[]
    for x,k in zip(d.x,d.g):
        dist=np.where(d.g!=k,abs(d.x-x),np.inf)
        out.append(np.average(d.y-d.x,weights=d.w*(dist<=np.sort(dist)[4])))
    return out


def kernel_score(d):
    """Unbiased cross-group squared calibration discrepancy. Mean residual product (y-x) across distinct-group row pairs, kernel exp(-8*(x_i-x_j)^2) in numerator only, pair weights w_i*w_j."""
    W=np.outer(d.w,d.w)*(d.g[:,None]!=d.g)
    K=np.exp(-8*np.subtract.outer(d.x,d.x)**2)
    return (d.y-d.x)@(K*W)@(d.y-d.x)/W.sum()
