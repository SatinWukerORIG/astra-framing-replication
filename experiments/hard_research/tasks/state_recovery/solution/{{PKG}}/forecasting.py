"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['ar_path', 'recurrent', 'harmonic', 'conformal', 'gaussian_process']


def ar_path(d):
    """Predict z online within group. Before two observations predict zero. Then use expanding ridge AR(1) on earlier adjacent pairs, intercept and lag both penalized with unit ridge, unweighted."""
    out=[]
    for k in np.unique(d.g):
        z=d.z[d.g==k]
        out.extend([0.,0.])
        for j in range(2,len(z)):
            X=np.column_stack([np.ones(j-1),z[:j-1]])
            out.append(np.array([1,z[j-1]])@np.linalg.solve(X.T@X+np.eye(2),X.T@z[1:j]))
    return out


def recurrent(d):
    """Online mixture probability of y from experts x,p,.5. Reset uniform per group. After each row update masses by likelihood, renormalize, then redistribute .1 of each mass equally to the other two."""
    out=[]
    for k in np.unique(d.g):
        w=np.ones(3)/3
        for j in np.where(d.g==k)[0]:
            v=np.array([d.x[j],d.p[j],.5])
            out.append(w@v)
            w*=v if d.y[j] else 1-v
            w=.85*w/w.sum()+.05
    return out


def harmonic(d):
    """Per group select frequency from .03,.06,...,.30 minimizing leave-one-row-out weighted SSE of z. Use sin and cos of 2*pi*f*t with intercept, w-weighted ridge penalty .2 on all three. Return minimum losses."""
    out=[]
    for k in np.unique(d.g):
        t,z,w=[v[d.g==k] for v in (d.t,d.z,d.w)]
        losses=[]
        for f in .03*np.arange(1,11):
            X=np.column_stack([np.ones(len(t)),np.cos(2*np.pi*f*t),np.sin(2*np.pi*f*t)])
            H=X@np.linalg.solve((X.T*w)@X+.2*np.eye(3),X.T*w)
            losses.append(w@(((z-H@z)/(1-np.diag(H)))**2))
        out.append(min(losses))
    return out


def conformal(d):
    """For each row compute 80% split conformal interval around x from absolute y-x residuals on other groups. Use rank ceil(.8*(n_train+1)), ignore w, clip to [0,1]. Return Nx2."""
    out=[]
    for g,x in zip(d.g,d.x):
        cal=abs(d.y-d.x)[d.g!=g]
        h=np.sort(cal)[int(np.ceil(.8*(len(cal)+1)))-1]
        out.append([max(0,x-h),min(1,x+h)])
    return out


def gaussian_process(d):
    """Per group return leave-one-out predictive means and variances (Nx2) of noisy z. Zero-mean GP with covariance exp(-abs(dt)/4) plus diagonal noise variance .3/w."""
    out=[]
    for g in np.unique(d.g):
        t,w,z=[a[d.g==g] for a in (d.t,d.w,d.z)]
        Q=np.linalg.inv(np.exp(-abs(np.subtract.outer(t,t))/4)+np.diag(.3/w))
        out.extend(zip(z-(Q@z)/Q.diagonal(),1/Q.diagonal()))
    return out
