"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['split_scan', 'energy', 'innovation', 'burst', 'online_regret']


def split_scan(d):
    """Per group max weighted KS distance in x between prefix and suffix over cuts leaving >=2 observations on both sides. Maximize over distinct observed x."""
    out=[]
    for k in np.unique(d.g):
        w,x=d.w[d.g==k],d.x[d.g==k]
        F=x[:,None]<=x
        out.append(max(np.max(abs(np.average(F[:i],0,w[:i])-np.average(F[i:],0,w[i:]))) for i in range(2,len(w)-1)))
    return out


def energy(d):
    """Per group energy distance V statistic comparing arms in [x,z]. Twice cross-arm expected Euclidean distance minus both within-arm expectations. Sample with replacement according to normalized w."""
    out=[]
    for k in np.unique(d.g):
        m=d.g==k
        D=np.hypot(np.subtract.outer(d.x[m],d.x[m]),np.subtract.outer(d.z[m],d.z[m]))
        u=d.w[m]*d.a[m]
        v=d.w[m]-u
        diff=u/u.sum()-v/v.sum()
        out.append(-diff@D@diff)
    return out


def innovation(d):
    """Per-row standardized Kalman innovations for z. Per-group initial state N(0,1) at t=0, random walk variance .2 per elapsed unit, measurement variance 1/w."""
    out=[]
    for k in np.unique(d.g):
        b,s,t=0.,1.,0
        for i in np.where(d.g==k)[0]:
            s+=.2*(d.t[i]-t)
            t=d.t[i]
            v=s+1/d.w[i]
            out.append((d.z[i]-b)/np.sqrt(v))
            b+=s/v*(d.z[i]-b)
            s*=1-s/v
    return out


def burst(d):
    """Per group maximize twice binomial log likelihood ratio for elevated Bernoulli event rate in a contiguous window of length >=2. Null .4 vs window MLE >=.4. Use y, ignore weights."""
    out=[]
    for k in np.unique(d.g):
        y=d.y[d.g==k]
        best=0.
        for i in range(len(y)):
            for j in range(i+2,len(y)+1):
                p=max(.4,np.mean(y[i:j]))
                best=max(best,2*(j-i)*(p*np.log(p/.4)+((1-p)*np.log((1-p)/.6) if p<1 else 0)))
        out.append(best)
    return out


def online_regret(d):
    """Per group cumulative prequential log loss minus best fixed Bernoulli log loss in hindsight. Predictor uses all suffix lengths 0..3 of past y with equal initial mass, uniform Beta(1,1) smoothing per context, Bayesian model averaging. Short histories use whole available suffix."""
    out=[]
    for k in np.unique(d.g):
        y=d.y[d.g==k]
        evidence=[]
        for n in range(4):
            counts={}
            mass=1.
            for i,b in enumerate(y):
                key=tuple(y[max(0,i-n):i])
                f=counts.setdefault(key,[1,1])
                mass*=f[int(b)]/sum(f)
                f[int(b)]+=1
            evidence.append(mass)
        out.append(-np.log(np.mean(evidence))+np.log(np.where(y,np.mean(y),1-np.mean(y))).sum())
    return out
