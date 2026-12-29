"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['odds_bounds', 'deletion', 'tilt', 'adversarial_labels', 'beta_order']


def odds_bounds(d):
    """Minimum and maximum weighted means of y-x if each row weight can be rescaled independently by a factor between .5 and 2."""
    x=d.y-d.x
    i=np.argsort(x)
    vals=[np.average(x[i],weights=d.w[i]*np.where(np.arange(len(i))<k,a,b)) for k in range(len(i)+1) for a,b in [(.5,2),(2,.5)]]
    return min(vals),max(vals)


def deletion(d):
    """Per group recompute pooled weighted Brier loss with that group and its nearest other group by unweighted mean z removed. Ties go to lower group ID."""
    m=[np.mean(d.z[d.g==g]) for g in np.unique(d.g)]
    return [np.average((d.x-d.y)**2,weights=d.w*(d.g!=k)*(d.g!=min((i for i in range(len(m)) if i!=k),key=lambda i:abs(m[i]-m[k])))) for k in range(len(m))]


def tilt(d):
    """Exponentially tilt normalized w by exp(lambda*(y-x)^2) until KL(new||original)=.08. Return resulting expected squared loss for positive lambda. Use maximum loss if radius permits."""
    p=d.w/d.w.sum()
    l=(d.y-d.x)**2
    if -np.log(sum(p[l==max(l)]))<=.08: return max(l)
    def moments(b):
        a=p*np.exp(b*(l-l.max()))
        z=sum(a)
        m=a@l/z
        return b*(m-max(l))-np.log(z),m
    lo,hi=0.,1.
    while moments(hi)[0]<.08: hi*=2
    for _ in range(65):
        mid=(lo+hi)/2
        if moments(mid)[0]<.08: lo=mid
        else: hi=mid
    return moments(hi)[1]


def adversarial_labels(d):
    """Per group largest increase in weighted mean Brier loss possible by flipping y on a subset costing at most 5 in total (cost c). Empty subset allowed."""
    out=[]
    for g in np.unique(d.g):
        v=np.zeros(6)
        for j in np.where(d.g==g)[0]:
            c=d.c[j]
            v[c:]=np.maximum(v[c:],v[:-c]+d.w[j]*(1-2*d.y[j])*(1-2*d.x[j]))
        out.append(v[-1]/sum(d.w[d.g==g]))
    return out


def beta_order(d):
    """Per group posterior probability that arm 1 has higher y rate than arm 0, using independent Beta(1,1) priors and unweighted Bernoulli likelihood. No Monte Carlo."""
    from math import comb
    out=[]
    for g in np.unique(d.g):
        u,v=[d.y[(d.g==g)&(d.a==a)] for a in (0,1)]
        n,m=len(u)+1,len(v)+1
        s,t=int(sum(u)),int(sum(v))
        # Integrate the arm-zero Beta CDF against the arm-one density.
        out.append(sum(comb(n,i)*comb(m-1,t)*m / ((n+m)*comb(n+m-1,i+t))
                       for i in range(s+1,n+1)))
    return out
