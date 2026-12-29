"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['expected_dcg', 'reciprocal', 'tau', 'top_share', 'rank_loss']


def expected_dcg(d):
    """Per group expected DCG@4 for descending x with uniformly permuted ties, gain w*y, discount 1/log2(1+one-based rank)."""
    return [sum(np.mean((d.w*d.y)[(d.g==g)&(d.x==s)])/np.log2(i+2) for i,s in enumerate(sorted(d.x[d.g==g],reverse=True)[:4])) for g in np.unique(d.g)]


def reciprocal(d):
    """Per group expected reciprocal rank of first y=1 under descending x and uniformly permuted ties."""
    from math import comb
    out=[]
    for g in np.unique(d.g):
        m=d.g==g
        best=max(d.x[m&(d.y==1)])
        n=int(sum(m&(d.x==best)))
        k=int(sum(d.y[m&(d.x==best)]))
        r=sum(m&(d.x>best))
        out.append(sum(comb(n-i,k-1)/comb(n,k)/(r+i) for i in range(1,n-k+2)))
    return out


def tau(d):
    """Per group Kendall tau-b for x and z, weighting each unordered pair by w_i*w_j, returning zero for undefined correlation."""
    out=[]
    for g in np.unique(d.g):
        w=d.w*(d.g==g)
        M=np.outer(w,w)
        a,b=[np.sign(np.subtract.outer(v,v)) for v in (d.x,d.z)]
        den=np.sqrt((M*abs(a)).sum()*(M*abs(b)).sum())
        out.append((M*a*b).sum()/den if den else 0)
    return out


def top_share(d):
    """Per row probability of appearing among first three ordered draws without replacement with sequential selection proportional to w*exp(z) within each group."""
    out=np.zeros(len(d.g))
    def draw(i,m,r):
        if not r: return
        p=d.w[i]*np.exp(d.z[i])
        for j,q in zip(i,p/p.sum()):
            out[j]+=m*q
            draw(i[i!=j],m*q,r-1)
    for g in np.unique(d.g): draw(np.where(d.g==g)[0],1.,3)
    return out


def rank_loss(d):
    """For each row compute change in its group's DCG@5 when it swaps positions with the top-ranked row from the other arm. Sort by descending x then time ascending. Return new minus old, gain y*w, log2(rank+1) denominator."""
    out=np.zeros(len(d.g))
    for g in np.unique(d.g):
        i=np.where(d.g==g)[0]
        i=i[np.argsort(-d.x[i],kind='stable')]
        discount=(np.arange(len(i))<5)/np.log2(2+np.arange(len(i)))
        for j,r in enumerate(i):
            k=np.where(d.a[i]!=d.a[r])[0][0]
            out[r]=(d.w[i[k]]*d.y[i[k]]-d.w[r]*d.y[r])*(discount[j]-discount[k])
    return out
