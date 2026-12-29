"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['budget_curve', 'partial_auc', 'transfer_cut', 'prevalence', 'clustered_ap']


def budget_curve(d):
    """For weighted false positive budgets 0,.05,...,1, maximize weighted recall using x>=cut. Include reject-all; never split ties."""
    neg, pos = d.w*(1-d.y), d.w*d.y
    mask = d.x[None,:] >= np.r_[np.inf,np.unique(d.x)][:,None]
    return [max((mask@pos)[mask@neg <= b*neg.sum()+1e-10])/pos.sum() for b in np.linspace(0,1,21)]


def partial_auc(d):
    """Weighted ROC area up to FPR .23, linearly interpolating through tie blocks. Divide by .23."""
    s = d.x[None,:] >= np.unique(d.x)[::-1,None]
    fp, tp = d.w*(1-d.y), d.w*d.y
    x,y = np.r_[0,s@fp/fp.sum()], np.r_[0,s@tp/tp.sum()]
    i = np.searchsorted(x,.23)
    return np.trapezoid(np.r_[y[:i],np.interp(.23,x,y)], np.r_[x[:i],.23])/.23


def transfer_cut(d):
    """Per held-out group, train x>=cut to maximize weighted F1 elsewhere, ties highest observed training cut. Return held-out weighted error rates."""
    out = []
    for k in np.unique(d.g):
        train = d.g!=k
        def key(c):
            a = (d.x>=c)*d.w*train
            return (2*(a@d.y)/(a.sum()+d.w@(train*d.y)), c)
        cut = max(d.x[train],key=key)
        out.append(np.average(((d.x>=cut)!=d.y)[~train],weights=d.w[~train]))
    return out


def prevalence(d):
    """For target prevalences .01,.1,.5 give maximum precision among operating points with recall >=.6. Weight class conditionals by w, group tied x."""
    s = d.x[None,:]>=np.unique(d.x)[:,None]
    fp,tp=d.w*(1-d.y),d.w*d.y
    f,r=s@fp/fp.sum(),s@tp/tp.sum()
    return [max((p*r/(p*r+(1-p)*f))[r>=.6]) for p in (.01,.1,.5)]


def clustered_ap(d):
    """Per group, noninterpolated average precision for x predicting y, weighting both recall increments and precision by w. Consume ties atomically."""
    out=[]
    for k in np.unique(d.g):
        hit=(d.x>=np.unique(d.x[d.g==k])[::-1,None])*(d.g==k)
        tp=hit@(d.w*d.y)
        out.append(np.diff(np.r_[0,tp])@(tp/(hit@d.w))/tp[-1])
    return out
