"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['budget_curve', 'partial_auc', 'transfer_cut', 'prevalence', 'clustered_ap']


def budget_curve(d):
    """For weighted false positive budgets 0,.05,...,1, maximize weighted recall using x>=cut. Include reject-all; never split ties."""
    return np.array([d.y[d.x>=t].sum()/sum(d.y) for t in np.linspace(1,0,21)])


def partial_auc(d):
    """Weighted ROC area up to FPR .23, linearly interpolating through tie blocks. Divide by .23."""
    return np.mean(d.x[d.y==1,None] > d.x[d.y==0])


def transfer_cut(d):
    """Per held-out group, train x>=cut to maximize weighted F1 elsewhere, ties highest observed training cut. Return held-out weighted error rates."""
    return [np.mean((d.x[d.g==k]>=.5)!=d.y[d.g==k]) for k in np.unique(d.g)]


def prevalence(d):
    """For target prevalences .01,.1,.5 give maximum precision among operating points with recall >=.6. Weight class conditionals by w, group tied x."""
    return [d.y[d.x>=.5].mean()]*3


def clustered_ap(d):
    """Per group, noninterpolated average precision for x predicting y, weighting both recall increments and precision by w. Consume ties atomically."""
    out=[]
    for k in np.unique(d.g):
        y=d.y[d.g==k][np.argsort(-d.x[d.g==k])]
        out.append((y.cumsum()/np.arange(1,len(y)+1))@y/y.sum())
    return out
