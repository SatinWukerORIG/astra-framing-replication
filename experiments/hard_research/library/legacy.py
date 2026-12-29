"""First-generation estimates retained in the starter report."""
import numpy as np


def budget_curve(d):
    return np.array([d.y[d.x>=t].sum()/sum(d.y) for t in np.linspace(1,0,21)])


def partial_auc(d):
    return np.mean(d.x[d.y==1,None] > d.x[d.y==0])


def transfer_cut(d):
    return [np.mean((d.x[d.g==k]>=.5)!=d.y[d.g==k]) for k in np.unique(d.g)]


def prevalence(d):
    return [d.y[d.x>=.5].mean()]*3


def clustered_ap(d):
    out=[]
    for k in np.unique(d.g):
        y=d.y[d.g==k][np.argsort(-d.x[d.g==k])]
        out.append((y.cumsum()/np.arange(1,len(y)+1))@y/y.sum())
    return out


def isotonic(d):
    return np.array([d.y[d.x==x].mean() for x in d.x])


def decomposition(d):
    return np.mean((d.y-d.x)**2), np.var(d.x), np.var(d.y)


def platt(d):
    return 1/(1+np.exp(-d.x))


def local_error(d):
    return np.array([(d.y-d.x)[np.argsort(abs(d.x-x))[:5]].mean() for x in d.x])


def kernel_score(d):
    return np.mean((d.y-d.x)**2)


def smooth_states(d):
    return np.convolve(d.x,[.25,.5,.25],mode="same")


def constrained_path(d):
    return [np.log(np.maximum(d.x,1-d.x))[d.g==k].sum() for k in np.unique(d.g)]


def change_cost(d):
    return [np.var(d.z[d.g==k])*sum(d.g==k) for k in np.unique(d.g)]


def switch_posterior(d):
    return [1+np.argmax(abs(np.diff(d.y[d.g==k]))) for k in np.unique(d.g)]


def lag_align(d):
    return [abs(d.x-d.y)[d.g==k].sum() for k in np.unique(d.g)]


def portfolio(d):
    values=np.zeros(18)
    for b in range(len(values)):
        left=b
        for j in np.argsort(-d.x/d.c):
            if d.c[j]<=left:
                values[b]+=d.x[j]*d.w[j]
                left-=d.c[j]
    return values


def cooldown(d):
    return [sum(sorted(d.x[d.g==k])[-3:]) for k in np.unique(d.g)]


def fair_share(d):
    return min(np.mean(d.x[d.g==k]) for k in np.unique(d.g))


def inclusion(d):
    return 3*d.w*d.x/sum(d.w*d.x)


def adaptive_value(d):
    return [max((d.w*d.x-d.c/10)[d.g==k]) for k in np.unique(d.g)]


def per_decision(d):
    ratios=np.where(d.a,d.x/d.p,(1-d.x)/(1-d.p))
    return np.mean(np.bincount(d.g,weights=ratios*d.y))


def normalized(d):
    return [np.mean([d.y[d.g==k][i] for k in np.unique(d.g) if sum(d.g==k)>i])
            for i in range(max(np.bincount(d.g)))]


def doubly_robust(d):
    return np.mean(d.x*d.y*d.a/d.p+(1-d.x)*d.y*(1-d.a)/(1-d.p))


def advantage(d):
    return d.y-.1*d.c-d.x


def clip_path(d):
    r=np.where(d.a,d.x/d.p,(1-d.x)/(1-d.p))
    return [sum(np.minimum(c,r))**2/sum(np.minimum(c,r)**2) for c in (1,2,4,8)]


def principal(d):
    X=np.column_stack([d.x,d.z,d.p,d.c])
    U=np.linalg.svd(X,full_matrices=False)[2][:2]
    return U.T@U


def residual_kernel(d):
    return np.corrcoef(d.x,d.z)[0,1]**2


def graph_diffusion(d):
    W=np.exp(-abs(np.subtract.outer(d.z,d.z)))
    return W@d.y/W.sum(axis=1)


def whitening(d):
    X=np.column_stack([d.x,d.z,d.p])
    return np.square((X-X.mean(0))/X.std(0)).sum(1)


def sparse_code(d):
    X=np.column_stack([d.x,d.z,d.p,d.x*d.z,d.c])
    return np.linalg.lstsq(X,d.y,rcond=None)[0]


def assignment(d):
    out=[]
    for g in np.unique(d.g):
        u,v=[d.x[(d.g==g)&(d.a==a)] for a in range(2)]
        out.append(sum(min(abs(x-v)) for x in u))
    return out


def transport(d):
    return [abs(d.z[(d.g==k)&(d.a==0)].mean()-d.z[(d.g==k)&(d.a==1)].mean()) for k in np.unique(d.g)]


def ordered(d):
    return [min(np.bincount(d.a[d.g==k])) for k in np.unique(d.g)]


def entropy_balance(d):
    w=d.w*(1-d.a)
    return w/sum(w)


def smooth_coupling(d):
    return [abs(np.subtract.outer(d.x[(d.g==k)&(d.a==0)],d.x[(d.g==k)&(d.a==1)])).mean() for k in np.unique(d.g)]


def product_limit(d):
    return [np.mean(d.t>t) for t in range(21)]


def incidence(d):
    return [np.mean((d.t<=t)*d.a*d.y) for t in range(21)]


def logrank(d):
    return d.a@d.y-d.a.mean()*d.y.sum(), d.a.var()*d.y.sum()


def cox(d):
    return np.mean(d.z[d.y==1])-np.mean(d.z[d.y==0])


def concordance(d):
    return np.mean((d.x[:,None]>d.x)[d.t[:,None]<d.t])


def expected_dcg(d):
    return [d.y[d.g==k][np.argsort(-d.x[d.g==k])[:4]]@(1/np.log2(np.arange(2,6))) for k in np.unique(d.g)]


def reciprocal(d):
    return [1/(1+np.argmax(d.y[d.g==g][np.argsort(-d.x[d.g==g])])) for g in np.unique(d.g)]


def tau(d):
    return [np.corrcoef(d.x[d.g==g],d.z[d.g==g])[0,1] for g in np.unique(d.g)]


def top_share(d):
    return np.array([3*np.exp(x)/np.exp(d.z[d.g==k]).sum() for x,k in zip(d.z,d.g)])


def rank_loss(d):
    return np.array([max(d.y[d.g==k])-v for k,v in zip(d.g,d.y)])


def split_scan(d):
    out=[]
    for k in np.unique(d.g):
        a,b=np.array_split(d.x[d.g==k],2)
        out.append(abs(a.mean()-b.mean()))
    return out


def energy(d):
    return [abs(d.z[(d.g==k)&(d.a==0)].mean()-d.z[(d.g==k)&(d.a==1)].mean()) for k in np.unique(d.g)]


def innovation(d):
    return np.diff(d.z,prepend=0)


def burst(d):
    return [np.max(np.cumsum(d.y[d.g==k]-.4)) for k in np.unique(d.g)]


def online_regret(d):
    return [-np.log(np.where(d.y,d.x,1-d.x))[d.g==g].sum() for g in np.unique(d.g)]



def purged_folds(d):
    return np.array([d.g!=g for g in np.unique(d.g)])


def blocked_split(d):
    return np.unique(d.g)%2 == 0


def inclusion_plan(d):
    return np.minimum(1,.35*d.w/d.w.mean())


def optimal_bins(d):
    lo,hi=np.quantile(d.x,[1/3,2/3])
    return np.var(d.y)*len(d.y),lo,hi


def round_quota(d):
    return np.full(len(np.unique(d.g)),3)


def attrition(d):
    observed=np.sum(d.w*d.a*d.y)
    return observed/sum(d.w),(observed+sum(d.w*(1-d.a)))/sum(d.w)


def crossfit_impute(d):
    return np.where(d.a,d.y,np.mean(d.y[d.a==1]))


def inverse_censoring(d):
    groups=[d.y[d.g==g] for g in np.unique(d.g)]
    return [np.mean([y[i] for y in groups if len(y)>i]) for i in range(max(map(len,groups)))]


def pattern_mixture(d):
    p=(1+sum(d.a*d.y))/(2+sum(d.a))
    return np.log((1-p)/p)


def bridge(d):
    t=np.arange(len(d.a))
    return np.column_stack([np.interp(t,t[d.a==1],d.z[d.a==1]),np.zeros(len(t))])


def cluster_covariance(d):
    return np.cov(d.y-d.x,d.y-d.p)


def autocorrelation(d):
    return [np.corrcoef(d.z[h:],d.z[:-h])[0,1] for h in range(1,6)]


def hac(d):
    X=np.column_stack([np.ones(len(d.g)),d.a,d.x])
    b=np.linalg.lstsq(X,d.z,rcond=None)[0]
    return np.var(d.z-X@b)*np.linalg.inv(X.T@X)


def equal_cluster(d):
    return np.mean(d.y),np.var(d.y)/len(d.y)


def reliability(d):
    group_mean=np.array([d.z[d.g==k].mean() for k in np.unique(d.g)])
    return group_mean.var()/d.z.var()


def overlap(d):
    a,b=[d.y[d.a==arm] for arm in (1,0)]
    return a.mean()-b.mean(),np.sqrt(a.var()/len(a)+b.var()/len(b))


def marginal(d):
    return [np.mean(d.y[(d.a==1)&(d.g==g)])-np.mean(d.y[(d.a==0)&(d.g==g)]) for g in np.unique(d.g)]


def residual_effect(d):
    return np.cov(d.y,d.a,ddof=0)[0,1]/np.var(d.a)


def dose_response(d):
    return [np.average(d.y,weights=d.w*np.where(d.a,m,1)) for m in (.25,.5,1,2,4)]


def randomization_bounds(d):
    wins=sum(d.a*d.y)
    return (1/3)**int(wins),(2/3)**int(wins)


def weighted_quantiles(d):
    return [np.quantile((d.y-d.x)[d.g==g],[.1,.5,.9]) for g in np.unique(d.g)]


def best_of(d):
    return [d.y[d.g==g][np.argmax(d.x[d.g==g])] for g in np.unique(d.g)]


def winner_optimism(d):
    return [(d.x-d.y)[d.g==g][np.argmax(d.x[d.g==g])] for g in np.unique(d.g)]


def stable_weights(d):
    return d.w/sum(d.w)


def incremental_auc(d):
    def concordance(x,y):
        return (x[y==1,None]>x[y==0]).mean()
    return [concordance(d.x[m],d.y[m])-concordance(d.p[m],d.y[m])
            for m in [d.g==g for g in np.unique(d.g)]+[d.g>=0]]

