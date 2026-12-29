"""Numerical contracts grouped by scientific method. Extracted by build.py."""
import numpy as np


class detection:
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


class calibration:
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


class sequence:
    def smooth_states(d):
        """Per group two-state HMM, prior (.8,.2), transition rows (.9,.1),(.3,.7), emission likelihoods (1-x,x). Return smoothed state-1 probabilities using all observations."""
        out=np.zeros_like(d.x)
        T=np.array([[.9,.1],[.3,.7]])
        for k in np.unique(d.g):
            i=np.where(d.g==k)[0]
            E=np.column_stack([1-d.x[i],d.x[i]])
            a=np.array([.8,.2])
            for j,e in zip(i,E):
                a=a*e
                out[j]=a[1]/a.sum()
                a=a@T
            b=np.ones(2)
            for j,e in zip(i[::-1],E[::-1]):
                out[j]=out[j]*b[1]/(np.array([1-out[j],out[j]])@b)
                b=T@(e*b)
        return out

    def constrained_path(d):
        """Maximum per-group sum of log(x) at ones and log(1-x) at zeros for binary paths with no isolated one (including endpoints), charging .4 per switch. Return scores."""
        out=[]
        for k in np.unique(d.g):
            z,u,v=0,-np.inf,-np.inf
            for x in d.x[d.g==k]:
                z,u,v=max(z,v-.4)+np.log1p(-x),z-.4+np.log(x) if np.isfinite(u) or np.isfinite(v) else np.log(x),max(u,v)+np.log(x)
            out.append(max(z,v))
        return out

    def change_cost(d):
        """Minimum sum of within-segment weighted SSE of z plus .7 per cut in each group. Contiguous segments need at least two rows. Return costs."""
        out=[]
        for k in np.unique(d.g):
            z,w=d.z[d.g==k],d.w[d.g==k]
            cost=[-.7,np.inf]
            for j in range(2,len(z)+1):
                cost.append(min(cost[i]+.7+np.average((z[i:j]-np.average(z[i:j],weights=w[i:j]))**2,weights=w[i:j])*w[i:j].sum() for i in range(j-1)))
            out.append(cost[-1])
        return out

    def switch_posterior(d):
        """Per group return posterior expected split index (left size). Uniform prior over internal cuts, independent Bernoulli y rates with Beta(1,1) priors on each side, unweighted."""
        from math import comb
        def evidence(y):
            return 1/((len(y)+1)*comb(len(y),int(sum(y))))
        result=[]
        for k in np.unique(d.g):
            y=d.y[d.g==k]
            cuts=range(1,len(y))
            result.append(np.average(list(cuts),weights=[evidence(y[:i])*evidence(y[i:]) for i in cuts]))
        return result

    def lag_align(d):
        """Per group minimum dynamic time warping cost aligning x with y. Absolute local loss, .15 extra per horizontal/vertical move, window |i-j|<=2, include both endpoints."""
        result=[]
        for k in np.unique(d.g):
            x,y=d.x[d.g==k],d.y[d.g==k]
            C=np.full((len(x)+1,)*2,np.inf)
            C[0,0]=0
            for i,u in enumerate(x,1):
                for j,v in enumerate(y,1):
                    if abs(i-j)<=2:
                        C[i,j]=abs(u-v)+min(C[i-1,j-1],.15+C[i-1,j],.15+C[i,j-1])
            result.append(C[-1,-1])
        return result

class allocation:
    def portfolio(d):
        """Maximize sum w*x with total integer cost c <=17 and at most one selection per group. Return optimal values for all budgets from 0 to 17."""
        table=np.zeros(18)
        for k in np.unique(d.g):
            nxt=table.copy()
            for i in np.where(d.g==k)[0]:
                c=d.c[i]
                nxt[c:]=np.maximum(nxt[c:],table[:-c]+d.w[i]*d.x[i])
            table=nxt
        return table

    def cooldown(d):
        """Per group maximize total w*x by selecting at most 3 rows, with at least 5 time units between selections. Return values."""
        out=[]
        for k in np.unique(d.g):
            i=np.where(d.g==k)[0]
            v=np.zeros((len(i)+1,4))
            for j,r in enumerate(i,1):
                prev=np.searchsorted(d.t[i],d.t[r]-5,side='right')
                v[j,1:]=np.maximum(v[j-1,1:],v[prev,:-1]+d.w[r]*d.x[r])
            out.append(v[-1,-1])
        return out

    def fair_share(d):
        """Maximize minimum group benefit with total cost <=22. Per group choose one prefix (possibly empty), benefit = selected sum w*x over full group sum w. Return optimum."""
        values=[0.]
        options=[]
        for k in np.unique(d.g):
            w=d.w[d.g==k]
            b=np.r_[0,(w*d.x[d.g==k]).cumsum()/w.sum()]
            options.append((np.r_[0,d.c[d.g==k].cumsum()],b))
            values.extend(b)
        return max(q for q in values if sum(min(cost[b>=q],default=100) for cost,b in options)<=22)

    def inclusion(d):
        """Draw exactly 3 rows without replacement, subset mass proportional to product of w*x. Return marginal inclusion probabilities by row."""
        r=d.w*d.x
        s=r.sum()-r
        p=r*(s*s-(r@r-r*r))/2
        return 3*p/p.sum()

    def adaptive_value(d):
        """Per group scan in time order. Pay c/10 to try a row with success probability x and terminal reward w; failure continues. May skip freely and make at most two tries. Optimal expected net value."""
        out=[]
        for k in np.unique(d.g):
            v=np.zeros(3)
            for i in np.where(d.g==k)[0][::-1]:
                v[1:]=np.maximum(v[1:],d.x[i]*d.w[i]-d.c[i]/10+(1-d.x[i])*v[:-1])
            out.append(v[-1])
        return out


class logged_policy:
    def per_decision(d):
        """Mean across groups of discounted y returns (gamma .91) with cumulative importance ratios for observed binary actions a under target x versus logging p. No clipping."""
        r=np.where(d.a,d.x/d.p,(1-d.x)/(1-d.p))
        return np.mean([np.cumprod(r[d.g==k])@(d.y[d.g==k]*.91**np.arange(sum(d.g==k))) for k in np.unique(d.g)])

    def normalized(d):
        """Self-normalized importance estimate of y by within-group position. Use cumulative observed-action likelihood ratios (target x, logging p), normalize among groups still present at each position."""
        r=np.where(d.a,d.x/d.p,(1-d.x)/(1-d.p))
        v=[np.cumprod(r[d.g==k]) for k in np.unique(d.g)]
        return [np.average([d.y[d.g==k][i] for k in range(len(v)) if len(v[k])>i],weights=[u[i] for u in v if len(u)>i]) for i in range(max(map(len,v)))]

    def doubly_robust(d):
        """Held-group-out contextual bandit value for target x. Fit per-arm weighted ridge predictions of y from [1,z] (unit L2 penalty both). Average target mixture plus observed residual times x/p or (1-x)/(1-p) by w."""
        X=np.stack([np.ones(len(d.x)),d.z],1)
        dr=np.zeros_like(d.x)
        for k in np.unique(d.g):
            for arm in (0,1):
                w=d.w*(d.a==arm)*(d.g!=k)
                pred=X@np.linalg.solve((X.T*w)@X+np.eye(2),X.T@(w*d.y))
                dr+=(d.g==k)*(d.x if arm else 1-d.x)*(pred+(d.a==arm)*(d.y-pred)/(d.p if arm else 1-d.p))
        return np.average(dr,weights=d.w)

    def advantage(d):
        """Backward generalized advantage per row with gamma=.95, lambda=.8, value x and reward y-.1*c. Discount by gamma**elapsed time, one lambda per transition; group ends terminal."""
        adv=np.zeros_like(d.x)
        for i in reversed(range(len(adv))):
            adv[i]=d.y[i]-.1*d.c[i]-d.x[i]
            if i+1<len(adv) and d.g[i+1]==d.g[i]:
                adv[i]+=.95**(d.t[i+1]-d.t[i])*(d.x[i+1]+.8*adv[i+1])
        return adv

    def clip_path(d):
        """For caps 1,2,4,8 return effective sample size of full-group likelihood ratios. Clip each observed-action x versus p ratio before taking the product, then use Kish ESS across groups."""
        r=np.where(d.a,d.x/d.p,(1-d.x)/(1-d.p))
        def ess(v):
            return sum(v)**2/sum(a*a for a in v)
        return [ess([np.minimum(c,r[d.g==k]).prod() for k in np.unique(d.g)]) for c in (1,2,4,8)]


class geometry:
    def principal(d):
        """Weighted PCA of centered [x,z,p,c]. Return projection matrix onto first two components (no standardization)."""
        X=np.column_stack([d.x,d.z,d.p,d.c])
        X-=np.average(X,axis=0,weights=d.w)
        U=np.linalg.eigh((X.T*d.w)@X)[1][:,-2:]
        return U@U.T

    def residual_kernel(d):
        """Compute centered kernel alignment of linear [x,p] and RBF exp(-(z_i-z_j)^2/2). Double-center each Gram matrix by unweighted means and return Frobenius cosine."""
        X=np.column_stack([d.x,d.p])
        H=np.eye(len(X))-1/len(X)
        A=H@(X@X.T)@H
        B=H@np.exp(-.5*np.subtract.outer(d.z,d.z)**2)@H
        return np.sum(A*B)/(np.linalg.norm(A)*np.linalg.norm(B))

    def graph_diffusion(d):
        """Row-normalize exp(-abs(z_i-z_j)-abs(x_i-x_j)) between distinct groups only. Return fixed point v=.2*y+.8*P@v."""
        W=np.exp(-abs(np.subtract.outer(d.z,d.z))-abs(np.subtract.outer(d.x,d.x)))*(d.g[:,None]!=d.g)
        return np.linalg.solve(np.eye(len(W))-.8*W/W.sum(1,keepdims=True),.2*d.y)

    def whitening(d):
        """Out-of-group squared Mahalanobis distances on [x,z,p]. Use training weighted mean and population covariance plus .02 I per held-out group."""
        X=np.column_stack([d.x,d.z,d.p])
        out=np.zeros(len(X))
        for k in np.unique(d.g):
            w=d.w*(d.g!=k)
            A=X-np.average(X,axis=0,weights=w)
            S=(A.T*w)@A/w.sum()+.02*np.eye(3)
            out[d.g==k]=np.sum((A@np.linalg.inv(S))*A,axis=1)[d.g==k]
        return out

    def sparse_code(d):
        """Solve .5*sum(w*(y-Xb)^2)+.35*sum(abs(b)) with columns [x,z,p,x*z,c]. Return coefficients, no intercept or scaling."""
        X=np.column_stack([d.x,d.z,d.p,d.x*d.z,d.c])
        b=np.zeros(5)
        for _ in range(10000):
            old=b.copy()
            for j,u in enumerate(X.T):
                a=(u*d.w)@(d.y-X@b+b[j]*u)
                b[j]=np.sign(a)*max(0,abs(a)-.35)/(u*d.w@u)
            if np.max(abs(b-old))<1e-12: break
        return b

class matching:
    def assignment(d):
        """Per group min total abs(x difference)+.2*abs(z difference) for injectively pairing every minority-arm row to the other arm, no ordering constraint."""
        from itertools import permutations
        out=[]
        for g in np.unique(d.g):
            u,v=sorted([np.where((d.a==a)&(d.g==g))[0] for a in range(2)],key=len)
            D=abs(d.x[u,None]-d.x[v])+.2*abs(d.z[u,None]-d.z[v])
            out.append(min(sum(D[i,j] for i,j in enumerate(s)) for s in permutations(range(len(v)),len(u))))
        return out

    def transport(d):
        """Per group exact one-dimensional Wasserstein-1 distance between arm distributions of z, normalizing w separately per arm."""
        out=[]
        for g in np.unique(d.g):
            i=np.where(d.g==g)[0]
            i=i[np.argsort(d.z[i])]
            s=d.w[i]*d.a[i]
            r=d.w[i]-s
            out.append(abs(np.cumsum(s/s.sum()-r/r.sum())[:-1])@np.diff(d.z[i]))
        return out

    def ordered(d):
        """Per group largest number of noncrossing pairs between arm subsequences in time order, no reuse. Match only when abs(x difference)<=.21 and time difference <=6."""
        out=[]
        for g in np.unique(d.g):
            u,v=[np.where((d.g==g)&(d.a==a))[0] for a in (0,1)]
            A=np.zeros((len(u)+1,len(v)+1))
            for i,r in enumerate(u,1):
                for j,s in enumerate(v,1):
                    A[i,j]=max(A[i-1,j],A[i,j-1],A[i-1,j-1]+int(abs(d.x[r]-d.x[s])<=.21 and abs(d.t[r]-d.t[s])<=6))
            out.append(A[-1,-1])
        return out

    def entropy_balance(d):
        """Return adjusted control weights minimizing KL to normalized control w, with unit sum and mean z equal to treated weighted mean clipped to inner 80% of control range. Zero on treated."""
        z=d.z[d.a==0]
        t=np.clip(np.average(d.z,weights=d.w*d.a),min(z)+.1*np.ptp(z),max(z)-.1*np.ptp(z))
        lo,hi=-100,100
        for _ in range(80):
            mid=(lo+hi)/2
            w=d.w*(1-d.a)*np.exp(mid*d.z)
            if np.average(d.z,weights=w)<t: lo=mid
            else: hi=mid
        return w/w.sum()

    def smooth_coupling(d):
        """Per group expected absolute x distance under entropy-regularized transport between arms. Sinkhorn kernel exp(-abs(dx)/.3); margins proportional to w within each arm."""
        out=[]
        for g in np.unique(d.g):
            i,j=[np.where((d.g==g)&(d.a==a))[0] for a in (0,1)]
            D=abs(d.x[i,None]-d.x[j])
            K=np.exp(-D/.3)
            v=np.ones(len(j))
            for _ in range(150):
                u=(d.w[i]/sum(d.w[i]))/(K@v)
                v=(d.w[j]/sum(d.w[j]))/(K.T@u)
            out.append(u@(D*K)@v)
        return out


class survival:
    def product_limit(d):
        """Weighted Kaplan-Meier survival at every integer time 0 through 20. Treat each row as a subject exiting at t, y=1 event. Events precede tied censoring."""
        f=[1-d.w@((d.t==t)*d.y)/max(1,d.w@(d.t>=t)) for t in range(21)]
        return np.cumprod(f)

    def incidence(d):
        """Aalen-Johansen cumulative incidence of cause a=1 at integer times 0..20. Rows exit at t, y=0 censored, risk set includes tied exits. Weight by w."""
        s=1.
        out=[0.]
        for t in range(1,21):
            hazard=d.w*d.y*(d.t==t)/max(1,d.w@(d.t>=t))
            out.append(out[-1]+s*(hazard@d.a))
            s*=1-hazard.sum()
        return out

    def logrank(d):
        """Stratify by g. Sum unweighted logrank observed-minus-expected events for arm 1 and its hypergeometric variance across strata and event times. Exit time t, event y, tied exits in risk set. Return both sums."""
        o=v=0
        for g,t in set(zip(d.g,d.t)):
            r=(d.g==g)&(d.t>=t)
            e=r*(d.t==t)*d.y
            n=r.sum()
            p=d.a@r/n
            o+=d.a@e-p*e.sum()
            if n>1: v+=p*(1-p)*e.sum()*(n-e.sum())/(n-1)
        return o,v

    def cox(d):
        """Return one-covariate Cox coefficient for z, exit t and event y, using unweighted Breslow partial log likelihood minus b^2/2 (all rows pooled)."""
        lo,hi=-100,100
        for _ in range(70):
            b=(lo+hi)/2
            score=-b
            for t in np.unique(d.t):
                e=d.y*(d.t==t)
                score+=e@d.z-e.sum()*np.average(d.z,weights=(d.t>=t)*np.exp(d.z*b))
            if score>0: lo=b
            else: hi=b
        return b

    def concordance(d):
        """Weighted Harrell concordance of x (larger predicts earlier event y=1 at t). Include only strict time pairs in different groups. Half credit for tied x, product weights."""
        M=np.outer(d.y*d.w,d.w)*(d.t[:,None]<d.t)*(d.g[:,None]!=d.g)
        return (M*(1+np.sign(np.subtract.outer(d.x,d.x)))).sum()/(2*M.sum())


class ranking:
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

class drift:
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


class regression:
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


class inference:
    def paired_randomization(d):
        """Exact two-sided sign-flip p-value for mean of within-group arm differences of weighted y means. Include ties within 1e-10."""
        from itertools import product
        delta=[]
        for k in np.unique(d.g):
            u,v=[np.average(d.y,weights=d.w*(d.a==a)*(d.g==k)) for a in (0,1)]
            delta.append(v-u)
        return np.mean([abs(np.dot(s,delta))>=abs(sum(delta))-1e-10 for s in product([-1,1],repeat=len(delta))])

    def jackknife(d):
        """Weighted pooled RMSE of x against y. Return delete-one-group jackknife bias-corrected estimate then jackknife standard error using equal replicate weights."""
        def f(w):
            return np.sqrt(np.average((d.x-d.y)**2,weights=w))
        v=np.array([f(d.w*(d.g!=k)) for k in np.unique(d.g)])
        return len(v)*f(d.w)-(len(v)-1)*v.mean(),np.sqrt(len(v)-1)*v.std()

    def percentile(d):
        """Group bootstrap of pooled w-weighted x minus y mean. Draw a (400,G) table via numpy default_rng(17).integers(0,G,size=(400,G)), retain multiplicity, return linear .025,.5,.975 quantiles."""
        G=len(np.unique(d.g))
        ids=np.random.default_rng(17).integers(0,G,size=(400,G))
        v=np.bincount(d.g,weights=d.w*(d.x-d.y))[ids].sum(1)/np.bincount(d.g,weights=d.w)[ids].sum(1)
        return np.quantile(v,[.025,.5,.975])

    def exact_fdr(d):
        """Per group one-sided exact Fisher p-value of enrichment of y=1 in arm 1 (unweighted). Return Benjamini-Hochberg adjusted p-values in group order."""
        from math import comb
        p=[]
        for k in np.unique(d.g):
            a,y=d.a[d.g==k],d.y[d.g==k]
            n,m,r,h=map(int,[len(a),sum(a),sum(y),a@y])
            p.append(sum(comb(r,j)*comb(n-r,m-j) for j in range(h,min(m,r)+1))/comb(n,m))
        idx=np.argsort(p)
        q=np.minimum.accumulate((np.sort(p)*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
        return q[np.argsort(idx)]

    def simultaneous(d):
        """Per group unweighted observed y count. Convolve independent Bernoulli(x) PMFs within groups, return probability that maximum count across independent groups is at least the largest observed count."""
        tail=int(max(np.bincount(d.g,weights=d.y)))
        less=1.
        for k in np.unique(d.g):
            pmf=[1.]
            for x in d.x[d.g==k]:
                pmf=np.convolve(pmf,[1-x,x])
            less*=sum(pmf[:tail])
        return 1-less

class forecasting:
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


class sensitivity:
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


class smoothing:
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

class sampling_design:
    def purged_folds(d):
        """Return a G x N binary training mask. Hold out each group g, purging any other-group row within 1 time unit AND .11 score of some held-out row; also embargo the two units immediately after that group's final time."""
        masks=[]
        for g in np.unique(d.g):
            i=d.g==g
            near=(abs(d.t[:,None]-d.t[i])<=1)&(abs(d.x[:,None]-d.x[i])<=.11)
            lag=d.t-max(d.t[i])
            masks.append(~i&~near.any(1)&~((lag>0)&(lag<=2)))
        return masks

    def blocked_split(d):
        """Assign whole groups to two folds. Return membership of fold one (group 0 always in it) minimizing squared differences of total w in each (a,y) cell, then difference in row counts in absolute value, then lexicographically smallest membership. Neither fold empty."""
        from itertools import product
        counts=np.array([np.bincount(2*d.a[d.g==g]+d.y[d.g==g],weights=d.w[d.g==g],minlength=4) for g in np.unique(d.g)])
        sizes=np.bincount(d.g)
        def score(bits):
            sign=2*np.array(bits)-1
            return sum((sign@counts)**2),abs(sign@sizes),bits
        return min(((1,)+b for b in product((0,1),repeat=len(sizes)-1) if not all(b)),key=score)

    def inclusion_plan(d):
        """Per-row first-order inclusion probabilities for fixed expected cost .35*sum(c), proportional to w*sqrt(x*(1-x)/c) with saturation at 1. Reallocate residual budget."""
        v=d.w*np.sqrt(d.x*(1-d.x)/d.c)
        l,h=0,1/min(v)
        for _ in range(60):
            m=(l+h)/2
            if d.c@np.minimum(1,m*v)<.35*sum(d.c): l=m
            else: h=m
        return np.minimum(1,h*v)

    def optimal_bins(d):
        """Partition sorted distinct x into three nonempty contiguous strata minimizing total weighted within-stratum y SSE, no split ties. Return minimum SSE then largest x in first and second strata, lexicographically lowest cuts on ties within 1e-9."""
        vals=[]
        for l in np.unique(d.x)[:-2]:
            for h in np.unique(d.x)[1:-1]:
                if h<=l: continue
                s=0.
                for mask in (d.x<=l,(d.x>l)&(d.x<=h),d.x>h):
                    w=d.w*mask
                    p=w@d.y/w.sum()
                    s+=p*(1-p)*sum(w)
                vals.append((s,l,h))
        best=min(vals)[0]
        return min((v for v in vals if v[0]<best+1e-9),key=lambda v:v[1:])

    def round_quota(d):
        """Select 3G observations across groups by integer allocation. At least one and at most group size per group. Minimize sum_g (total w in g)^2 * (unweighted population variance of z in g) / n_selected_g. Return group counts; resolve equal marginal gains by lower ID."""
        a=np.array([sum(d.w[d.g==k])**2*np.var(d.z[d.g==k]) for k in np.unique(d.g)])
        n=np.ones(len(a))
        for _ in range(2*len(a)):
            n[np.argmax(np.where(n<np.bincount(d.g),a/(n*(n+1)),-1))]+=1
        return n


class missingness:
    def attrition(d):
        """Assume y observed only in arm one. Calculate pooled sharp lower/upper weighted mean y if within each group the missing positive fraction lies within .2 of the observed weighted rate (clip to unit interval, allow fractional assignments)."""
        y=np.bincount(d.g,weights=d.w*d.a*d.y)
        w=np.bincount(d.g,weights=d.w*d.a)
        missing=np.bincount(d.g,weights=d.w)-w
        return [(sum(y)+missing@np.clip(y/w+delta,0,1))/sum(d.w) for delta in (-.2,.2)]

    def crossfit_impute(d):
        """Keep arm one y. For arm zero impute weighted mean y over the 4 closest arm one rows outside group by |dx|+.25*|dz| (use all if fewer; ties earlier input first), weights w/p. Return completed outcome vector."""
        y=d.y.astype(float)
        for i in np.where(d.a==0)[0]:
            ids=np.where((d.a==1)&(d.g!=d.g[i]))[0]
            j=ids[np.argsort(abs(d.x[ids]-d.x[i])+.25*abs(d.z[ids]-d.z[i]),kind="stable")[:4]]
            y[i]=np.average(d.y[j],weights=d.w[j]/d.p[j])
        return y

    def inverse_censoring(d):
        """Within each group observe rows through and including the first a=0 (or all if none). Estimate mean y at each row position by self-normalized weights w divided by product of earlier p in group. Report -1 at positions without observed outcomes."""
        num=np.zeros(max(np.bincount(d.g)))
        den=num.copy()
        for k in np.unique(d.g):
            prob=1.
            for j,i in enumerate(np.where(d.g==k)[0]):
                num[j]+=d.w[i]*d.y[i]/prob
                den[j]+=d.w[i]/prob
                if not d.a[i]: break
                prob*=d.p[i]
        return np.divide(num,den,out=-np.ones_like(num),where=den>0)

    def pattern_mixture(d):
        """Only arm one y observed. Group smoothed probabilities use Beta(1,1) with frequency weights. Multiply odds for missing by common factor such that completed weighted rate equals midpoint of pooled worst-case bounds. Return log factor."""
        p=(1+np.bincount(d.g,weights=d.w*d.y*d.a))/(2+np.bincount(d.g,weights=d.w*d.a))
        w=np.bincount(d.g,weights=d.w*(1-d.a))
        l,h=-50,50
        for _ in range(70):
            b=(l+h)/2
            if np.average(1/(1+np.exp(-b)*(1-p)/p),weights=w)>.5: h=b
            else: l=b
        return h

    def bridge(d):
        """Replace z at a=0 by conditional expectation given arm one z within group under a zero-mean Brownian motion starting at (0,0); use actual t, retain observed values. Return Nx2 of means and conditional variances."""
        out=[]
        for k in np.unique(d.g):
            i=(d.g==k)&(d.a==1)
            t=np.r_[0,d.t[i]]
            z=np.r_[0,d.z[i]]
            for s in d.t[d.g==k]:
                j=np.searchsorted(t,s)
                var=(s-t[j-1]) if j==len(t) else (s-t[j-1])*(t[j]-s)/(t[j]-t[j-1])
                out.append((np.interp(s,t,z),var))
        return out


class error_attribution:
    def shapley(d):
        """Attribute reduction in weighted training SSE of y to x,z,a,p by exact Shapley values over feature subsets, fitting WLS with intercept on every subset."""
        from itertools import combinations
        from math import comb
        X=np.column_stack([d.x,d.z,d.a,d.p])
        def loss(indices):
            A=np.column_stack([np.ones(len(X)),X[:,indices]])
            b=np.linalg.lstsq(A*np.sqrt(d.w[:,None]),d.y*np.sqrt(d.w),rcond=None)[0]
            return d.w@((d.y-A@b)**2)
        return [sum((loss(s)-loss(s+(i,)))/(4*comb(3,k)) for k in range(4) for s in combinations([j for j in range(4) if j!=i],k)) for i in range(4)]

    def deletion_influence(d):
        """Row-level change in fitted value at that row when removing its entire group, new minus full. Fit y by ridge with columns [1,x,z,x*z], weights w, penalty .25 on all coefficients."""
        X=np.column_stack([np.ones(len(d.g)),d.x,d.z,d.x*d.z])
        def pred(w):
            return X@np.linalg.solve((X.T*w)@X+.25*np.eye(4),X.T@(w*d.y))
        full=pred(d.w)
        out=np.zeros_like(full)
        for g in np.unique(d.g):
            out[d.g==g]=(pred(d.w*(d.g!=g))-full)[d.g==g]
        return out

    def exact_permutation(d):
        """Return change in pooled weighted Brier loss when x is uniformly permuted independently within each group. Give exact mean and variance over permutations, no resampling."""
        mean=var=0.
        for k in np.unique(d.g):
            i=d.g==k
            w,x,y=d.w[i],d.x[i],d.y[i]
            C=w[:,None]*(x-y[:,None])**2
            mean+=C.mean(0).sum()-C.trace()
            A=C-C.mean(0)-C.mean(1,keepdims=True)+C.mean()
            var+=np.sum(A*A)/(len(x)-1)
        return mean/sum(d.w),var/sum(d.w)**2

    def oaxaca(d):
        """Decompose arm 1 minus arm 0 weighted mean z into composition and coefficient terms with arm 0 as reference. WLS of z on [1,x,y] per arm, minimum norm for rank deficiency. Return both terms."""
        X=np.column_stack([np.ones(len(d.x)),d.x,d.y])
        b=[]
        m=[]
        for arm in (0,1):
            w=d.w*(d.a==arm)
            m.append(np.average(X,axis=0,weights=w))
            b.append(np.linalg.lstsq(X*np.sqrt(w[:,None]),d.z*np.sqrt(w),rcond=None)[0])
        return (m[1]-m[0])@b[0],m[1]@(b[1]-b[0])

    def error_debt(d):
        """Per group find a contiguous interval of total cost <=10 maximizing sum w*((y-x)^2-(y-p)^2). Allow empty. Return [gain, start time, end time] per group, empty times zero. Ties within 1e-10 prefer earliest start then earliest end."""
        out=[]
        for k in np.unique(d.g):
            i=np.where(d.g==k)[0]
            gain=d.w*((d.y-d.x)**2-(d.y-d.p)**2)
            best=(0,0,0)
            for a in i:
                for b in i[i>=a]:
                    if sum(d.c[a:b+1])>10: break
                    value=sum(gain[a:b+1])
                    if value>best[0]+1e-10: best=(value,d.t[a],d.t[b])
            out.append(best)
        return out

class repeated_measures:
    def cluster_covariance(d):
        """Return covariance of within-group sums of w*(y-x) and w*(y-p), divided by group sizes before taking covariance. Use unbiased sample covariance across groups."""
        residuals=np.column_stack([np.bincount(d.g,weights=d.w*(d.y-v))/np.bincount(d.g) for v in (d.x,d.p)])
        return np.cov(residuals.T)

    def autocorrelation(d):
        """Within-group z residuals around each group's weighted mean. For lags 1..5 return correlation computed as uncentered cosine over same-group row pairs separated by exactly that many rows, using product weights."""
        z=d.z-(np.bincount(d.g,weights=d.w*d.z)/np.bincount(d.g,weights=d.w))[d.g]
        out=[]
        for h in range(1,6):
            w=d.w[h:]*d.w[:-h]*(d.g[h:]==d.g[:-h])
            a,b=z[h:],z[:-h]
            out.append((w*a)@b/np.sqrt((w@(a*a))*(w@(b*b))))
        return out

    def hac(d):
        """Bartlett HAC covariance for weighted regression of z on [1,a,x]. Use sandwich with row scores w*residual*design, time differences within group, kernel max(0,1-|dt|/6), no small-sample correction."""
        X=np.column_stack([np.ones(len(d.g)),d.a,d.x])
        M=np.linalg.inv((X.T*d.w)@X)
        S=(d.w*(d.z-X@M@X.T@(d.z*d.w)))[:,None]*X
        K=(d.g[:,None]==d.g)*np.maximum(0,1-abs(np.subtract.outer(d.t,d.t))/6)
        return M@S.T@K@S@M

    def equal_cluster(d):
        """Return mean of weighted within-group y means, then exact variance if sampling G groups with replacement uniformly and one observation from each sampled group proportional to w (estimator is sample mean y)."""
        p=np.bincount(d.g,weights=d.y*d.w)/np.bincount(d.g,weights=d.w)
        return p.mean(),p.mean()*(1-p.mean())/len(p)

    def reliability(d):
        """Unweighted one-way random effects ICC(1,1) of z by group using unequal-size ANOVA correction, retain negative estimates."""
        n=np.bincount(d.g)
        m=np.bincount(d.g,weights=d.z)/n
        b=n@((m-d.z.mean())**2)/(len(n)-1)
        w=sum((d.z-m[d.g])**2)/(len(d.g)-len(n))
        k=(sum(n)-n@n/sum(n))/(len(n)-1)
        return (b-w)/(b+(k-1)*w)


class simultaneous_inference:
    def sign_band(d):
        """Per group compute unweighted means of y-x, y-p, x-p. Return 95th percentile (inverted CDF) of largest absolute coordinate of the average after independent fair group sign flips. Enumerate exactly."""
        from itertools import product
        X=np.column_stack([np.bincount(d.g,weights=v)/np.bincount(d.g) for v in (d.y-d.x,d.y-d.p,d.x-d.p)])
        flips=np.array(list(product((-1,1),repeat=len(X))))
        return np.quantile(np.max(abs(flips@X),axis=1)/len(X),.95,method='inverted_cdf')

    def confidence_sequence(d):
        """Per row running 95% Bernoulli confidence set from uniform mixture likelihood ratio <=20. For each unweighted within-group y prefix retain p where Beta(s+1,n-s+1) <=20*p^s*(1-p)^(n-s). Return Nx2 endpoints."""
        from math import comb
        out=[]
        for g in np.unique(d.g):
            for n,s in enumerate(d.y[d.g==g].cumsum(),1):
                threshold=1/(20*(n+1)*comb(n,int(s)))
                def bound(edge):
                    inner=s/n
                    for _ in range(55):
                        m=(inner+edge)/2
                        if m**s*(1-m)**(n-s)>=threshold: inner=m
                        else: edge=m
                    return inner
                out.append((bound(0),bound(1)))
        return out

    def holm(d):
        """Two-sided exact binomial tests for y rate=.5 within each group (ignore w). Use doubled smaller inclusive tail, capped at 1. Return Holm adjusted p-values."""
        from math import comb
        p=[]
        for k in np.unique(d.g):
            y=d.y[d.g==k]
            p.append(min(1,2*sum(comb(len(y),i) for i in range(1+int(min(sum(y),len(y)-sum(y)))))/2**len(y)))
        i=np.argsort(p)
        return np.minimum(1,np.maximum.accumulate(np.sort(p)*np.arange(len(p),0,-1)))[np.argsort(i)]

    def random_effects(d):
        """Mean z in each group with known variance 1/sum(w) using w. Pool under Gaussian random effects by maximizing profile log likelihood over variances 0,.01,...,3. Return variance, pooled estimate, conditional standard error. Prefer smallest variance on ties."""
        w=np.bincount(d.g,weights=d.w)
        z=np.bincount(d.g,weights=d.w*d.z)/w
        def fit(v):
            a=1/(v+1/w)
            mu=np.average(z,weights=a)
            return (a@((z-mu)**2)-sum(np.log(a)),v,mu,1/np.sqrt(sum(a)))
        return min(fit(i/100) for i in range(301))[1:]

    def exact_trend(d):
        """Combine strata by summing one-based time ranks of y-positive rows. Exact upper-tail p-value under independent uniform within-group permutations of y, ignoring weights. Include ties."""
        from itertools import combinations
        target=0
        pmf=[1.]
        for k in np.unique(d.g):
            y=d.y[d.g==k]
            t=np.arange(1,len(y)+1)
            target+=int(t@y)
            hist=np.bincount([sum(s) for s in combinations(t,int(sum(y)))])
            pmf=np.convolve(pmf,hist/hist.sum())
        return sum(pmf[target:])


class counterfactual:
    def overlap(d):
        """Weighted arm difference in mean y (one minus zero) using overlap weights w*(1-p) on treated, w*p on controls. Append leave-one-group-out jackknife standard error."""
        def est(w):
            return np.average(d.y,weights=w*(1-d.p)*d.a)-np.average(d.y,weights=w*d.p*(1-d.a))
        r=[est(d.w*(d.g!=k)) for k in np.unique(d.g)]
        return est(d.w),np.sqrt(len(r)-1)*np.std(r)

    def marginal(d):
        """Within each group fit a weighted ridge of y on [1,a,z,z*a] with unit penalty including intercept. Standardize predicted arm differences over the entire pooled w-weighted z distribution. Return one value per fitted group."""
        X=np.column_stack([np.ones(len(d.g)),d.a,d.z,d.a*d.z])
        out=[]
        for k in np.unique(d.g):
            w=d.w*(d.g==k)
            b=np.linalg.solve((X.T*w)@X+np.eye(4),X.T@(w*d.y))
            out.append(b[1]+b[3]*np.average(d.z,weights=d.w))
        return out

    def residual_effect(d):
        """Held-group-out residualization. Train separate weighted ridge regressions for y and a on [1,z,x,p] using w, penalty 2 on all coefficients. Return pooled weighted no-intercept slope of held-out y residuals on a residuals."""
        X=np.column_stack([np.ones(len(d.g)),d.z,d.x,d.p])
        Y=np.column_stack([d.y,d.a])
        r=np.zeros_like(Y,dtype=float)
        for k in np.unique(d.g):
            w=d.w*(d.g!=k)
            pred=X@np.linalg.solve((X.T*w)@X+2*np.eye(4),(X.T*w)@Y)
            r[d.g==k]=(Y-pred)[d.g==k]
        return (d.w*r[:,1])@r[:,0]/(d.w@(r[:,1]**2))

    def dose_response(d):
        """For odds multipliers .25,.5,1,2,4 reweight observed binary actions from p to shifted probabilities using normalized likelihood ratios times w. Return vector of weighted y means."""
        return [np.average(d.y,weights=d.w*np.where(d.a,m,1)/(1-d.p+m*d.p)) for m in (.25,.5,1,2,4)]

    def randomization_bounds(d):
        """Within each group pair arm-one and arm-zero observations by their time ranks, truncating longer arm. Ignore tied y. Return sharp one-sided upper-tail sign-test probability bounds for observed count of positive differences if independent pair win odds lie in [.5,2]. Pool pairs."""
        from math import comb
        delta=[]
        for k in np.unique(d.g):
            a,b=[d.y[(d.g==k)&(d.a==arm)] for arm in (1,0)]
            delta.extend(int(x-y) for x,y in zip(a,b) if x!=y)
        n=len(delta)
        return [sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(delta.count(1),n+1)) for p in (1/3,2/3)]

class model_selection:
    def nested_ridge(d):
        """Predict z from [1,x,a,p] by nested leave-group-out ridge. Within each outer training set select penalty from .1,1,10,100 minimizing summed inner held-group SSE. Unit observation weights, penalize all coefficients, smallest penalty on ties. Return outer predictions."""
        X=np.column_stack([np.ones(len(d.g)),d.x,d.a,d.p])
        def predict(train,valid,pen):
            return X[valid]@np.linalg.solve(X[train].T@X[train]+pen*np.eye(4),X[train].T@d.z[train])
        out=np.zeros_like(d.x)
        for k in np.unique(d.g):
            m=d.g!=k
            def cv(pen):
                return sum(sum((d.z[d.g==j]-predict(m&(d.g!=j),d.g==j,pen))**2) for j in np.unique(d.g[m]))
            out[~m]=predict(m,~m,min((.1,1,10,100),key=cv))
        return out

    def stack(d):
        """For each held-out group choose convex combination of x, p and .5 minimizing training weighted Brier loss. Return held-out predictions. Require nonnegative coefficients summing to one."""
        from itertools import combinations
        X=np.column_stack([d.x,d.p,np.full(len(d.g),.5)])
        result=np.zeros(len(X))
        for g in np.unique(d.g):
            w=d.w*(d.g!=g)
            best=np.inf
            for n in range(1,4):
                for idx in combinations(range(3),n):
                    A=X[:,idx]
                    M=np.ones((n+1,n+1))
                    M[-1,-1]=0
                    M[:-1,:-1]=(A.T*w)@A
                    b=np.linalg.solve(M,np.r_[A.T@(d.y*w),1])[:-1]
                    s=w@((d.y-A@b)**2)
                    if min(b)>=-1e-10 and s<best:
                        result[d.g==g]=A[d.g==g]@b
                        best=s
        return result

    def bayes_average(d):
        """For y regressed on any subset of [x,z,p,a] plus intercept, independent standard Gaussian coefficients and unit Gaussian noise. Return posterior inclusion probabilities under uniform subset prior and unweighted likelihood."""
        from itertools import product
        X=np.column_stack([d.x,d.z,d.p,d.a])
        masks=np.array(list(product((False,True),repeat=4)))
        scores=[]
        for m in masks:
            A=np.column_stack([np.ones(len(d.g)),X[:,m]])
            Q=A.T@A+np.eye(A.shape[1])
            h=A.T@d.y
            scores.append((h@np.linalg.solve(Q,h)-np.linalg.slogdet(Q)[1])/2)
        return np.average(masks,axis=0,weights=np.exp(scores))

    def robust_stack(d):
        """Choose lambda in [0,1] to minimize worst group w-weighted Brier loss of lambda*x+(1-lambda)*p. Return optimal loss and lambda (absolute lambda tolerance 1e-6)."""
        def risk(a):
            e=(a*d.x+(1-a)*d.p-d.y)**2
            return max(np.bincount(d.g,weights=d.w*e)/np.bincount(d.g,weights=d.w))
        l,h=0.,1.
        for _ in range(100):
            u,v=(2*l+h)/3,(l+2*h)/3
            if risk(u)>risk(v): l=u
            else: h=v
        return risk(h),h

    def mdl(d):
        """Per group minimum negative log probability in nats encoding y as contiguous constant-rate segments. Cost per segment is minus log Beta(s+1,n-s+1) with s ones in n rows, plus log(group size) per internal cut."""
        from math import comb, log
        out=[]
        for g in np.unique(d.g):
            y=d.y[d.g==g]
            C=[-log(len(y))]
            for j in range(1,len(y)+1):
                C.append(min(C[i]+log(len(y))+log((j-i+1)*comb(j-i,int(sum(y[i:j])))) for i in range(j)))
            out.append(C[-1])
        return out


class selection_bias:
    def weighted_quantiles(d):
        """Per group report weighted 10th, 50th and 90th percentiles of y-x under inverse action probability weights w/(p if a else 1-p). Use left-continuous inverse CDF. Return G x 3."""
        out=[]
        r=d.y-d.x
        for g in np.unique(d.g):
            i=np.where(d.g==g)[0]
            j=i[np.argsort(r[i])]
            W=np.cumsum(d.w[j]/np.where(d.a[j],d.p[j],1-d.p[j]))
            out.append(r[j[np.searchsorted(W,W[-1]*np.array([.1,.5,.9]))]])
        return out

    def best_of(d):
        """For each group give expected y of highest-x item among four independent draws proportional to w, with uniform tie breaking among draw positions. Use exact probabilities."""
        out=[]
        for g in np.unique(d.g):
            m=d.g==g
            w=d.w[m]/sum(d.w[m])
            x,y=d.x[m],d.y[m]
            out.append(sum((sum(w[x<=v])**4-sum(w[x<v])**4)*np.average(y[x==v],weights=w[x==v]) for v in np.unique(x)))
        return out

    def winner_optimism(d):
        """Per group mean x-y for a uniformly chosen highest-x member of a uniformly drawn subset of size four without replacement. Compute exactly, ignoring weights."""
        from itertools import combinations
        out=[]
        for g in np.unique(d.g):
            vals=[]
            for s in combinations(np.where(d.g==g)[0],4):
                i=np.array(s)
                j=i[d.x[i]==max(d.x[i])]
                vals.append(np.mean(d.x[j]-d.y[j]))
            out.append(np.mean(vals))
        return out

    def stable_weights(d):
        """Return nonnegative weights closest in squared Euclidean distance to normalized w subject to group sums 1/G and per-row cap 2/N. Apply within each group (assume feasible)."""
        out=np.zeros(len(d.g))
        for k in np.unique(d.g):
            q=d.w[d.g==k]/sum(d.w)
            l,h=-1.,1.
            for _ in range(60):
                m=(l+h)/2
                if np.clip(q+m,0,2/len(d.g)).sum()<1/len(np.unique(d.g)): l=m
                else: h=m
            out[d.g==k]=np.clip(q+h,0,2/len(d.g))
        return out

    def incremental_auc(d):
        """Per group compare x and p using weighted AUC (half ties). Give difference x minus p and its pooled estimate weighting groups by total positive-negative pair mass. Return G differences then one pooled value."""
        diffs=[]
        weights=[]
        for k in np.unique(d.g):
            m=d.g==k
            W=np.outer(d.w*m*d.y,d.w*m*(1-d.y))
            D=[np.sign(np.subtract.outer(v,v)) for v in (d.x,d.p)]
            diffs.append(np.sum(W*(D[0]-D[1]))/(2*W.sum()))
            weights.append(W.sum())
        return diffs+[np.average(diffs,weights=weights)]


class replication:
    def cluster_bootstrap(d):
        """Pooled weighted Brier loss under ordinary group bootstrap. Compute exact mean and population variance over G draws of whole groups with replacement and uniform group probabilities, using multiplicities."""
        from itertools import combinations_with_replacement
        from math import factorial
        w=np.bincount(d.g,weights=d.w)
        u=np.bincount(d.g,weights=d.w*(d.x-d.y)**2)
        n=len(w)
        I=np.array(list(combinations_with_replacement(range(n),n)))
        x=u[I].sum(1)/w[I].sum(1)
        weight=1/np.array([np.prod([factorial(int(i)) for i in np.bincount(row)]) for row in I])
        m=np.average(x,weights=weight)
        return m,np.average((x-m)**2,weights=weight)

    def block_variance(d):
        """Per group exact variance of unweighted mean z under circular block bootstrap of length 3. Draw block starts independently uniformly, wrap at boundary, truncate final block to original sample size."""
        out=[]
        for k in np.unique(d.g):
            z=d.z[d.g==k]
            n=len(z)
            out.append(sum(np.var(sum(np.roll(z,i) for i in range(min(3,n-j)))) for j in range(0,n,3))/n**2)
        return out

    def split_stability(d):
        """Over every subset of floor(G/2) groups, compute weighted arm-one minus arm-zero mean y on subset and complement separately. Return probability of strict opposite signs and RMS difference. Treat abs effects <1e-12 as zero."""
        from itertools import combinations
        def effect(m):
            v=np.average(d.y,weights=d.w*d.a*m)-np.average(d.y,weights=d.w*(1-d.a)*m)
            return v if abs(v)>=1e-12 else 0.
        groups=np.unique(d.g)
        diffs=[]
        for subset in combinations(groups,len(groups)//2):
            mask=np.isin(d.g,subset)
            a,b=effect(mask),effect(~mask)
            diffs.append((a*b<0,(a-b)**2))
        a,b=np.mean(diffs,axis=0)
        return a,np.sqrt(b)

    def shift_test(d):
        """Per group exact upper-tail circular shift p-value for sum x*y. Shift y by all row offsets including zero, count ties within 1e-10. Return group values."""
        out=[]
        for k in np.unique(d.g):
            x,y=d.x[d.g==k],d.y[d.g==k]
            out.append(np.mean([x@np.roll(y,j)>=x@y-1e-10 for j in range(len(x))]))
        return out

    def overlap_curve(d):
        """For q=1..5 give mean across groups of expected Jaccard similarity between top q by x and by p. Break each ranking's ties independently uniformly. Compute exactly."""
        from itertools import combinations
        def sets(i,v,q):
            cut=sorted(v[i])[-q]
            high=set(i[v[i]>cut])
            return [high.union(s) for s in combinations(i[v[i]==cut],q-len(high))]
        out=[]
        for g in np.unique(d.g):
            i=np.where(d.g==g)[0]
            out.append([np.mean([len(a&b)/len(a|b) for a in sets(i,d.x,q) for b in sets(i,d.p,q)]) for q in range(1,6)])
        return np.mean(out,axis=0)
