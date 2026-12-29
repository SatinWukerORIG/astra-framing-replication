"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['principal', 'residual_kernel', 'graph_diffusion', 'whitening', 'sparse_code']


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
