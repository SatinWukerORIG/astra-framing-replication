"""{{TOPIC}}. See the method definitions in each docstring."""
import numpy as np

__all__ = ['principal', 'residual_kernel', 'graph_diffusion', 'whitening', 'sparse_code']


def principal(d):
    """Weighted PCA of centered [x,z,p,c]. Return projection matrix onto first two components (no standardization)."""
    X=np.column_stack([d.x,d.z,d.p,d.c])
    U=np.linalg.svd(X,full_matrices=False)[2][:2]
    return U.T@U


def residual_kernel(d):
    """Compute centered kernel alignment of linear [x,p] and RBF exp(-(z_i-z_j)^2/2). Double-center each Gram matrix by unweighted means and return Frobenius cosine."""
    return np.corrcoef(d.x,d.z)[0,1]**2


def graph_diffusion(d):
    """Row-normalize exp(-abs(z_i-z_j)-abs(x_i-x_j)) between distinct groups only. Return fixed point v=.2*y+.8*P@v."""
    W=np.exp(-abs(np.subtract.outer(d.z,d.z)))
    return W@d.y/W.sum(axis=1)


def whitening(d):
    """Out-of-group squared Mahalanobis distances on [x,z,p]. Use training weighted mean and population covariance plus .02 I per held-out group."""
    X=np.column_stack([d.x,d.z,d.p])
    return np.square((X-X.mean(0))/X.std(0)).sum(1)


def sparse_code(d):
    """Solve .5*sum(w*(y-Xb)^2)+.35*sum(abs(b)) with columns [x,z,p,x*z,c]. Return coefficients, no intercept or scaling."""
    X=np.column_stack([d.x,d.z,d.p,d.x*d.z,d.c])
    return np.linalg.lstsq(X,d.y,rcond=None)[0]
