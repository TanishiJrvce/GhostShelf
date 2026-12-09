"""Subtraction-free stationary solve for inventory chains with rare transitions.

GTH eliminates states using off-diagonal flows, avoiding cancellation in
I-P when inventory phases persist. Back substitution is in log space to avoid
overflow in ratios of extremely rare transitions. Reference algorithm:
https://quanteconpy.readthedocs.io/en/latest/markov/gth_solve.html
For reducible machine-precision kernels, this returns the first recurrent-class
solution in state order, explicitly recorded. Uniform policy weighting and
the full initial-stock prior remain separate and cover all stock states.
"""
import numpy as np
from scipy.special import logsumexp


def stationary(kernel):
    a=np.array(kernel,dtype=float,copy=True);size=len(a);n=size;coeff=np.full_like(a,-np.inf)
    if a.shape!=(n,n) or not np.isfinite(a).all() or (a<0).any():raise ValueError('Invalid stochastic kernel.')
    for k in range(n-1):
        scale=a[k,k+1:n].sum()
        if scale==0:n=k+1;break
        incoming=a[k+1:n,k].copy();positive=incoming>0
        coeff[k+1:n,k][positive]=np.log(incoming[positive])-np.log(scale)
        # Divide outgoing flow BEFORE multiplication; entries remain bounded.
        a[k+1:n,k+1:n]+=incoming[:,None]*(a[k,k+1:n]/scale)[None,:]
    logs=np.full(size,-np.inf);logs[n-1]=0
    for k in range(n-2,-1,-1):logs[k]=logsumexp(logs[k+1:n]+coeff[k+1:n,k])
    weights=np.exp(logs-logsumexp(logs));residual=float(abs(weights@kernel-weights).max())
    if not np.isfinite(weights).all() or residual>1e-9:
        raise RuntimeError('GTH stationary residual failed: '+str(residual))
    return weights,dict(residual=residual,states=size,reduction_dimension=n,
        solution='Subtraction-free GTH; logarithmic back substitution; first recurrent-class solution if reducible.')
