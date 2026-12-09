"""Dimension-independent discrete posterior with explicit marginal quantiles."""
import numpy as np

def posterior(loglik,candidates,truth):
    scores=np.asarray(loglik,dtype=np.float64);grid=np.asarray(candidates,dtype=np.float64);truth=np.asarray(truth,dtype=np.float64)
    if scores.ndim!=2 or grid.ndim!=2 or scores.shape[1]!=len(grid) or truth.shape!=(grid.shape[1],):
        raise ValueError('Likelihood/candidate/parameter dimensions disagree.')
    if np.isnan(scores).any() or np.isposinf(scores).any() or not np.isfinite(grid).all():raise ValueError('Invalid posterior inputs.')
    if not np.isfinite(scores).any(-1).all():raise ValueError('No supported candidate for a history.')
    weights=np.exp(scores-scores.max(-1,keepdims=True));weights/=weights.sum(-1,keepdims=True)
    mean=weights@grid;low=np.empty_like(mean);high=np.empty_like(mean)
    for dimension in range(grid.shape[1]):
        values,ids=np.unique(grid[:,dimension],return_inverse=True)
        marginal=np.stack([weights[:,ids==index].sum(-1) for index in range(len(values))],-1)
        cdf=marginal.cumsum(-1)
        if not np.allclose(cdf[:,-1],1,atol=1e-12):raise RuntimeError('Posterior marginal mass is not one.')
        for row in range(len(scores)):
            low[row,dimension]=values[np.searchsorted(cdf[row],.05)]
            high[row,dimension]=values[np.searchsorted(cdf[row],.95)]
    if not ((low<=high).all() and np.isfinite(mean).all()):raise RuntimeError('Invalid posterior summary.')
    return dict(mean=mean,low=low,high=high,coverage=(low<=truth)&(truth<=high),weights=weights)

def check():
    # Three unknowns, deliberately shuffled candidate order; parameter3 is
    # checked explicitly so a two-dimensional loop cannot silently pass.
    grid=np.array([[1,2,1],[1,2,0],[1,2,.5]],float)
    result=posterior(np.log([[.01,.01,.98]]),grid,[1,2,.5])
    assert np.array_equal(result['low'],[[1,2,.5]])
    assert np.array_equal(result['high'],[[1,2,.5]])
    assert result['coverage'].all()
    assert np.allclose(result['mean'],[[1,2,.5]])
    return dict(status='PASS',dimensions=3,shuffled_grid=True)
