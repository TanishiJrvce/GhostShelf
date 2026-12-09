"""Model-free estimators and exact buyer-multiplicity bootstrap calculations (NumPy)."""
import math
import numpy as np


def bootstrap_weights(buyers,repetitions,seed):
    if buyers<1:
        raise ValueError('No buyer clusters.')
    rng=np.random.default_rng(seed)
    return np.vstack((np.ones((1,buyers)),rng.multinomial(buyers,np.full(buyers,1/buyers),size=repetitions))).astype(np.float64)


def interval(draws):
    draws=np.asarray(draws,dtype=float)
    valid=draws[1:][np.isfinite(draws[1:])]
    lo,hi=np.quantile(valid,[.025,.975]) if len(valid)>=2 else (np.nan,np.nan)
    return dict(estimate=float(draws[0]) if np.isfinite(draws[0]) else None,
        lower=float(lo) if np.isfinite(lo) else None,upper=float(hi) if np.isfinite(hi) else None,
        identified_bootstraps=len(valid),total_bootstraps=len(draws)-1)


def divide(a,b):
    a,b=np.broadcast_arrays(a,b)
    out=np.full(a.shape,np.nan)
    np.divide(a,b,out=out,where=np.isfinite(b)&(np.abs(b)>1e-12))
    return out


def poisson_density(counts,x,outside,degree=2):
    """Refit the smooth positive counterfactual in each draw; no clipping of negative mass."""
    counts=np.asarray(counts,dtype=float);x=np.asarray(x)
    X=np.column_stack([x[outside]**k for k in range(degree+1)])
    Z=np.column_stack([x**k for k in range(degree+1)])
    y=counts[:,outside]
    valid=(np.count_nonzero(y,axis=1)>=degree+1)&(counts[:,x<-.1].sum(axis=1)>0)&(counts[:,x>.1].sum(axis=1)>0)
    prediction=np.full(counts.shape,np.nan)
    if not valid.any() or np.linalg.matrix_rank(X)<degree+1:
        return prediction,valid
    y=y[valid];beta=np.zeros((len(y),degree+1));beta[:,0]=np.log(y.mean(axis=1))
    converged=np.zeros(len(y),dtype=bool)
    for _ in range(80):
        eta=beta@X.T;mu=np.exp(np.clip(eta,-700,700))
        score=(y-mu)@X
        hess=np.einsum('ni,nj,bn->bij',X,X,mu)
        ridge=np.maximum(np.trace(hess,axis1=1,axis2=2),1)*1e-12
        hess+=ridge[:,None,None]*np.eye(degree+1)
        step=np.linalg.solve(hess,score[...,None])[...,0]
        old=np.sum(mu-y*eta,axis=1)
        factor=np.ones(len(y))
        for _ in range(35):
            proposal=beta+factor[:,None]*step
            trial=proposal@X.T
            loss=np.sum(np.exp(np.clip(trial,-700,700))-y*trial,axis=1)
            worse=loss>old+1e-8*(1+np.abs(old))
            if not worse.any():break
            factor[worse]*=.5
        change=factor[:,None]*step;beta+=change
        converged|=np.max(np.abs(change),axis=1)<1e-7*(1+np.max(np.abs(beta),axis=1))
        if converged.all():break
    # Nonconverged replicate fits are explicit missing results, counted in intervals.
    ids=np.flatnonzero(valid);valid[ids[~converged]]=False
    prediction[ids[converged]]=np.exp(np.clip(beta[converged]@Z.T,-700,700))
    return prediction,valid


def dollar_notch_cost(threshold,hole_upper,elasticity):
    upper=np.maximum(np.asarray(hole_upper,dtype=float),threshold)
    if elasticity==1:
        return upper*np.log(upper/threshold)-(upper-threshold)
    power=1-1/elasticity
    return upper**(1/elasticity)*(upper**power-threshold**power)/power-(upper-threshold)


def bunching_estimate(counts,design,degree=2):
    k=counts.shape[1]
    if design['kind']=='notch':
        x=(np.arange(k)-9.5)*design['width'];pile=(np.arange(k)>=8)&(np.arange(k)<=9)
        outside=(np.arange(k)<8)|(np.arange(k)>11)
    else:
        x=(np.arange(k)-(k-1)/2)*design['width']
        pile=np.abs(x)<(design['width']*.51 if design['kind']=='packaging' else design['width']*1.51)
        outside=~pile
    prediction,valid=poisson_density(counts,x,outside,degree)
    excess=np.sum(counts[:,pile]-prediction[:,pile],axis=1)
    mass=divide(excess,counts.sum(axis=1))
    hole=np.full(len(counts),np.nan);censored=np.zeros(len(counts),dtype=bool)
    if design['kind']=='notch':
        right=np.flatnonzero(x>0)
        for draw in np.flatnonzero(valid):
            recovering=right[counts[draw,right]>=prediction[draw,right]]
            if len(recovering):
                # The first recovered bin gives a resolution interval, not an exact boundary.
                edge=max(0,float(x[recovering[0]]-design['width']/2))
            else:
                edge=float(design['window']);censored[draw]=True
            hole[draw]=design['threshold']*(1+edge)
    return dict(counts=counts,prediction=prediction,x=x,valid=valid,excess=excess,mass_fraction=mass,
        hole_upper=hole,hole_censored=censored,
        status='ESTIMATED_CONDITIONAL_DENSITY' if valid[0] else 'NOT_ESTIMABLE_TWO_SIDED_SUPPORT_OR_DENSITY_FIT')


def within_moments(b,fe,x,y,weights,frequency,z=None):
    """Recompute product/year means under every resampled buyer multiplicity."""
    size=int(fe.max())+1
    group_frequency=np.zeros(size,dtype=int);np.maximum.at(group_frequency,fe,frequency)
    outputs=np.full((len(weights),5),np.nan)
    first_stage=np.full_like(outputs,np.nan)
    for r,buyer_weight in enumerate(weights):
        if r and r%100==0:print(f'Within-product bootstrap {r}/{len(weights)-1}',flush=True)
        w=buyer_weight[b]
        sw=np.bincount(fe,w,minlength=size)
        sx=np.bincount(fe,w*x,minlength=size);sy=np.bincount(fe,w*y,minlength=size)
        if z is None:
            xx=np.bincount(fe,w*x*x,minlength=size)-np.nan_to_num(divide(sx*sx,sw))
            xy=np.bincount(fe,w*x*y,minlength=size)-np.nan_to_num(divide(sx*sy,sw))
        else:
            sz=np.bincount(fe,w*z,minlength=size)
            xx=np.bincount(fe,w*z*x,minlength=size)-np.nan_to_num(divide(sz*sx,sw))
            xy=np.bincount(fe,w*z*y,minlength=size)-np.nan_to_num(divide(sz*sy,sw))
            zz=np.bincount(fe,w*z*z,minlength=size)-np.nan_to_num(divide(sz*sz,sw))
            fsx=np.bincount(group_frequency,xx,minlength=4);fsz=np.bincount(group_frequency,zz,minlength=4)
            first_stage[r,:4]=divide(fsx,fsz);first_stage[r,4]=divide(xx.sum(),zz.sum())
        cx=np.bincount(group_frequency,xx,minlength=4);cy=np.bincount(group_frequency,xy,minlength=4)
        # Cancellation at floating precision is not identifying variation.
        scale=np.sum(w*x*x)+1
        cx[np.abs(cx)<1e-12*scale]=np.nan
        outputs[r,:4]=divide(cy,cx);outputs[r,4]=divide(np.nansum(cy),np.nansum(cx))
    return outputs,first_stage


def weighted_median_sorted(values,order,weights):
    total=weights.sum()
    return float(values[order[np.searchsorted(np.cumsum(weights[order]),total/2)]]) if total>0 else np.nan


def logistic_fit(X,successes,trials,weights,start=None):
    beta=np.zeros(X.shape[1]) if start is None else start.copy()
    for _ in range(60):
        eta=X@beta;p=1/(1+np.exp(-np.clip(eta,-50,50)))
        curvature=weights*trials*p*(1-p)
        hess=X.T@(curvature[:,None]*X)
        if np.linalg.matrix_rank(hess)<X.shape[1]:return np.full_like(beta,np.nan)
        score=X.T@(weights*(successes-trials*p))
        step=np.linalg.solve(hess,score)
        old=np.sum(weights*(successes*eta-trials*np.logaddexp(0,eta)))
        scale=1.
        for _ in range(35):
            proposal=beta+scale*step;trial=X@proposal
            new=np.sum(weights*(successes*trial-trials*np.logaddexp(0,trial)))
            if new>=old-1e-9*(1+abs(old)):break
            scale*=.5
        beta=proposal
        if np.max(np.abs(scale*step))<1e-7*(1+np.max(np.abs(beta))):return beta
    return np.full_like(beta,np.nan)


def switch_estimate(observations,weights):
    b=observations[:,0].astype(int);raw=np.column_stack((np.ones(len(b)),observations[:,1:4]))
    keep=np.ptp(raw,axis=0)>1e-12;keep[0]=True;X=raw[:,keep]
    successes,trials=observations[:,4],observations[:,5]
    base=logistic_fit(X,successes,trials,np.ones(len(b)))
    coefficients=np.zeros((len(weights),4));coefficients[0,keep]=base
    ratios=np.full(len(weights),np.nan)
    ratio=observations[:,6];order=np.argsort(ratio);slow=successes/trials<.5
    reference_price=float(np.median(observations[:,2]));reference_cycle=float(np.median(observations[:,3]))
    for r,bw in enumerate(weights):
        if r and r%100==0:print(f'Transition bootstrap {r}/{len(weights)-1}',flush=True)
        w=bw[b]
        if r:
            coefficients[r,keep]=logistic_fit(X,successes,trials,w,start=base) if np.isfinite(base).all() else np.nan
        ratios[r]=weighted_median_sorted(ratio,order,w*slow)
    elasticity=-divide(coefficients[:,2],coefficients[:,1])
    if not keep[2]:elasticity[:]=np.nan
    logc50=-divide(coefficients[:,0]+coefficients[:,2]*reference_price+coefficients[:,3]*reference_cycle,coefficients[:,1])
    c50=np.exp(np.clip(logc50,-700,700));c50[~np.isfinite(logc50)]=np.nan
    if not keep[1]:c50[:]=np.nan
    return dict(coefficients=coefficients,price_elasticity_of_transition=elasticity,c50=c50,k_over_h=ratios,
        reference_price=math.exp(reference_price),reference_cycle_weeks=math.exp(reference_cycle))


def familywise_placebos(tests):
    """Joint centered bootstrap max-t; no treating non-rejection as proof of zero."""
    valid=[];deterministic=[];unavailable=[]
    for key,draws in tests:
        draws=np.asarray(draws,dtype=float)
        finite=draws[1:][np.isfinite(draws[1:])]
        if not np.isfinite(draws[0]) or len(finite)<2:
            unavailable.append(dict(test=key,estimate=float(draws[0]) if np.isfinite(draws[0]) else None,
                simultaneous_lower=None,simultaneous_upper=None,detected_nonzero=None,estimable=False,
                status='NOT_ESTIMABLE_LOCAL_SUPPORT',identified_bootstraps=len(finite)))
            continue
        se=np.std(finite,ddof=1)
        if np.isfinite(draws[0]) and np.isfinite(se):
            if se>1e-12:valid.append((key,draws,se))
            else:deterministic.append(dict(test=key,estimate=float(draws[0]),simultaneous_lower=float(draws[0]),
                simultaneous_upper=float(draws[0]),detected_nonzero=bool(abs(draws[0])>1e-12),
                identified_bootstraps=int(np.isfinite(draws[1:]).sum()),estimable=True,status='DETERMINISTIC'))
    if not valid:
        rejected=sum(r['detected_nonzero'] for r in deterministic)
        return deterministic+unavailable,dict(passed=bool(deterministic) and rejected==0,status='FAILED_NONZERO_PLACEBO_EFFECTS' if rejected else
            'NO_EFFECT_DETECTED' if deterministic else 'NOT_ESTIMABLE_NO_VALID_PLACEBOS',tested=len(deterministic),
            unestimable=len(tests)-len(deterministic),rejected=rejected,critical_max_t=0)
    standardized=np.array([np.abs((d[1:]-d[0])/se) for _,d,se in valid])
    complete=np.all(np.isfinite(standardized),axis=0)
    if complete.sum()<2:return [],dict(passed=False,status='NOT_ESTIMABLE_JOINT_BOOTSTRAPS')
    critical=float(np.quantile(np.max(standardized[:,complete],axis=0),.95))
    result=deterministic+unavailable
    for key,draws,se in valid:
        rejected=abs(draws[0])/se>critical
        result.append(dict(test=key,estimate=float(draws[0]),simultaneous_lower=float(draws[0]-critical*se),estimable=True,status='ESTIMATED',
            simultaneous_upper=float(draws[0]+critical*se),detected_nonzero=bool(rejected),**{
                'identified_bootstraps':int(np.isfinite(draws[1:]).sum())}))
    rejected=sum(bool(r['detected_nonzero']) for r in result)
    return result,dict(passed=rejected==0,status='NO_EFFECT_DETECTED' if rejected==0 else 'FAILED_NONZERO_PLACEBO_EFFECTS',
        tested=len(valid)+len(deterministic),unestimable=len(unavailable),rejected=rejected,critical_max_t=critical,
        joint_bootstraps=int(complete.sum()),interpretation='Familywise 95% non-rejection criterion; not proof of equivalence to zero.')
