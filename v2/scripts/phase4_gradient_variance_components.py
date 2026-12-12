"""Unbiased balanced one-way random-effects trace estimates, no neural evaluations."""
import argparse
import json
from pathlib import Path
import hashlib
import os
# Use the same explicitly pinned numerical PYTHONPATH as other Phase4 jobs.
# No package installation or running-process environment change is needed.
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/p4/head4_generalisation_30000/followup_ABC/C2/additions'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def components(v):
    """v[M,n,P]; B,W are traces of vector covariance components, gradient^2."""
    v=np.asarray(v,dtype=np.float64)
    if v.ndim!=3 or v.shape[0]<2 or v.shape[1]<2 or not np.isfinite(v).all():raise ValueError('Balanced finite[M,n,P] gradients required')
    m,n,p=v.shape;mean=v.mean((0,1));center=v.reshape(m*n,p)-mean
    gram=center@center.T
    group_ss=sum(float(gram[i*n:(i+1)*n,i*n:(i+1)*n].sum())/(n*n) for i in range(m))
    total_ss=float(np.trace(gram));within_ss=total_ss-n*group_ss
    raw_within_ss=within_ss;tolerance=64*np.finfo(float).eps*max(abs(total_ss),abs(n*group_ss),1.)
    if within_ss < -tolerance:raise ArithmeticError('Within-world squared norm is negative beyond roundoff')
    within_ss=max(within_ss,0.)
    W=within_ss/(m*(n-1));MS_between=n*group_ss/(m-1);B=(MS_between-W)/n
    mean_norm=float(np.linalg.norm(mean));pred={}
    for h in (4,8,16):
        one=B+W/h;distinct=(B+W)/h
        preferred='distinct_worlds' if B>0 else 'one_world' if B==0 else None
        pred[str(h)]=dict(one_world_variance=one,distinct_worlds_variance=distinct,
            one_world_relative_RMS_error=float(np.sqrt(one)/mean_norm) if one>=0 and mean_norm>0 else None,
            distinct_worlds_relative_RMS_error=float(np.sqrt(distinct)/mean_norm) if distinct>=0 and mean_norm>0 else None,
            preferred_grouping=preferred,preference_basis='Unbiased variance-component point estimates; B0 is equal variance, favor within-world reuse',
            uncertainty_note='16 worlds: point-estimate preference does not establish population confidence.')
    return dict(worlds=m,histories_per_world=n,parameters=p,overall_mean_norm=mean_norm,
        B=B,W=W,B_over_B_plus_W=B/(B+W) if B+W>0 else None,
        MS_between=MS_between,MS_within=W,between_df=m-1,within_df=m*(n-1),
        raw_within_SS=raw_within_ss,within_SS_roundoff_adjustment=within_ss-raw_within_ss,
        B_unbiased_untruncated=True,negative_B=(B<0),predictions=pred,
        negative_component_policy='Retain signed unbiased B. Do not clip it to zero or silently take a square root of a negative variance; negativeB holds automatic grouping choice.',
        finite_pool_world_correction_H8=(m-8)/(m-1) if m>=8 else None,
        empirical_within_resampling_variance_factor=(n-1)/n,
        estimator='W=SSwithin/[M(n-1)]; B=(MSbetween-W)/n; both are covariance traces')


def dump(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.pending');t.write_text(json.dumps(value,indent=2));t.replace(p)


def measure(j):
    manifest=json.loads((OUT/'manifest.json').read_text());rows=[r for r in manifest['worlds'] if r['products']==j];vectors=[];checks=[]
    for row in rows:
        world=[]
        for h in row['histories']:
            p=OUT/f"gradients/J{j}_{row['seed']}_h{h}.npz";meta=p.with_suffix('.json')
            if not meta.exists():return dict(status='WAITING_FOR_STORED_GRADIENTS',products=j)
            record=json.loads(meta.read_text())
            if sha(p)!=record['sha256']:raise RuntimeError('Variance-component gradient checksum mismatch')
            with np.load(p,allow_pickle=False) as z:world.append(z['gradient'])
            checks.append(dict(seed=row['seed'],history=h,sha256=record['sha256']))
        vectors.append(world)
    if len(vectors)!=16 or any(len(w)!=4 for w in vectors):raise RuntimeError('Expected16x4 stored gradients')
    result=dict(status='COMPLETE',products=j,**components(np.asarray(vectors)),gradients=checks,
        source_checkpoint_sha256=manifest['checkpoint_sha256'],source_manifest_sha256=sha(OUT/'manifest.json'),
        estimator_source_sha256=sha(Path(__file__)),bootstrap_retained_as_diagnostic=True,neural_evaluations_added=0,
        J3_gradient_multiplier=2 if j==3 else 1)
    dump(OUT/f'variance_components_J{j}.json',result);return result


def check():
    rng=np.random.default_rng(20270509);v=rng.normal(size=(16,4,7))+rng.normal(size=(16,1,7))*2
    result=components(v);means=v.mean(1);grand=means.mean(0)
    W=float(((v-means[:,None])**2).sum()/(16*3));B=float(((means-grand)**2).sum()/15-W/4)
    error=max(abs(result['B']-B),abs(result['W']-W))
    if error>1e-12*max(abs(B),abs(W),1):raise RuntimeError('Gram and direct ANOVA disagree')
    # Seeded Monte Carlo reference: trace B1, trace W.7. Report sampling SE;
    # the algebra/direct equality check above is the deterministic pass test.
    b=rng.normal(size=(5000,16,1,3))*np.sqrt([.5,.3,.2]);e=rng.normal(size=(5000,16,4,3))*np.sqrt([.2,.1,.4]);x=b+e
    means=x.mean(2);grand=means.mean(1);ww=((x-means[:,:,None])**2).sum((1,2,3))/(16*3)
    bb=((means-grand[:,None])**2).sum((1,2))/15-ww/4
    # Deliberately construct negativeB; the signed unbiased result must survive.
    residual=np.arange(4,dtype=float)-1.5;negative=components(np.broadcast_to(residual[None,:,None],(16,4,1)))
    if negative['B']>=0 or negative['predictions']['8']['preferred_grouping'] is not None:raise RuntimeError('Negative component was silently constrained')
    value=dict(status='PASS',Gram_vs_direct_max_absolute_error=error,Monte_Carlo_replicates=5000,
        B_known=1.,B_estimator_mean=float(bb.mean()),B_mean_MCSE=float(bb.std(ddof=1)/np.sqrt(5000)),
        W_known=.7,W_estimator_mean=float(ww.mean()),W_mean_MCSE=float(ww.std(ddof=1)/np.sqrt(5000)),
        negative_B_retained=negative['B'],negative_predicted_variance_not_sqrted=negative['predictions']['8']['one_world_relative_RMS_error'] is None,
        neural_evaluations_added=0)
    dump(OUT/'variance_components_cpu_check.json',value);return value


def main():
    if os.name=='nt':
        import ctypes
        api=ctypes.WinDLL('kernel32',use_last_error=True);api.GetCurrentProcess.restype=ctypes.c_void_p
        api.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
        if not api.SetPriorityClass(api.GetCurrentProcess(),0x40):raise ctypes.WinError(ctypes.get_last_error())
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--products',choices=('2','3','all'),default='all');a=p.parse_args()
    if a.check:print(json.dumps(check()));return
    if json.loads((OUT/'variance_components_cpu_check.json').read_text())['status']!='PASS':raise RuntimeError('Variance components CPU check required')
    for j in ((2,3) if a.products=='all' else (int(a.products),)):
        value=measure(j);print(json.dumps({k:v for k,v in value.items() if k not in ('gradients',)}))


if __name__=='__main__':main()
