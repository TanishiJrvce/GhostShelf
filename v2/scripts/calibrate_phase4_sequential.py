"""Same hidden-stock recovery test for the sequential candidate, no relabeling.

An immutable local snapshot prevents evaluation from changing under training.
Use --snapshot to capture the current best. Subsequent dry/full stages always
load that exact file; earlier actor calibration remains untouched.
"""
import sys,hashlib
import phase4_runtime as rt
import torch
import calibrate_phase4_downstream as calibration
from phase4_sequential_actor import SequentialTripPolicy
from phase4_value_worlds import value_world
from phase4_joint import prepare,as_numpy_policy
from phase4_train_joint_value import control_target
from phase4_joint_value import soft_policy_from_table
from phase4_basket import take_world
from phase4_exact import build_mdp

OUT=rt.OUT/'sequential_calibration'
SNAPSHOT=OUT/'candidate.pt'


def models(device):
    saved=torch.load(SNAPSHOT,weights_only=True,map_location=device)
    actor=SequentialTripPolicy(saved['width']).to(device);actor.load_state_dict(saved['state_dict']);actor.eval()
    return actor,None


@torch.no_grad()
def policies(scenario,actor,critic,device):
    w=value_world([scenario],device,baseline='exact');m=prepare(w);target,_=control_target(m)
    p,_,_=soft_policy_from_table(m,target);pieces=[]
    expanded={k:v.expand(len(m['stocks']),*v.shape[1:]) for k,v in w.items()}
    for ids in torch.arange(len(m['stocks']),device=device).split(32):
        d=actor.distribution(take_world(expanded,ids),m['stocks'][ids],m['prices'][ids])
        pieces.append(actor.log_prob(d,m['actions'][None].expand(len(ids),-1,-1)))
    q=torch.cat(pieces).exp().reshape_as(p)
    pn,_=as_numpy_policy(m,p,scenario);qn,_=as_numpy_policy(m,q,scenario)
    return build_mdp(scenario),pn,qn


def fingerprints():
    paths=[SNAPSHOT,rt.ROOT/'scripts/phase4_sequential_actor.py',rt.ROOT/'scripts/calibrate_phase4_sequential.py',rt.ROOT/'scripts/calibrate_phase4_downstream.py']
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


if __name__=='__main__':
    if '--snapshot' in sys.argv:
        OUT.mkdir(parents=True,exist_ok=True)
        data=(rt.OUT/'sequential_conditional/best.pt').read_bytes()
        if SNAPSHOT.exists():raise RuntimeError('Preserve the existing candidate evaluation before replacing its snapshot.')
        SNAPSHOT.write_bytes(data);print('Saved immutable sequential evaluation snapshot.');sys.argv.remove('--snapshot')
    calibration.OUT=OUT;calibration.models=models;calibration.policies=policies;calibration.fingerprints=fingerprints
    calibration.main()
