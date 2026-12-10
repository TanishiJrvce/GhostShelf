"""CPU test: restart reuse, unchanged results and changed-weight invalidation."""
import tempfile,json
from pathlib import Path
import torch
from phase4_evaluation_journal import wrap
calls=0
def callback(actor,group,device,chunk=32):
 global calls
 calls+=1
 return torch.tensor(3.,dtype=torch.float64),dict(metric=3.,seed=group['seed'])
def evaluate(fn,actor,group):
 step=25;mode='heldout156'
 return fn(actor,group,'cpu',chunk=32)
with tempfile.TemporaryDirectory() as folder:
 actor=torch.nn.Linear(1,1);group=dict(seed=17,histories=8,products=3,coordinates=[[.5],[0.,1.]])
 first=evaluate(wrap(callback,lambda:Path(folder)),actor,group)
 resumed=evaluate(wrap(callback,lambda:Path(folder)),actor,group)
 assert calls==1 and torch.equal(first[0],resumed[0]) and first[1]==resumed[1]
 with torch.no_grad():actor.weight.add_(1)
 evaluate(wrap(callback,lambda:Path(folder)),actor,group)
 assert calls==2 and len(list(Path(folder).rglob('*.pt')))==2
 print(json.dumps(dict(status='PASS',restart_reuses_completed_world=True,changed_weights_invalidate=True,metrics_identical=True)))
saved=[]
def save(actor,optimizer,rng,current,config,best,exposures):saved.append((current,actor.weight.detach().clone()))
def main():
 from phase4_evaluation_journal import install
 install()
 actor=torch.nn.Linear(1,1);optimizer=torch.optim.Adam(actor.parameters(),lr=.01)
 rng=None;current=276;config={};best=None;exposures={}
 before=actor.weight.detach().clone();actor(torch.ones(1,1)).sum().backward();optimizer.step()
 assert len(saved)==1 and saved[0][0]==276 and not torch.equal(before,saved[0][1])
 print('PASS: completed Adam update is checkpointed through PyTorch profiler wrapper')
main()
