"""Recover an interrupted selection from durable400; do not retrain original."""
import argparse,json,time
import torch
import phase4_runtime as rt
import train_phase4_extended_runout as base
from phase4_runout_product import RunoutProductPolicy
from phase4_io import save_torch
def main():
 from phase4_evaluation_journal import install
 install()
 torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
 out=rt.OUT/'posterior_kl_history';base.OUT=out
 state=torch.load(out/'checkpoints/step_000400.pt',weights_only=True,map_location='cuda')
 actor=RunoutProductPolicy(state['width']).to('cuda');actor.load_state_dict(state['state_dict'])
 complete=out/'selection/step_000400.json'
 score=json.loads(complete.read_text()) if complete.exists() else base.selection(actor,argparse.Namespace(selection_worlds=32,selection_histories=8,device='cuda',chunk=32),400)
 rank=(not score['primary_gate_passed'],score['fidelity_score']);best=state.get('best')
 if best is None or rank<tuple(best):state['best']=rank;save_torch(out/'best.pt',state)
 manifest=json.loads((out/'train_manifest.json').read_text());manifest.update(status='COMPLETE',step=400,selection_recovered_after_process_exit=True)
 rt.dump(out/'train_manifest.json',manifest);print(json.dumps(score['by_products']),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  p=rt.OUT/'posterior_kl_history/train_manifest.json';d=json.loads(p.read_text());d.update(status='FAILED',error=str(e));rt.dump(p,d);raise
