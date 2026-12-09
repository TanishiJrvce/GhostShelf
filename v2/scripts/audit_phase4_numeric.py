"""CPU/GPU parity of the same saved value model; no parameter updates."""
import json,time
from pathlib import Path
import phase4_runtime as runtime
import torch
from phase4_joint_value import JointValue,upgrade_value_state,table_value,soft_policy_from_table
from phase4_joint import prepare
from phase4_value_worlds import ensure_consistent_worlds


def main():
    torch.set_num_threads(1);out=runtime.ROOT/'results/audit_p0_p4';records=[]
    saved=torch.load(runtime.OUT/'joint_value/revisions/value_v2/critic_best.pt',weights_only=True,map_location='cpu')
    cpu=JointValue(saved['width']);cpu.load_state_dict(upgrade_value_state(cpu,saved['state_dict']))
    gpu=JointValue(saved['width']).cuda();gpu.load_state_dict(cpu.state_dict())
    mode=dict(float32_matmul_precision=torch.get_float32_matmul_precision(),allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        torch=torch.__version__,device=torch.cuda.get_device_name())
    for j,index in ((2,3),(3,7)):
        stored=torch.load(runtime.DATA/'joint_value'/('critic_validation_'+str(j))/'dataset.pt',weights_only=True,map_location='cpu')
        w=ensure_consistent_worlds([stored['worlds'][index]])[0][0];cm=prepare(w);gm=prepare({k:v.cuda() for k,v in w.items()})
        cpu.zero_grad();gpu.zero_grad();cp,cl,_=soft_policy_from_table(cm,table_value(cpu,cm));gp,gl,_=soft_policy_from_table(gm,table_value(gpu,gm))
        target=soft_policy_from_table(cm,stored['targets'][index])[0].detach()
        clean_cpu=torch.where(torch.isfinite(cl),cl,torch.zeros_like(cl));clean_gpu=torch.where(torch.isfinite(gl),gl,torch.zeros_like(gl))
        (-(target*clean_cpu).sum(-1).mean()).backward();(-(target.cuda()*clean_gpu).sum(-1).mean()).backward()
        a=torch.cat([p.grad.reshape(-1).double() for p in cpu.parameters() if p.grad is not None]);b=torch.cat([p.grad.detach().cpu().reshape(-1).double() for p in gpu.parameters() if p.grad is not None])
        difference=(cp.detach()-gp.detach().cpu()).abs().sum(-1)/2
        record=dict(products=j,setting=index,mean_probability_tv=float(difference.mean()),max_state_probability_tv=float(difference.max()),
            gradient_relative_l2=float((a-b).norm()/a.norm().clamp(min=1e-30)),gradient_cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=0)))
        records.append(record);print(json.dumps(record),flush=True)
    result=dict(status='COMPLETE',gpu_training_steps=0,parameter_updates=0,mode=mode,records=records)
    (out/'cpu_gpu_numeric_parity.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
