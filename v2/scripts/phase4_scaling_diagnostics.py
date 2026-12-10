"""Read-only detailed input/clamp checks for isolated scaling experiments."""
import json
import torch
from phase4_scaling_copies import OUT,make,ScaledLinear
from phase4_overfit_sweep_data import prepare,predictions
import phase4_runtime as rt


def coordinates(x):
    x=x.double()
    return [dict(coordinate=i,min=float(c.min()),median=float(c.median()),max=float(c.max()),std=float(c.std(correction=0))) for i,c in enumerate(x.T)]


@torch.no_grad()
def main():
    torch.set_num_threads(1);data=prepare();fields=data['fields'];actor,_=make('baseline');second=[]
    hook=actor.phi[2].register_forward_pre_hook(lambda m,a:second.append(a[0].detach()))
    baseline=predictions(actor,data);hook.remove()
    x=torch.cat([second[j][:,j][fields['pmask'][:,j]] for j in range(3)])
    path=OUT/'step1_architecture_inputs.json';report=json.loads(path.read_text());report['inputs']['phi_second_hidden']=coordinates(x)
    rt.dump(path,report)
    copies=[]
    for folder in sorted(OUT.glob('2*_lr*')):
        config=json.loads((folder/'configuration.json').read_text());variant=config['variant']
        for checkpoint in sorted(folder.glob('checkpoint_*.pt')):
            state=torch.load(checkpoint,weights_only=True,map_location='cpu');actor,_=make(variant)
            actor.load_state_dict(state['state_dict']);captured={};hooks=[]
            for name,module in actor.named_modules():
                if isinstance(module,ScaledLinear):
                    captured[name]=[]
                    hooks.append(module.register_forward_pre_hook(lambda m,a,n=name:captured[n].append(a[0].detach())))
            predictions(actor,data)
            for hook in hooks:hook.remove()
            measurements={}
            for name,values in captured.items():
                if name=='head.0':value=values[0][fields['gmask']]
                elif name=='phi.0':value=torch.cat([values[j][:,j][fields['pmask'][:,j]] for j in range(3)])
                else:value=values[0].reshape(-1,3)
                module=dict(actor.named_modules())[name]
                outside=(value<module.low)|(value>module.high)
                measurements[name]=dict(clipped_coordinate_fraction=float(outside.double().mean()),
                    clipped_input_vector_fraction=float(outside.any(-1).double().mean()),
                    min=float(value.min()),max=float(value.max()))
            copies.append(dict(run=folder.name,step=state['step'],clamping=measurements))
    rt.dump(OUT/'posthoc_clamping.json',dict(status='COMPLETE',fixed64_only=True,rows=copies))
    print(json.dumps(dict(input_coordinates=len(report['inputs']['phi_second_hidden']),copy_checkpoints=len(copies))),flush=True)


if __name__=='__main__':main()
