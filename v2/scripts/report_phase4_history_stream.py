"""Report selected checkpoints from the completed controlled history pilot."""
import json
import numpy as np
import torch
import phase4_runtime as rt


def main():
    root=rt.OUT/'history_stream_v1';manifest=json.loads((root/'manifest.json').read_text())
    if manifest['status']!='COMPLETE':raise RuntimeError('Wait for both actors and all blocks to finish.')
    history=json.loads((root/'history.json').read_text());result={}
    for name in ('runout','sequential'):
        chosen=torch.load(root/(name+'_best.pt'),weights_only=True,map_location='cpu')
        before=next(r['selection'] for r in history if r['actor']==name and r['step']==0)
        after=chosen['selection'];stages=[]
        for label,selection in (('before',before),('selected',after)):
            summary={}
            for j in (2,3):
                rows=[r for r in selection['worlds'] if r['products']==j]
                e=np.mean([r['exact_mse'] for r in rows],0);n=np.mean([r['neural_mse'] for r in rows],0)
                summary[str(j)]=dict(exact_rmse=np.sqrt(e).tolist(),neural_rmse=np.sqrt(n).tolist(),
                    absolute_added_mse=(n-e).tolist(),fractional_added_mse=[float((b-a)/a) if a>1e-12 else None for a,b in zip(e,n)],
                    coverage90=np.mean([r['neural_coverage90'] for r in rows],0).tolist(),
                    exact_interval_width=np.mean([r['exact_interval_width'] for r in rows],0).tolist(),
                    neural_interval_width=np.mean([r['neural_interval_width'] for r in rows],0).tolist(),
                    rms_displacement=np.sqrt(np.mean(np.square([r['rms_displacement'] for r in rows]),0)).tolist())
            stages.append(dict(stage=label,selection_score=selection['selection_rms_displacement_in_grid_spans'],by_products=summary,
                               per_world=selection['worlds']))
        result[name]=dict(selected_step=chosen['step'],comparison=stages)
    report=dict(status='MEASURED',training_updates_per_actor=20,selection_worlds=4,histories_per_selection_world=8,
                parameter_order=['product_1_consumption','K'],final_worlds_used=False,decoder_frozen=False,
                note='Selection comparison only; not final recovery. Small objective-only pilot does not establish that the objective is sufficient or ineffective at larger budgets.',by_actor=result)
    rt.dump(root/'selection_summary.json',report)
    print(json.dumps({name:dict(selected_step=r['selected_step'],before=r['comparison'][0]['selection_score'],after=r['comparison'][1]['selection_score'],
        K_added_mse={j:g['fractional_added_mse'][1] for j,g in r['comparison'][1]['by_products'].items()},
        K_coverage={j:g['coverage90'][1] for j,g in r['comparison'][1]['by_products'].items()}) for name,r in result.items()},indent=2))


if __name__=='__main__':main()
