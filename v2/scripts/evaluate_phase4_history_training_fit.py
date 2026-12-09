"""Evaluate cached training cohorts without generating targets or updating weights."""
import argparse
import json
import time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_runout_product import RunoutProductPolicy
from phase4_runout_supervision import history_loss, inference_metrics
from train_phase4_extended_runout import cohort, TRAIN_SEED


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--products',type=int,choices=[2,3],default=3)
    parser.add_argument('--blocks',type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    actor = RunoutProductPolicy(saved['width'])
    actor.load_state_dict(saved['state_dict'])
    blocks=args.blocks or int(saved['step'])//100
    if blocks<1:raise ValueError('No complete training block to evaluate.')
    output = rt.OUT / f'extended_runout_history/training_fit_{saved["step"]}_products{args.products}'
    output.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    rows = []
    for block in range(blocks):
        for index in range(4):
            seed = TRAIN_SEED + 100000 + block * 1000 + args.products*100 + index
            # Only already generated cohorts are permitted in this diagnostic.
            from train_phase4_extended_runout import data_hashes
            import hashlib
            spec = dict(seed=seed, products=args.products, paths=4, role='training_history', compact=False, source=data_hashes())
            digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
            if not (rt.DATA / 'extended_runout_history/training_history' / digest / 'data.pt').exists():
                raise FileNotFoundError('Expected cached training cohort: ' + digest)
            group = cohort(seed, args.products, 4, 'cpu', 'training_history')
            detail, exact, neural = history_loss(actor, group, 'cpu', chunk=32)
            row = inference_metrics(exact, neural, group)
            row['history_diagnostics'] = detail
            rows.append(row)
            rt.dump(output / f'world_{seed}.json', row)
            print(json.dumps(dict(worlds_done=len(rows), seed=seed, K_rms_displacement=row['rms_displacement'][1])), flush=True)
    em = np.mean([x['exact_mse'] for x in rows], axis=0)
    nm = np.mean([x['neural_mse'] for x in rows], axis=0)
    result = dict(checkpoint=args.checkpoint, step=saved['step'], products=args.products, training_worlds=len(rows), scope='Previously trained cached worlds; four exact histories each; CPU evaluation only',
                  worlds=rows, exact_rmse=np.sqrt(em).tolist(), neural_rmse=np.sqrt(nm).tolist(),
                  absolute_added_mse=(nm-em).tolist(), fractional_added_K_mse=float((nm[1]-em[1])/em[1]),
                  coverage90=np.mean([x['neural_coverage90'] for x in rows], axis=0).tolist(),
                  seconds=time.perf_counter()-start)
    rt.dump(output / 'summary.json', result)
    print(json.dumps({k:v for k,v in result.items() if k!='worlds'}), flush=True)


if __name__ == '__main__':
    main()
