"""Freeze only the decoder mode that actually passes V1, with explicit scope."""
import hashlib,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import torch
import phase4_runtime as runtime
from phase4_single import SingleValue,tensors
from phase4_train_single import dataset,accuracy

BUNDLED=Path('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1207-868-0_26.1207.868.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe')


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    runtime.require_phase3()
    for name in ('reference_theory.json','single_v1.json','basket_v1.json','sequence_v1.json'):
        if json.loads((runtime.OUT/name).read_text())['status']!='PASS':raise RuntimeError('Cannot freeze: '+name)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    saved=torch.load(runtime.OUT/'single_decoder.pt',weights_only=True,map_location=device)
    network=SingleValue(saved['width']).to(device);network.load_state_dict(saved['state_dict'])
    score=accuracy(network,tensors(dataset('single_final_test_v3',512,39471),device),saved['refinement_steps'])
    if not score['passed']:raise RuntimeError('Current single weights do not reproduce probability V1.')
    basket=json.loads((runtime.OUT/'basket_v1.json').read_text());seq=json.loads((runtime.OUT/'sequence_v1.json').read_text())
    weights={p:digest(runtime.OUT/p) for p in ('single_decoder.pt','basket_decoder.pt')}
    manifest=dict(status='FROZEN_VALIDATED_DOMAIN',utc=datetime.now(timezone.utc).isoformat(),weights_sha256=weights,
        single_refinement_steps=saved['refinement_steps'],basket_refinement_steps=basket['selected_refinement_steps'],
        single_probability_v1=score,basket_probability_v1=basket['refined'],sequence_v1=seq['status'],
        real_purchase_rows_used=0,trained_in_simulation_only=True,
        validated_domain=dict(single_products=1,single_capacity=[4,12],basket_products=[2,3],basket_capacity=[2,4]),
        raw_basket_actor_passed=basket['raw_actor']['passed'],
        limitation='Scalable raw actor fails V1. Joint small-basket refinement passes; larger-basket accuracy is unestablished. Do not use raw actor for full-market inference as validated.',
        architecture='Frozen neural economic value/policy warm starts plus differentiable model-based soft policy evaluation and improvement.',
        environment=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
            device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'),
        phase3_manifest_sha256=digest(runtime.ROOT/'results/p3/run_manifest.json'),
        code_sha256={p:digest(runtime.ROOT/'scripts'/p) for p in ('phase4_runtime.py','phase4_exact.py','phase4_scenarios.py',
            'phase4_single.py','phase4_basket.py','phase4_joint.py','phase4_worlds.py','phase4_decoder.py')},
        evidence_sha256={p:digest(runtime.OUT/p) for p in ('reference_theory.json','single_v1.json','basket_v1.json','sequence_v1.json')})
    runtime.dump(runtime.OUT/'frozen_decoder.json',manifest)
    result=subprocess.run([str(BUNDLED),str(runtime.ROOT/'scripts/phase4_report.py')],capture_output=True,text=True)
    (runtime.OUT/'report_render.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:raise RuntimeError('Phase 4 report rendering failed; see report_render.log')
    # Exercise the public loader and input-gradient path before delivery.
    from phase4_decoder import FrozenDecoder
    decoder=FrozenDecoder('cpu');small={k:v[:2] for k,v in dataset('single_final_test_v3',512,39471).items()}
    batch=tensors(small);batch['context']=batch['context'].clone().requires_grad_(True)
    query=torch.tensor([[.25],[.75]],requires_grad=True)
    answer=decoder.single_tensor(batch,query);answer['probabilities'].square().sum().backward()
    if not torch.isfinite(batch['context'].grad).all() or not torch.isfinite(query.grad).all():raise RuntimeError('Frozen API gradients are not finite.')
    runtime.dump(runtime.OUT/'frozen_api_smoke.json',dict(status='PASS',weights_verified=True,continuous_stock_gradient_finite=True,
        context_gradient_finite=True,weights_frozen=all(not p.requires_grad for n in (decoder.single,decoder.actor) for p in n.parameters())))
    return manifest
