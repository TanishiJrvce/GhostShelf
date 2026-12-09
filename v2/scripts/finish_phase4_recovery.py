"""Run immutable-checkpoint recovery only after training actually completes."""
import json,os,shutil,subprocess,sys,time
import phase4_runtime as rt

folder=rt.OUT/'matched_conditional_corrected';output=folder/'recovery_workflow.json'
state=dict(status='WAITING_FOR_TRAINING',training_manifest=str((folder/'train_manifest.json').relative_to(rt.ROOT)))
rt.dump(output,state)
try:
    while True:
        manifest=json.loads((folder/'train_manifest.json').read_text())
        if manifest['status']=='COMPLETE':break
        if manifest['status']!='RUNNING':raise RuntimeError('Training stopped: '+manifest['status']+' '+manifest.get('error',''))
        time.sleep(10)
    state['status']='RECOVERY_RUNNING';rt.dump(output,state)
    tag='cuda_resume_1000';evaluation=rt.OUT/('sequential_calibration_matched_'+tag)
    common=[sys.executable,str(rt.ROOT/'scripts/calibrate_phase4_sequential.py'),'--source','matched','--tag',tag]
    flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    subprocess.run(common+['--snapshot','--stage','dry','--device','cpu','--paths','8'],cwd=rt.ROOT.parent,check=True,creationflags=flags)
    subprocess.run(common+['--stage','full','--device','cuda','--worlds','8','--paths','64'],cwd=rt.ROOT.parent,check=True,creationflags=flags)
    shutil.copy2(rt.OUT/'downstream_calibration/real_resolution_full.json',evaluation/'real_resolution_full.json')
    subprocess.run([sys.executable,str(rt.ROOT/'scripts/report_phase4_downstream.py'),'--stage','full','--directory',str(evaluation),
        '--document','phase4_sequential_downstream_accuracy.md'],cwd=rt.ROOT.parent,check=True,creationflags=flags)
    state.update(status='RECOVERY_MEASURED',evaluation=str(evaluation.relative_to(rt.ROOT)),decoder_frozen=False)
except BaseException as error:state.update(status='FAILED',error=str(error));raise
finally:rt.dump(output,state)
