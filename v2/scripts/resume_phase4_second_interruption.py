"""Resume saved Adam/RNG at275; no preflight repetition or model change."""
import subprocess,sys
import phase4_runtime as rt
from launch_phase4_second_minimal import OUT,supervise
if __name__=='__main__':
 log=(OUT/'resume_interruption.log').open('a')
 script="import sys,runpy;sys.path.insert(0,"+repr(str(rt.ROOT/'scripts'))+");from phase4_evaluation_journal import install;install();sys.argv="+repr([str(rt.ROOT/'scripts/train_phase4_posterior_kl_second.py'),'--stage','train','--resume'])+";runpy.run_path(sys.argv[0],run_name='__main__')"
 p=subprocess.Popen([sys.executable,'-c',script],stdout=log,stderr=subprocess.STDOUT)
 rt.dump(OUT/'parallel_status.json',dict(status='SECOND_TRAINING',pid=p.pid,resumed_from='latest saved checkpoint',replayed_unsaved_updates='only updates after last durable checkpoint',current_untouched=True))
 peak=supervise(p,'train')
