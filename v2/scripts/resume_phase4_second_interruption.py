"""Resume saved Adam/RNG at275; no preflight repetition or model change."""
import subprocess,sys
import phase4_runtime as rt
from launch_phase4_second_minimal import OUT,supervise
if __name__=='__main__':
 log=(OUT/'resume_interruption.log').open('a')
 p=subprocess.Popen([sys.executable,str(rt.ROOT/'scripts/train_phase4_posterior_kl_second.py'),'--stage','train','--resume'],stdout=log,stderr=subprocess.STDOUT)
 rt.dump(OUT/'parallel_status.json',dict(status='SECOND_TRAINING',pid=p.pid,resumed_from=275,replayed_unsaved_updates='276-278',current_untouched=True))
 peak=supervise(p,'train')
