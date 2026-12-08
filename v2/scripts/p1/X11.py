"""Build exhibit X11 using shared cached Phase 1 inputs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_phase1 import main
if __name__=="__main__":
    sys.argv.extend(["--exhibit","X11"])
    main()
