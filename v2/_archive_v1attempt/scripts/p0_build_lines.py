"""Phase 0: build verified lines for all four markets and the cleaning waterfall (python scripts/p0_build_lines.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantsched.lines import build_all

wf = build_all()
print(wf.to_string(index=False))
