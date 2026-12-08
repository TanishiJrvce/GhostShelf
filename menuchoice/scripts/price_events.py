"""Model-free price-level event study on one market (see src/menuchoice/events.py).

    python scripts/price_events.py online_retail_ii | iowa | austin | amazon

Writes results/<dataset>_events.csv and <dataset>_events_elasticity.csv.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import events  # noqa: E402
from menuchoice.datasets import analysis_lines  # noqa: E402
from menuchoice.menu import fit_step_menu  # noqa: E402

OUT = Path(os.environ.get("MENUCHOICE_OUT", ROOT / "results"))
t0 = time.time()
name = sys.argv[1]
LEVEL = sys.argv[2] if len(sys.argv) > 2 else "cell"      # "cell": a_c; "posted": modal posted price
lines, _, _ = analysis_lines(name)
menu = fit_step_menu(lines)
levels = events.posted_levels(lines) if LEVEL == "posted" else menu.cell_levels(lines)
panel = events.series_panel(lines, levels)
name = name if LEVEL == "cell" else f"{name}_{LEVEL}"
print(f"[{time.time()-t0:4.0f}s] {name}: {len(panel):,} series-months, {panel['series'].nunique():,} series", flush=True)
res = events.run(panel)
res.to_csv(OUT / f"{name}_events.csv", index=False)
el = events.implied_elasticity(res)
el.to_csv(OUT / f"{name}_events_elasticity.csv", index=False)
show = res[res["k"].isin([-3, -2, 0, 1, 2])].pivot_table(index=["kind", "outcome"], columns="k", values="coef")
print(show.round(4).to_string(), flush=True)
print(res.groupby("kind")[["events", "control_windows"]].first().to_string(), flush=True)
print("implied elasticities at k = 0:\n" + el.round(4).to_string(index=False), flush=True)
