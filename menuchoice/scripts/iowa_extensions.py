"""Iowa, beyond the control check: (1) MenuChoice's transfer over time (Design E), first half of 2023 to
second half; (2) price response and elasticity of order size by store type, each type fitted on its own
(Design D: no pooling), with types from the original study's T = 10 rule on each store's earlier orders.

    python scripts/iowa_extensions.py

Writes results/iowa_transfer.csv and results/iowa_store_types.csv.
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import gpu, pilot  # noqa: E402  (menuchoice loads pyarrow before torch)
from menuchoice.common_method import buyer_segments  # noqa: E402
from menuchoice.datasets import analysis_lines  # noqa: E402
from menuchoice.economics import exact_elasticity  # noqa: E402

OUT = Path(os.environ.get("MENUCHOICE_OUT", ROOT / "results"))
SMOKE = os.environ.get("MENUCHOICE_SMOKE") == "1"
A_GRID = [0.0, 0.02, 0.04, 0.08, 0.12]       # Iowa's alpha is near 0.1 (iowa_contrast.py)
MIN_PURCHASES = 20000                         # a store type is fitted only with enough purchases
t0 = time.time()
gpu.setup()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


lines, std, split = analysis_lines("iowa")
if SMOKE:
    lines = lines[lines["product_id"].isin(lines["product_id"].value_counts().index[:150])].reset_index(drop=True)
grid = pilot.make_grid(lines[lines["date"] < split])
log(f"Iowa A1: {len(lines):,} purchases; split {split.date()}; options 1..{grid.q_max} + tail to {grid.q_top:.0f}")

# (1) transfer over time
tr, est, n_test = pilot.holdout(lines, grid, a_grid=A_GRID, split_date=split)
tr["test_purchases_scored"] = n_test
tr.to_csv(OUT / "iowa_transfer.csv", index=False)
log("transfer, first half -> second half of 2023 (log-likelihood per purchase):\n" + tr.round(4).to_string(index=False))

# (2) store types, each fitted on its own
seg = buyer_segments(lines, std[~std["is_dup"]])["seg_T10"].to_numpy()
rows = []
for name in ["all stores"] + sorted(set(seg)):
    part = lines if name == "all stores" else lines[seg == name]
    if len(part) < (2000 if SMOKE else MIN_PURCHASES):
        log(f"{name}: {len(part):,} purchases, too few to fit on its own; skipped")
        continue
    menu, data, model, e = pilot.fit_pilot(part.reset_index(drop=True), grid, A_GRID)
    el = exact_elasticity(model, e["a_hat"])
    rows.append(dict(store_type=name, purchases=len(part), stores=part["buyer_id"].nunique(),
                     alpha=e["a_hat"], ll_gain_over_alpha0=e["ll_hat"] - e["ll"][0], **el))
    log(f"{name}: {rows[-1]}")
res = pd.DataFrame(rows)
res.to_csv(OUT / "iowa_store_types.csv", index=False)
log("Iowa price response by store type (T = 10 rule; each type fitted separately):\n" + res.round(4).to_string(index=False))
