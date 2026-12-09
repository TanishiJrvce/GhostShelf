"""Design A: the same method on Iowa Liquor Sales 2023, a market with posted prices and NO bulk-discount menu.

What it should show, if MenuChoice works:
* the original study's tier decomposition finds almost no "schedule" share (there is no menu);
* the menu network learns steps of about zero (it does not invent discounts);
* the within-design alpha is estimated from the state's month-to-month posted price changes, a
  replication of the price-response estimate in a different market, and passes the same placebo.

    python scripts/iowa_contrast.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import gpu  # noqa: E402  (menuchoice loads pyarrow before torch)
from menuchoice.adapters import iowa  # noqa: E402
from menuchoice.choice import ChoiceModel, OptionGrid, build_cells, reprice  # noqa: E402
from menuchoice.menu import cell_key, fit_step_menu  # noqa: E402
from menuchoice.menu_net import fit_menu  # noqa: E402
from menuchoice.reduced_form import headline  # noqa: E402
from menuchoice.versions import build_versions  # noqa: E402

OUT = ROOT / "results"
RAW = ROOT / "data" / "raw" / "iowa2023.zip"
SMOKE = os.environ.get("MENUCHOICE_SMOKE") == "1"
A_GRID = [0.0, 0.01, 0.02, 0.04, 0.08]
t0 = time.time()
gpu.setup()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


raw = iowa.load_raw(RAW)
cleaned, waterfall = iowa.clean(raw)
waterfall.to_csv(OUT / "iowa_waterfall.csv", index=False)
log("cleaning waterfall:\n" + waterfall.to_string(index=False))
std = iowa.to_standard(cleaned)
cat = std.groupby("product_id")["category"].first()
a1 = build_versions(std)["A1"]                     # same rules as Online Retail II: dedupe, sum per order x item
a1["category"] = a1["product_id"].map(cat)
if SMOKE:
    a1 = a1[a1["product_id"].isin(a1["product_id"].value_counts().index[:150])].reset_index(drop=True)
a1["cell"] = cell_key(a1)
log(f"Iowa purchases (store-day x item): {len(a1):,}; items {a1['product_id'].nunique():,}; stores {a1['buyer_id'].nunique():,}")

# 1) the original study's reduced-form analyses
hl = pd.DataFrame(headline(a1))
hl.to_csv(OUT / "iowa_reduced_form.csv", index=False)
log("original study's analyses on Iowa:\n" + hl.round(4).to_string(index=False))

# 2) the menu network: does it invent discounts where there are none?
lm, types = fit_menu(a1, steps=300 if SMOKE else 3000, verbose=False)
bt = lm.breakpoints_table(lines=a1)
bt.to_csv(OUT / "iowa_menu_breakpoints.csv", index=False)
types.to_csv(OUT / "iowa_menu_types.csv", index=False)
log("menu network on Iowa (expected: steps near zero):\n" + bt.round(3).to_string(index=False))

# 3) the within-design alpha, with each item's case-size term
q = a1["quantity"]
grid = OptionGrid.build(int(np.ceil(q.quantile(0.995))), float(np.ceil(q.quantile(0.9999))))
menu = fit_step_menu(a1)
data = build_cells(a1, menu, grid)
m = ChoiceModel(data, within=True)
m.fit_theta(0.02)
est = m.estimate(A_GRID)
log(f"Iowa alpha {est['a_hat']:.4f}; profile ll - max: "
    + ", ".join(f"{a:g}: {l - est['ll_hat']:.1f}" for a, l in zip(est["grid"], est["ll"])))
rows = [dict(metric="alpha", value=est["a_hat"]),
        dict(metric="log-likelihood gain over alpha = 0", value=est["ll_hat"] - est["ll"][0]),
        dict(metric="cells", value=len(data.cells)), dict(metric="purchases", value=m.N),
        dict(metric="option cap q_max", value=grid.q_max)]

# 4) placebo: shuffle each item's monthly price levels; alpha should collapse
rng = np.random.default_rng(0)
perm = data.cells.groupby(["product_id", "price_list"])["a_c"].transform(lambda x: rng.permutation(x.to_numpy()))
mp = ChoiceModel(reprice(data, menu, a_c=perm), within=True)
mp.fit_theta(0.02)
ep = mp.estimate(A_GRID)
rows += [dict(metric="placebo alpha (monthly prices shuffled)", value=ep["a_hat"]),
         dict(metric="placebo log-likelihood gain over alpha = 0", value=ep["ll_hat"] - ep["ll"][0])]
res = pd.DataFrame(rows)
res.to_csv(OUT / "iowa_alpha.csv", index=False)
log("Iowa price response and placebo:\n" + res.round(5).to_string(index=False))
