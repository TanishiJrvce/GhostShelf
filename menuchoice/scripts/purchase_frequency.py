"""The purchase-frequency margin on Online Retail II (see src/menuchoice/frequency.py).

    python scripts/purchase_frequency.py

1. Fit the pilot quantity model on all A1 purchases at the pilot's alpha (results/pilot_fit.csv).
2. Inclusive value of every product-month menu, actual and flattened.
3. Year-2 panel of registered buyers' year-1 products, months in which the buyer ordered anything.
4. lambda: effect of the inclusive value on the monthly ordering probability (pair + month effects),
   the same regression on the log price level (reduced form), and a placebo with inclusive values
   shuffled across months within each product.
5. Removing the discounts with and without the frequency response.
Writes results/frequency_estimates.csv and results/frequency_counterfactual.csv.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import gpu, pilot  # noqa: E402  (menuchoice loads pyarrow before torch)
from menuchoice.choice import ChoiceModel, build_cells  # noqa: E402
from menuchoice.frequency import cell_effects, combined_counterfactual, estimate, purchase_panel  # noqa: E402
from menuchoice.menu import fit_step_menu  # noqa: E402

OUT = Path(os.environ.get("MENUCHOICE_OUT", ROOT / "results"))
SMOKE = os.environ.get("MENUCHOICE_SMOKE") == "1"
t0 = time.time()
gpu.setup()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


fit = pd.read_csv(ROOT / "results" / "pilot_fit.csv").set_index("metric")["value"]
alpha = float(fit["a_hat"])
a1 = pilot.load_a1(ROOT / "data" / "raw" / "online_retail_II_raw.parquet")
if SMOKE:
    a1 = a1[a1["product_id"].isin(a1["product_id"].value_counts().index[:200])].reset_index(drop=True)
grid = pilot.make_grid(a1[a1["date"] < pilot.SPLIT_DATE])
menu = fit_step_menu(a1)
data = build_cells(a1, menu, grid)
model = ChoiceModel(data, within=True)
model.fit_theta(alpha)
log(f"quantity model fitted at alpha = {alpha:.4f} ({model.last_fit.message})")
eff = cell_effects(model, alpha)

panel = purchase_panel(a1, pilot.SPLIT_DATE)
log(f"panel: {len(panel):,} buyer-product-months, {panel['pair'].nunique():,} pairs, "
    f"{panel['buyer_id'].nunique():,} buyers; ordering rate {panel['buy'].mean():.4f}")
d, lam, se = estimate(panel, eff, "iv")
_, b_price, se_price = estimate(panel, eff, "a_c")
rng = np.random.default_rng(0)
prod = eff["cell"].str.split("|").str[0]
shuf = eff.assign(iv=eff.groupby(prod)["iv"].transform(lambda x: rng.permutation(x.to_numpy())))
_, lam_p, se_p = estimate(panel, shuf, "iv")
rows = [dict(metric="rows with a menu that month", value=len(d)),
        dict(metric="pairs", value=d["pair"].nunique()),
        dict(metric="monthly ordering rate", value=d["buy"].mean()),
        dict(metric="lambda: effect of inclusive value on P(order)", value=lam, se=se),
        dict(metric="reduced form: effect of log price level on P(order)", value=b_price, se=se_price),
        dict(metric="placebo lambda (inclusive values shuffled across months)", value=lam_p, se=se_p),
        dict(metric="alpha used", value=alpha)]
est = pd.DataFrame(rows)
est.to_csv(OUT / "frequency_estimates.csv", index=False)
log("frequency margin:\n" + est.round(5).to_string(index=False))
cf = combined_counterfactual(d, lam)
pd.DataFrame([cf]).to_csv(OUT / "frequency_counterfactual.csv", index=False)
log("removing the discounts, per buyer-product-month:\n" + pd.Series(cf).round(4).to_string())
