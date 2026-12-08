"""Design C (as in the original brief): does the paper's decomposition identify the tier component when
the pricing structure is KNOWN?

Synthetic worlds are built on real Online Retail II structure (real products, months, price lists and
purchase counts per cell; a realistic value of quantity taken from the fitted pilot model). Only the
seller's menu and the buyers' price sensitivity are set by us:

    worlds: 1 no discounts | 2 between-tier steps | 3 between + within-tier | 4 segment menus | 5 seasonal
    buyers: alpha = 0 (ignore price) | alpha = 0.03 (respond, the pilot's estimate)

For each world the paper's analyses are run unchanged (L2, D2 tier share, share of price variance between
tiers w, small-line slope S1). Labelled as controlled methodological validation, never as evidence about
real retailers.

    python scripts/design_c_synthetic.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import pilot  # noqa: E402
from menuchoice.choice import ChoiceModel, build_cells  # noqa: E402
from menuchoice.menu import fit_step_menu, tier_of  # noqa: E402
from menuchoice.reduced_form import headline  # noqa: E402

import torch  # noqa: E402

OUT = ROOT / "results"
N_PRODUCTS = int(os.environ.get("DESIGN_C_PRODUCTS", "500"))
STEPS = np.array([0.0, -0.013, -0.032, -0.051, -0.107, -0.218])     # log-price steps by tier (pilot's median menu)
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


a1 = pilot.load_a1(ROOT / "data" / "raw" / "online_retail_II_raw.parquet")
keep = a1["product_id"].value_counts().index[:N_PRODUCTS]
lines = a1[a1["product_id"].isin(keep)].reset_index(drop=True)
grid = pilot.make_grid(lines)
menu = fit_step_menu(lines)
data = build_cells(lines, menu, grid)
base = ChoiceModel(data, within=True)
base.verbose = False
base.fit_theta(0.03)                                   # a realistic value of quantity f (phi, unit terms)
F = base.f_values(base.params).cpu().numpy() + base.log_w.cpu().numpy()   # cells x O, without any cost
cells = data.cells.copy()
cells["month"] = cells["cell"].str.split("|").str[1]
cells["q4"] = pd.PeriodIndex(cells["month"], freq="M").month.isin([10, 11, 12])
k = tier_of(grid.q)
pbar = menu.pbar.reindex(cells["product_id"]).to_numpy()
qi = np.round(grid.q)
log_tier_start = np.log(np.array([1, 2, 6, 12, 24, 100]))[k]
reg = cells["price_list"] == "registered"
a_reg_mean = cells["product_id"].map(cells[reg].groupby("product_id")["a_c"].mean()).fillna(
    cells.groupby("product_id")["a_c"].transform("mean")).to_numpy()
jump = np.random.default_rng(1).normal(0, 0.05, len(cells))


def menu_log_price(world):
    """cells x O log prices under a synthetic menu (the cell's real level a_c plus the world's steps)."""
    a = cells["a_c"].to_numpy()[:, None]
    guest = (cells["price_list"] == "guest").to_numpy()[:, None]
    if world == "1 no discounts":
        m = np.zeros((len(cells), len(grid.q)))
    elif world == "2 between-tier steps":
        m = np.broadcast_to(STEPS[k], (len(cells), len(grid.q)))
    elif world == "3 between + within-tier":
        m = np.broadcast_to(STEPS[k] - 0.03 * (np.log(grid.q) - log_tier_start), (len(cells), len(grid.q)))
    elif world == "4 segment menus":
        m = np.where(guest, 0.5 * STEPS[k][None, :], 1.5 * STEPS[k][None, :])
    elif world == "5 seasonal menus":
        m = np.where(cells["q4"].to_numpy()[:, None], 1.5 * STEPS[k][None, :], 0.75 * STEPS[k][None, :])
    elif world == "6 posted monthly prices (Iowa pattern)":
        # one price list, no quantity steps; each product's price level jumps between months around its
        # own mean (sd 5%), as the state's posted prices do. The guest premium is removed with the list.
        a = (a_reg_mean + jump)[:, None]
        m = np.zeros((len(cells), len(grid.q)))
    return a + m


rng = np.random.default_rng(0)
rows = []
WORLDS = ["1 no discounts", "2 between-tier steps", "3 between + within-tier", "4 segment menus", "5 seasonal menus",
          "6 posted monthly prices (Iowa pattern)"]
RECOVER = os.environ.get("MENUCHOICE_RECOVER", "1") == "1"
for world in WORLDS:
    logp = menu_log_price(world)
    cost = np.exp(logp) / pbar[:, None] * grid.q
    for alpha in (0.0, 0.03):
        U = F - alpha * cost
        P = np.exp(U - U.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        parts = []
        for c in range(len(cells)):
            draws = rng.choice(len(grid.q), size=int(cells["n"].iat[c]), p=P[c])
            q = np.where(qi[draws] > grid.q_max, np.clip(np.round(grid.q[draws]), grid.q_max + 1, grid.q_top), qi[draws])
            parts.append(pd.DataFrame({"cell": cells["cell"].iat[c], "product_id": cells["product_id"].iat[c],
                                       "price_list": cells["price_list"].iat[c], "quantity": q,
                                       "unit_price": np.exp(logp[c, draws] + rng.normal(0, 0.02, len(draws)))}))
        sim = pd.concat(parts, ignore_index=True)
        sim["date"] = pd.to_datetime(sim["cell"].str.split("|").str[1] + "-15")
        if world.startswith("6"):
            sim["price_list"] = "registered"                 # one price list in the Iowa pattern
            sim["cell"] = sim["cell"].str.rsplit("|", n=1).str[0] + "|registered"
        hl = {r["metric"]: r["value"] for r in headline(sim)}
        rec = {}
        if RECOVER:
            # MenuChoice (pilot structure) fitted to the simulated purchases: both stages re-run, alpha profiled
            sim["category"] = sim["product_id"].map(cells.groupby("product_id")["category"].first())
            _, _, _, e = pilot.fit_pilot(sim, grid, [0.0, 0.01, 0.02, 0.03, 0.04, 0.06])
            rec = dict(alpha_hat=e["a_hat"], ll_gain_over_alpha0=e["ll_hat"] - e["ll"][0])
        rows.append(dict(world=world, alpha=alpha,
                         L2_slope=hl["L2 slope (product x month FE)"],
                         tier_share_D2=hl["D2 schedule share of L2 slope"],
                         price_var_between_tiers_w=hl["D2 weight w (schedule share of price variance)"],
                         S1_small_line_slope=hl["S1 slope (lines qty <= 5, product x month FE)"],
                         L2b_slope_list_fixed=hl["L2b slope (product x month x price list FE)"],
                         w_list_fixed_D2b=hl["D2b weight w (schedule share of price variance)"],
                         tier_share_D2b=hl["D2b schedule share of L2 slope"], **rec))
        log(rows[-1])
res = pd.DataFrame(rows)
res.to_csv(OUT / "design_c_synthetic.csv", index=False)
pd.set_option("display.width", 220)
log("Design C: the paper's analyses on worlds with a KNOWN menu and KNOWN buyer response:\n" + res.round(4).to_string(index=False))
