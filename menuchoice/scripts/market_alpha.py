"""MenuChoice's price response (alpha) on a comparison market, with the shuffle placebo and, where the
market records buyer facts, each buyer group fitted on its own (Design D: no pooling).

    python scripts/market_alpha.py amazon [min_lines]     # consumer storefront; income and household groups
    python scripts/market_alpha.py austin [min_lines]     # public procurement

Identification is the same as everywhere: within each product, months whose price is above the
product's own average versus below (Mundlak within design). Amazon's prices move within product
(median coefficient of variation about 11%), so alpha is estimable there, but nearly all purchases are
single units, so the quantity margin is thin: a small alpha with a wide interval is the honest result.
Writes results/<dataset>_alpha.csv and <dataset>_alpha_groups.csv.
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
from menuchoice.choice import ChoiceModel, reprice  # noqa: E402
from menuchoice.datasets import BUYER_ATTRIBUTES, analysis_lines  # noqa: E402
from menuchoice.economics import exact_elasticity  # noqa: E402

OUT = Path(os.environ.get("MENUCHOICE_OUT", ROOT / "results"))
A_GRID = [0.0, 0.01, 0.02, 0.04, 0.08, 0.12]
MIN_GROUP = 5000
t0 = time.time()
gpu.setup()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


name = sys.argv[1]
min_lines = int(sys.argv[2]) if len(sys.argv) > 2 else None
lines, std, split = analysis_lines(name, min_lines=min_lines)
q = lines["quantity"]
log(f"{name}: {len(lines):,} purchases, {lines['product_id'].nunique():,} products, "
    f"{lines['buyer_id'].nunique():,} buyers; multi-unit share {(q > 1).mean():.3f}; min_lines {min_lines or 'default'}")
grid = pilot.make_grid(lines)
menu, data, model, e = pilot.fit_pilot(lines, grid, A_GRID)
el = exact_elasticity(model, e["a_hat"])
rows = [dict(metric="purchases", value=len(lines)), dict(metric="products", value=lines["product_id"].nunique()),
        dict(metric="multi-unit share", value=float((q > 1).mean())),
        dict(metric="alpha", value=e["a_hat"]),
        dict(metric="log-likelihood gain over alpha = 0", value=e["ll_hat"] - e["ll"][0]),
        dict(metric="interval (uncalibrated) lo", value=e["interval_uncalibrated"][0]),
        dict(metric="interval (uncalibrated) hi", value=e["interval_uncalibrated"][1])]
rows += [dict(metric=k, value=v) for k, v in el.items()]
rng = np.random.default_rng(0)
perm = data.cells.groupby(["product_id", "price_list"])["a_c"].transform(lambda x: rng.permutation(x.to_numpy()))
mp = ChoiceModel(reprice(data, menu, a_c=perm), within=True)
mp.fit_theta(float(np.median(A_GRID)))
ep = mp.estimate(A_GRID)
rows += [dict(metric="placebo alpha (monthly prices shuffled)", value=ep["a_hat"]),
         dict(metric="placebo log-likelihood gain over alpha = 0", value=ep["ll_hat"] - ep["ll"][0])]
res = pd.DataFrame(rows)
res.to_csv(OUT / f"{name}_alpha.csv", index=False)
log("price response and placebo:\n" + res.round(5).to_string(index=False))
del mp, model, data
gpu.release()

grp_rows = []
for col in [c for c in BUYER_ATTRIBUTES if c in lines.columns]:
    for g, part in lines.groupby(col):
        if len(part) < MIN_GROUP:
            log(f"{col}={g}: {len(part):,} purchases, too few; skipped")
            continue
        _, _, m, eg = pilot.fit_pilot(part.reset_index(drop=True), grid, A_GRID)
        grp_rows.append(dict(attribute=col, group=g, purchases=len(part), buyers=part["buyer_id"].nunique(),
                             alpha=eg["a_hat"], ll_gain_over_alpha0=eg["ll_hat"] - eg["ll"][0],
                             **exact_elasticity(m, eg["a_hat"])))
        log(f"{col}={g}: {grp_rows[-1]}")
        del m
        gpu.release()
if grp_rows:
    pd.DataFrame(grp_rows).to_csv(OUT / f"{name}_alpha_groups.csv", index=False)
    log("by buyer group:\n" + pd.DataFrame(grp_rows).round(4).to_string(index=False))
