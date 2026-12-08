"""Design A, menu side: the menu network on a market, to see whether it finds a quantity menu.

    python scripts/control_menus.py austin     # contrast: negotiated contracts, weak schedule expected
    python scripts/control_menus.py amazon     # control: consumer list prices, no menu expected

Writes results/<dataset>_menu_breakpoints.csv and <dataset>_menu_types.csv (as iowa_contrast.py does
for Iowa). A step is "active" when the median product's step is at least 1%; on a control market every
step should be inactive, and anything else means the method invents discounts (or the market has a menu).
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import gpu  # noqa: E402  (menuchoice loads pyarrow before torch)
from menuchoice.datasets import analysis_lines  # noqa: E402
from menuchoice.menu_net import fit_menu  # noqa: E402

dataset = sys.argv[1]
OUT = Path(os.environ.get("MENUCHOICE_OUT", ROOT / "results"))
t0 = time.time()
gpu.setup()
lines, _, _ = analysis_lines(dataset, "A1")
print(f"[{time.time() - t0:5.0f}s] {dataset}: {len(lines):,} purchases, {lines['product_id'].nunique():,} products, "
      f"{lines['category'].nunique()} categories, price lists {sorted(lines['price_list'].unique())}", flush=True)
lm, types = fit_menu(lines, steps=3000, verbose=False)
bt = lm.breakpoints_table(lines=lines)
bt.to_csv(OUT / f"{dataset}_menu_breakpoints.csv", index=False)
types.to_csv(OUT / f"{dataset}_menu_types.csv", index=False)
pd.set_option("display.width", 200)
print(types.to_string(index=False))
print(bt.round(3).to_string(index=False))
print(f"[{time.time() - t0:5.0f}s] active steps: {int(bt['active'].sum())} of {len(bt)}", flush=True)
