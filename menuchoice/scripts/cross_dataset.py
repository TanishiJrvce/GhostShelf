"""Design A / E: one comparison table across markets that set prices differently, with tests of
differences between dataset-specific estimates. No pooling (Design D): every number is estimated within
its own dataset; differences are tested as independent estimates, z = (b1 - b2) / sqrt(se1^2 + se2^2).

    python scripts/cross_dataset.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
REGIMES = {"online_retail_ii_A1": "wholesaler: bulk-discount menu + guest price list",
           "city_of_austin_po_A1": "public procurement: negotiated contracts",
           "austin_A1": "public procurement: negotiated contracts",
           "iowa_A1": "state-posted prices, changed monthly; no menu",
           "amazon_A1": "consumer storefront; mostly single units"}
METRICS = {"L2 slope (product x month FE)": "L2 slope",
           "L2b slope (product x month x price list FE)": "L2b slope (price list fixed)",
           "S1 slope (lines qty <= 5, product x month FE)": "S1 small-line slope",
           "D2 weight w (schedule share of price variance)": "w: price variance between tiers (price lists pooled)",
           "D2b weight w (schedule share of price variance)": "w with price list fixed: the menu's signal",
           "D2 schedule share of L2 slope": "tier share of L2 slope (D2)",
           "D2b schedule share of L2 slope": "tier share, price list fixed (D2b)",
           "D2 tier price vs tier 1, % (tier 2-5)": "price at 2-5 units vs 1, %",
           "D2 tier price vs tier 1, % (tier 24-99)": "price at 24-99 units vs 1, %",
           "D2 tier price vs tier 1, % (tier 100+)": "price at 100+ units vs 1, %"}

tables = {}
for f in sorted(OUT.glob("protocol_*_A1_decomposition.csv")):
    tag = f.name.replace("protocol_", "").replace("_decomposition.csv", "")
    d = pd.read_csv(f)
    d = d[d["metric"].isin(METRICS)].drop_duplicates("metric")
    tables[tag] = d.set_index("metric")[["value", "se_cluster", "n"]]
if not tables:
    sys.exit("no protocol results yet")

rows = []
for m, label in METRICS.items():
    r = {"statistic": label}
    for tag, t in tables.items():
        if m in t.index:
            v, se = t.loc[m, "value"], t.loc[m, "se_cluster"]
            r[tag] = f"{v:.3f}" + (f" ({se:.3f})" if pd.notna(se) else "")
    rows.append(r)
comp = pd.DataFrame(rows)
regime = {"statistic": "price-setting regime", **{t: REGIMES.get(t, "") for t in tables}}
lines = {"statistic": "lines", **{t: f"{int(tables[t]['n'].max()):,}" for t in tables}}
comp = pd.concat([pd.DataFrame([regime, lines]), comp], ignore_index=True)
comp.to_csv(OUT / "cross_dataset_comparison.csv", index=False)

tests = []
for m in ["L2 slope (product x month FE)", "L2b slope (product x month x price list FE)",
          "S1 slope (lines qty <= 5, product x month FE)"]:
    for a, b in itertools.combinations(tables, 2):
        ta, tb = tables[a], tables[b]
        if m in ta.index and m in tb.index:
            b1, s1, b2, s2 = ta.loc[m, "value"], ta.loc[m, "se_cluster"], tb.loc[m, "value"], tb.loc[m, "se_cluster"]
            z = (b1 - b2) / np.sqrt(s1 ** 2 + s2 ** 2)
            tests.append(dict(statistic=METRICS[m], dataset_1=a, dataset_2=b, estimate_1=b1, estimate_2=b2,
                              difference=b1 - b2, z=z, p_value=2 * norm.sf(abs(z))))
tests = pd.DataFrame(tests)
tests.to_csv(OUT / "cross_dataset_difference_tests.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print("Cross-market comparison (estimate, clustered SE):\n" + comp.to_string(index=False))
print("\nTests of differences between datasets (independent estimates):\n" + tests.round(4).to_string(index=False))
