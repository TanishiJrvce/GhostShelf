"""Gather every result into the paper's single results file, as the original study did
(final_numbers_long.csv: one row per number, with its source file and row id), and add the tier
sensitivity that links the original method to the model: the decomposition re-run with the menu
network's learned breaks as dataset-adaptive tiers.

    python scripts/collect_results.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results"

# 1) learned-break tiers (Approach 2 with the model's breaks), Online Retail II A1
bt_path = OUT / "full_menu_breakpoints_all.csv"
if bt_path.exists():
    from menuchoice import pilot  # noqa: E402
    from menuchoice.common_method import adaptive_tiers  # noqa: E402
    from menuchoice.reduced_form import add_features  # noqa: E402
    bt = pd.read_csv(bt_path)
    active = bt[bt["active"] & bt["group"].str.endswith("| registered")]
    col = "at_units" if "at_units" in active else "from_unit"
    breaks = sorted(set(int(b) for b in active[col].dropna() if b >= 2))
    if breaks:
        a1 = pilot.load_a1(ROOT / "data" / "raw" / "online_retail_II_raw.parquet")
        rows = adaptive_tiers(add_features(a1), breaks)
        pd.DataFrame(rows).assign(dataset="online_retail_ii").to_csv(OUT / "learned_break_tiers.csv", index=False)
        print("decomposition with the menu network's learned breaks as tiers:\n", pd.DataFrame(rows).round(4).to_string(index=False))

# 2) one long results file
SKIP = {"final_numbers_long.csv"}
long = []
for f in sorted(OUT.glob("*.csv")):
    if f.name in SKIP:
        continue
    try:
        d = pd.read_csv(f)
    except Exception as e:  # an unreadable file is reported, never silently skipped
        print(f"could not read {f.name}: {e}")
        continue
    d = d.reset_index().rename(columns={"index": "row_in_source"})
    id_cols = ["row_in_source"] + [c for c in d.columns if d[c].dtype == object]
    num_cols = [c for c in d.columns if c not in id_cols]
    if not num_cols:
        continue
    m = d.melt(id_vars=id_cols, value_vars=num_cols, var_name="quantity", value_name="value")
    m["label"] = m[[c for c in id_cols if c != "row_in_source"]].astype(str).agg(" | ".join, axis=1) \
        if len(id_cols) > 1 else ""
    m["source"] = f.name
    long.append(m[["source", "row_in_source", "label", "quantity", "value"]])
res = pd.concat(long, ignore_index=True)
res = res[res["value"].notna()]
res.insert(0, "row_id", np.arange(len(res)))
res.to_csv(OUT / "final_numbers_long.csv", index=False)
print(f"final_numbers_long.csv: {len(res):,} numbers from {res['source'].nunique()} result files")
