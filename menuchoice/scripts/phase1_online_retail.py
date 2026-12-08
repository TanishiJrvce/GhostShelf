"""Phase 1 + 2 for Online Retail II.

raw file -> cleaning waterfall -> standard format -> data versions A0/A1/A2
-> the original study's headline numbers on each version -> results/reduced_form_versions.csv (collect_results.py builds final_numbers_long.csv)

Run from the menuchoice folder:  python scripts/phase1_online_retail.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice.adapters import online_retail  # noqa: E402
from menuchoice.reduced_form import headline  # noqa: E402
from menuchoice.versions import build_versions  # noqa: E402

RAW = ROOT / "data" / "raw" / "online_retail_II_raw.parquet"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

raw = online_retail.load_raw(RAW)
cleaned, waterfall = online_retail.clean(raw)
waterfall.to_csv(OUT / "waterfall_online_retail_ii.csv", index=False)
print(waterfall.to_string(index=False))

std = online_retail.to_standard(cleaned)
versions = build_versions(std)

rows = []
for name, df in versions.items():
    vt = pd.DataFrame({"version": name, "metric": ["choices", "units", "spend"],
                       "value": [len(df), df["quantity"].sum(), df["spend"].sum()]})
    rows.append(vt)
    hl = pd.DataFrame(headline(df))
    hl.insert(0, "version", name)
    rows.append(hl)
    print(f"\n=== {name} ===")
    print(hl.drop(columns="version").to_string(index=False))

res = pd.concat(rows, ignore_index=True)
res.insert(0, "dataset", online_retail.DATASET)
res["source"] = "scripts/phase1_online_retail.py"
res.to_csv(OUT / "reduced_form_versions.csv", index_label="row_id")
print(f"\nwrote {OUT / "reduced_form_versions.csv"} ({len(res)} rows)")
