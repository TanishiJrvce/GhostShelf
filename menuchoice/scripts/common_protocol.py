"""Run the original study's full methodology (common protocol) on one dataset.

    python scripts/common_protocol.py online_retail_ii A0     # the original paper's version (regression check)
    python scripts/common_protocol.py online_retail_ii A1     # main version
    python scripts/common_protocol.py iowa
    python scripts/common_protocol.py austin
    python scripts/common_protocol.py amazon

Writes results/protocol_<dataset>_<version>_{slopes,decomposition,prediction,ablations}.csv
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import common_method as cm  # noqa: E402  (menuchoice loads pyarrow first)
from menuchoice.datasets import MIN_LINES as MIN_LINES_BY_DATASET, buyer_attributes, load_standard  # noqa: E402
from menuchoice.versions import build_versions  # noqa: E402

OUT = ROOT / "results"
dataset = sys.argv[1]
version = sys.argv[2] if len(sys.argv) > 2 else "A1"
SMOKE = os.environ.get("MENUCHOICE_SMOKE") == "1"
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


std, split, home = load_standard(dataset)
cat = std.groupby("product_id")["category"].first()
MIN_LINES = MIN_LINES_BY_DATASET[dataset]
v = build_versions(std, min_lines=MIN_LINES)
lines = v[version].copy()
lines["category"] = lines["product_id"].map(cat)
attrs = buyer_attributes(dataset)                    # e.g. Amazon shoppers' income and household size
if attrs is not None:
    lines = lines.join(attrs, on="buyer_id")
if SMOKE:
    lines = lines[lines["product_id"].isin(lines["product_id"].value_counts().index[:200])].reset_index(drop=True)
history = std[~std["is_dup"]] if version != "A2" else std
log(f"{dataset} {version}: {len(lines):,} lines, {lines['product_id'].nunique():,} products (active: >= {MIN_LINES} lines)")
slopes, dec, pred, abl = cm.run_protocol(lines, history, split, dataset, home_market=home)
tag = f"{dataset}_{version}"
for name, df in [("slopes", slopes), ("decomposition", dec), ("prediction", pred), ("ablations", abl)]:
    df.to_csv(OUT / f"protocol_{tag}_{name}.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 80)
keep = [c for c in ["spec", "beta", "se_cluster", "n", "wald_stat", "p_value"] if c in slopes]
log("slopes:\n" + slopes[keep].round(4).to_string(index=False))
log("decomposition:\n" + dec[["metric", "value", "spec"]].round(4).to_string(index=False) if "spec" in dec else dec.round(4).to_string())
if len(pred):
    log("prediction (Year2):\n" + pred.round(4).to_string(index=False))
log("Design B ablations:\n" + abl.to_string(index=False))
