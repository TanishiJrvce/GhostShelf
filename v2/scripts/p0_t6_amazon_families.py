"""Phase 0, Task 6: Amazon pack families, coverage, and the 200-family audit sheet.

Usage: python scripts/p0_t6_amazon_families.py [--sample N_ASINS]
Outputs: results/p0/amazon_pack_families/{families.parquet, product_map.parquet}, amazon_pack_coverage.json,
         results/p0/amazon_pack_audit_sheet.csv (200 families drawn with seed 20261208 for manual judgement)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qs.packs import parse_units  # noqa: E402

OUT = ROOT / "results" / "p0"
FAM = OUT / "amazon_pack_families"
FAM.mkdir(parents=True, exist_ok=True)
SEED = 20261208
AUDIT_SEED = int(sys.argv[sys.argv.index("--audit-seed") + 1]) if "--audit-seed" in sys.argv else SEED
t0 = time.time()
sample = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else None

L = pd.read_parquet(ROOT / "data" / "lines" / "amazon" / "lines.parquet",
                    columns=["buyer", "date", "product", "quantity", "price_paid", "title", "flag_outside_release_window"])
L = L[~L["flag_outside_release_window"]]          # the published release: 2018-2022
F = {"purchase_rows_2018_2022": int(len(L)), "households": int(L["buyer"].nunique())}

# a product (ASIN) is read from its most common title
t = L.groupby(["product", "title"], sort=False).size().rename("n").reset_index()
t = t.sort_values(["product", "n"], ascending=[True, False]).drop_duplicates("product")
if sample:
    t = t.sample(sample, random_state=SEED)
F["asins"] = int(len(t))
r = parse_units(t["title"].reset_index(drop=True))
prod = pd.concat([t.reset_index(drop=True)[["product", "title"]], r], axis=1)
F["parse_seconds"] = round(time.time() - t0, 1)
F["status_share_of_asins"] = prod["status"].value_counts(normalize=True).round(4).to_dict()

# purchases per product
pp = L.groupby("product").agg(purchases=("quantity", "size"), households=("buyer", "nunique"),
                              price_median=("price_paid", "median")).reset_index()
prod = prod.merge(pp, on="product", how="left")

# families: same key, at least two different unit counts among unambiguous listings
ok = prod[prod["status"].isin(["parsed", "assumed_single"]) & (prod["family_key"] != "")].copy()
# a listing with no pack word is not comparable with a bare-count listing (see qs/packs.py): drop such singles
has_count = ok.groupby("family_key")["kind"].transform(lambda k: k.isin(["count", "count_x_pack"]).any())
not_comparable = (ok["kind"] == "single") & has_count
F["singles_dropped_from_count_families"] = int(not_comparable.sum())
prod.loc[ok.index[not_comparable], "status"] = "single_not_comparable"
ok = ok[~not_comparable]
ok["unit_price_median"] = ok["price_median"] / ok["units"]
g = ok.groupby("family_key").agg(n_asins=("product", "size"), n_units=("units", "nunique"),
                                 units_min=("units", "min"), units_max=("units", "max"))
fam_keys = g[g["n_units"] >= 2].copy()
fam_keys["family_id"] = np.arange(1, len(fam_keys) + 1)
prod = prod.merge(fam_keys[["family_id", "n_units"]].reset_index(), on="family_key", how="left")
prod.loc[~prod["status"].isin(["parsed", "assumed_single"]), ["family_id", "n_units"]] = np.nan
# (a dropped single has the key of a family but is not a member of it)
prod.to_parquet(FAM / "product_map.parquet", index=False)
fam = fam_keys.reset_index()
fam.to_parquet(FAM / "families.parquet", index=False)

# coverage (on this ASIN set; the full run covers all ASINs)
inf = prod[prod["family_id"].notna()]
F["families"] = int(len(fam))
F["asins_in_families"] = int(len(inf))
F["purchases_in_families"] = int(inf["purchases"].sum())
F["purchases_total_on_asin_set"] = int(prod["purchases"].sum())
F["share_purchases_in_families"] = round(float(inf["purchases"].sum() / prod["purchases"].sum()), 4)
hh = L[L["product"].isin(inf["product"])]["buyer"].nunique()
F["households_with_a_family_purchase"] = int(hh)
F["share_households_in_families"] = round(float(hh / L["buyer"].nunique()), 4)
F["share_purchases_by_status"] = (prod.groupby("status")["purchases"].sum() / prod["purchases"].sum()).round(4).to_dict()
F["units_distribution_in_families"] = inf["units"].value_counts().head(12).to_dict()
F["families_by_n_asins"] = fam["n_asins"].describe().round(2).to_dict()
F["seconds_total"] = round(time.time() - t0, 1)

# ---------------------------------------------------------------- audit sheet
rng = np.random.default_rng(AUDIT_SEED)
pick = rng.choice(fam["family_id"].values, size=min(200, len(fam)), replace=False)
rows = []
for fid in sorted(pick):
    m = prod[prod["family_id"] == fid].sort_values(["units", "purchases"], ascending=[True, False])
    m = m.drop_duplicates("units")                     # one listing per distinct unit count
    for _, x in m.iterrows():
        rows.append(dict(family_id=int(fid), asin=x["product"], units_parsed=x["units"], status=x["status"],
                         purchases=int(x["purchases"]), title=str(x["title"])[:220]))
a = pd.DataFrame(rows)
a.to_csv(OUT / ("amazon_pack_audit_sheet_sample.csv" if sample else "amazon_pack_audit_sheet.csv"), index=False)
json.dump(F, open(OUT / ("amazon_pack_coverage_sample.json" if sample else "amazon_pack_coverage.json"), "w"), indent=1, default=str)
print(json.dumps(F, indent=1, default=str))
