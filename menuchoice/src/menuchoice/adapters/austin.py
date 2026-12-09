"""City of Austin purchase-order lines (Socrata 3ebq-e9iz, 2021 onwards): raw CSV -> standard format.

Domain choices (public procurement):
* product = commodity code + unit of measure + normalised item description: the commodity code alone is a
  category, and treating it as a product mixes different items (the audit showed the tier gap inflates
  from -3/-10% to -16/-53% under the coarse key);
* price list = "master agreement" vs "open market": framework-contract prices negotiated in advance versus
  one-off purchases, the public-sector analogue of the registered / guest split;
* invoice = purchase order; buyer = the City (a single buyer, so there are no buyer segments; stated);
* lines with a dollar total but no quantity or price (dollar-only lines) are dropped and counted;
* category = commodity description.
"""
import numpy as np
import pandas as pd

from ..schema import validate

DATASET = "city_of_austin_po"


def load_raw(path) -> pd.DataFrame:
    d = pd.read_csv(path, dtype=str)
    d["line_id"] = np.arange(len(d))
    for c in ["quantity", "unit_price", "itm_tot_am"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["award_date"] = pd.to_datetime(d["award_date"], errors="coerce")
    return d


def clean(raw: pd.DataFrame):
    steps = [{"step": "raw", "rows_dropped": 0, "rows_after": len(raw)}]

    def drop(df, name, keep):
        out = df[keep]
        steps.append({"step": name, "rows_dropped": len(df) - len(out), "rows_after": len(out)})
        return out

    d = raw
    d = drop(d, "dollar-only lines (quantity or unit price missing / <= 0)", (d["quantity"] > 0) & (d["unit_price"] > 0))
    d = drop(d, "missing award date", d["award_date"].notna())
    desc = d["extended_description"].fillna("").str.upper().str.replace(r"[^A-Z0-9 ]", " ", regex=True) \
        .str.replace(r"\s+", " ", regex=True).str.strip()
    d = drop(d.assign(desc_norm=desc), "missing item description (no product key)", desc != "")
    d = d.copy()
    d["is_dup"] = d.duplicated(subset=["purchase_order", "commodity", "unit_of_measure", "desc_norm", "quantity",
                                       "unit_price"], keep="first")
    steps.append({"step": "INFO exact duplicate lines flagged", "rows_dropped": 0, "rows_after": len(d),
                  "flagged": int(d["is_dup"].sum())})
    return d, pd.DataFrame(steps)


def to_standard(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "dataset": DATASET,
        "line_id": d["line_id"].to_numpy(),
        "invoice_id": d["purchase_order"].astype(str).to_numpy(),
        # The ordering department, read from the purchase-order number (prefix + 4-character department
        # code + award date yymmdd + sequence; the date part matches the award date on 78% of orders).
        # The 45 codes buy coherent bundles (e.g. M110 nearly all power transformers, 5600 computers,
        # 9300 medical supplies), so they are treated as buyers. Names are inferred and still to be
        # confirmed against City documentation.
        "buyer_id": d["purchase_order"].astype(str).str[2:6].to_numpy(),
        "product_id": (d["commodity"].astype(str) + "|" + d["unit_of_measure"].fillna("NA") + "|" + d["desc_norm"]).to_numpy(),
        "date": d["award_date"].to_numpy(),
        "quantity": d["quantity"].astype(float).to_numpy(),
        "unit_price": d["unit_price"].astype(float).to_numpy(),
        "price_list": np.where(d["master_agreement"].notna(), "master agreement", "open market"),
        "pack_size": np.nan,
        "description": d["desc_norm"].to_numpy(),
        "country": d["vendor_code"].astype(str).to_numpy(),     # the vendor, kept for reference
        "is_dup": d["is_dup"].to_numpy(),
    })
    out["spend"] = out["quantity"] * out["unit_price"]
    out["category"] = d["commodity_description"].fillna("Unknown").astype(str).to_numpy()
    return validate(out)
