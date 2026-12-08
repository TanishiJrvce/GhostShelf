"""Open e-commerce 1.0 (Amazon purchases of consenting US shoppers; Harvard Dataverse, CC0) -> standard format.

Domain choices (consumer market):
* kept from 2021 onwards (the post-2020 requirement); the file's 2018-2020 rows are counted and dropped;
* buyer = the survey respondent; invoice = respondent x order date; product = ASIN/ISBN;
* one price list ("consumer"): there are no posted quantity tiers in a consumer storefront;
* 94% of lines are quantity 1, so the upper tiers are nearly empty: Amazon serves as a control for the
  menu only (no price-response estimate is reported for it, as the design pre-registers).
"""
import numpy as np
import pandas as pd

from ..schema import validate

DATASET = "amazon_open_ecommerce"


def load_raw(path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["line_id"] = np.arange(len(d))
    d["date"] = pd.to_datetime(d["Order Date"], errors="coerce")
    return d


def clean(raw: pd.DataFrame):
    steps = [{"step": "raw", "rows_dropped": 0, "rows_after": len(raw)}]

    def drop(df, name, keep):
        out = df[keep]
        steps.append({"step": name, "rows_dropped": len(df) - len(out), "rows_after": len(out)})
        return out

    d = raw
    d = drop(d, "before 2021 (post-2020 requirement)", d["date"] >= "2021-01-01")
    d = drop(d, "quantity <= 0", d["Quantity"] > 0)
    d = drop(d, "price <= 0", d["Purchase Price Per Unit"] > 0)
    d = drop(d, "missing product code", d["ASIN/ISBN (Product Code)"].notna())
    d = d.copy()
    d["is_dup"] = d.duplicated(subset=["Survey ResponseID", "Order Date", "ASIN/ISBN (Product Code)", "Quantity",
                                       "Purchase Price Per Unit"], keep="first")
    steps.append({"step": "INFO exact duplicate lines flagged", "rows_dropped": 0, "rows_after": len(d),
                  "flagged": int(d["is_dup"].sum())})
    return d, pd.DataFrame(steps)


def to_standard(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "dataset": DATASET,
        "line_id": d["line_id"].to_numpy(),
        "invoice_id": (d["Survey ResponseID"].astype(str) + "|" + d["date"].dt.strftime("%Y-%m-%d")).to_numpy(),
        "buyer_id": d["Survey ResponseID"].astype(str).to_numpy(),
        "product_id": d["ASIN/ISBN (Product Code)"].astype(str).to_numpy(),
        "date": d["date"].to_numpy(),
        "quantity": d["Quantity"].astype(float).to_numpy(),
        "unit_price": d["Purchase Price Per Unit"].astype(float).to_numpy(),
        "price_list": "consumer",
        "pack_size": np.nan,
        "description": d["Title"].astype(str).to_numpy(),
        "country": d["Shipping Address State"].astype(str).to_numpy(),
        "is_dup": d["is_dup"].to_numpy(),
    })
    out["spend"] = out["quantity"] * out["unit_price"]
    out["category"] = d["Category"].fillna("Unknown").astype(str).to_numpy()
    return validate(out)
