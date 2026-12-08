"""Iowa Liquor Sales adapter (2023 file): raw zip -> cleaning waterfall -> standard line format.

Domain choices:
* the order is store x day: every line carries its own invoice number, and the shared prefix that
  would group lines into one order has not been confirmed, so store-day is the safe grouping;
* the buyer is the store (stores order repeatedly, so the buyer-type encoder can read their history);
* the price is the state-posted price per bottle as recorded (sales dollars / bottles); a split-case
  fee, if charged, is not in this record (checked earlier: split-case lines carry the full-case price);
* one price list ("posted"): there is no guest / registered distinction;
* pack_size (bottles per case) is kept: stores mostly order whole cases, and that bunching is an item
  property, not a price response;
* category: Iowa's category names mapped to spirit families, the analogue of the gift categories.
"""
import zipfile

import numpy as np
import pandas as pd

from ..schema import validate

DATASET = "iowa_liquor_2023"
USE = ["invoice_id", "ordered_on", "store_no", "category_name", "item_no", "im_desc", "pack",
       "sales_bottles", "sales_dollars"]
FAMILIES = [("Vodka", ["VODKA"]), ("Whiskey", ["WHISK", "BOURBON", "SCOTCH", "RYE"]), ("Rum", ["RUM"]),
            ("Tequila & Mezcal", ["TEQUILA", "MEZCAL"]), ("Gin", ["GIN"]), ("Brandy", ["BRANDY", "COGNAC"]),
            ("Liqueurs & Schnapps", ["SCHNAPPS", "LIQUEUR", "CREME", "TRIPLE SEC", "AMARETTO"]),
            ("Cocktails & RTD", ["COCKTAIL", "RTD", "READY"])]


def family(name: str) -> str:
    n = str(name).upper()
    for fam, keys in FAMILIES:
        if any(k in n for k in keys):
            return fam
    return "Other spirits"


def load_raw(zip_paths) -> pd.DataFrame:
    """One yearly zip, or several (the multi-year study). Only the needed columns are read, with
    low-memory types: about 2.6 million rows per year."""
    paths = [zip_paths] if not isinstance(zip_paths, (list, tuple)) else list(zip_paths)
    frames = []
    for zp in paths:
        z = zipfile.ZipFile(zp)
        parts = sorted(i.filename for i in z.infolist() if i.filename.endswith(".csv"))
        for p in parts:
            f = pd.read_csv(z.open(p), usecols=USE, dtype={"store_no": str, "item_no": str, "invoice_id": str,
                                                           "category_name": "category", "im_desc": "category",
                                                           "pack": "float32", "sales_bottles": "float64",
                                                           "sales_dollars": "float64"})
            frames.append(f)
    d = pd.concat(frames, ignore_index=True)
    for c in ("category_name", "im_desc"):
        d[c] = d[c].astype(str)
    d["line_id"] = np.arange(len(d))
    return d


def clean(raw: pd.DataFrame):
    steps = [{"step": "raw", "rows_dropped": 0, "rows_after": len(raw)}]

    def drop(df, name, keep):
        out = df[keep]
        steps.append({"step": name, "rows_dropped": len(df) - len(out), "rows_after": len(out)})
        return out

    d = raw
    d = drop(d, "bottles <= 0 (returns / adjustments)", d["sales_bottles"] > 0)
    d = drop(d, "dollars <= 0", d["sales_dollars"] > 0)
    d = drop(d, "missing item, store or date", d["item_no"].notna() & d["store_no"].notna() & d["ordered_on"].notna())
    d = d.copy()
    d["is_dup"] = d.duplicated(subset=["invoice_id"], keep="first")   # an invoice line number seen twice
    steps.append({"step": "INFO duplicate invoice line numbers flagged", "rows_dropped": 0, "rows_after": len(d),
                  "flagged": int(d["is_dup"].sum())})
    return d, pd.DataFrame(steps)


def to_standard(d: pd.DataFrame) -> pd.DataFrame:
    date = pd.to_datetime(d["ordered_on"])
    out = pd.DataFrame({
        "dataset": DATASET,
        "line_id": d["line_id"].to_numpy(),
        "invoice_id": (d["store_no"] + "|" + date.dt.strftime("%Y-%m-%d")).to_numpy(),
        "buyer_id": d["store_no"].to_numpy(),
        "product_id": d["item_no"].to_numpy(),
        "date": date.to_numpy(),
        "quantity": d["sales_bottles"].astype(float).to_numpy(),
        "unit_price": (d["sales_dollars"] / d["sales_bottles"]).to_numpy(),
        "price_list": "posted",
        "pack_size": d["pack"].astype(float).to_numpy(),
        "description": d["im_desc"].astype(str).to_numpy(),
        "country": d["category_name"].astype(str).to_numpy(),   # Iowa's own category, kept for reference
        "is_dup": d["is_dup"].to_numpy(),
    })
    out["spend"] = out["quantity"] * out["unit_price"]
    out["category"] = [family(x) for x in d["category_name"].to_numpy()]
    return validate(out)
