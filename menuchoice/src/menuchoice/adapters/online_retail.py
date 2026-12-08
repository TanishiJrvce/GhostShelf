"""Online Retail II adapter: raw file -> cleaning waterfall -> standard line format.

The cleaning rules are the same as the original study's 08_clean_v2.py, in the same order,
so version A0 reproduces the original paper's sample exactly. Every exclusion is counted.
"""
import pandas as pd

from ..schema import validate

DATASET = "online_retail_ii"
STD_CODE = r"^\d{5}[A-Za-z]{0,3}$"  # merchandise codes look like 85048 or 79323P
DUP_KEY = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
           "Customer ID", "Country"]


def load_raw(path) -> pd.DataFrame:
    raw = pd.read_parquet(path)
    raw["Invoice"] = raw["Invoice"].astype(str)
    raw["StockCode"] = raw["StockCode"].astype(str).str.strip()
    raw = raw.reset_index(drop=True)
    raw["line_id"] = raw.index  # row number in the raw file, so any line can be traced back
    return raw


def clean(raw: pd.DataFrame):
    """Apply the original cleaning rules. Returns (cleaned lines, waterfall table).

    Exact duplicate lines are flagged in `is_dup`, not dropped: which of them to keep is
    decided later by the data versions (A0, A1, A2).
    """
    steps = [{"step": "raw", "rows_dropped": 0, "rows_after": len(raw)}]

    def drop(df, name, keep):
        out = df[keep]
        steps.append({"step": name, "rows_dropped": len(df) - len(out), "rows_after": len(out)})
        return out

    d = raw
    d = drop(d, "cancellation invoices (prefix C)", ~d["Invoice"].str.upper().str.startswith("C"))
    d = drop(d, "quantity <= 0", d["Quantity"] > 0)
    d = drop(d, "price <= 0", d["Price"] > 0)
    desc = d["Description"].astype(str).str.strip()
    d = drop(d, "missing description", d["Description"].notna() & (desc != "") & (desc.str.lower() != "nan"))
    d = drop(d, "non-standard stock codes", d["StockCode"].str.match(STD_CODE))
    d = d.copy()
    d["is_dup"] = d.duplicated(subset=DUP_KEY, keep="first")
    steps.append({"step": "INFO exact duplicate lines flagged (kept here; handled by data versions)",
                  "rows_dropped": 0, "rows_after": len(d), "flagged": int(d["is_dup"].sum())})
    return d, pd.DataFrame(steps)


def to_standard(d: pd.DataFrame) -> pd.DataFrame:
    """Map cleaned Online Retail II lines to the standard line format."""
    guest = d["Customer ID"].isna()
    out = pd.DataFrame({
        "dataset": DATASET,
        "line_id": d["line_id"].to_numpy(),
        "invoice_id": d["Invoice"].to_numpy(),
        "buyer_id": d["Customer ID"].map(lambda x: None if pd.isna(x) else str(int(x))).to_numpy(),
        "product_id": d["StockCode"].to_numpy(),
        "date": d["InvoiceDate"].to_numpy(),
        "quantity": d["Quantity"].astype(float).to_numpy(),
        "unit_price": d["Price"].to_numpy(),
        "price_list": pd.Series(guest.to_numpy()).map({True: "guest", False: "registered"}).to_numpy(),
        "pack_size": float("nan"),  # Online Retail II has no pack column
        # extra columns kept for the original study's analyses
        "description": d["Description"].astype(str).to_numpy(),
        "country": d["Country"].astype(str).to_numpy(),
        "is_dup": d["is_dup"].to_numpy(),
    })
    out["spend"] = out["quantity"] * out["unit_price"]
    return validate(out)
