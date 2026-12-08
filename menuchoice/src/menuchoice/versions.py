"""The three labelled data versions (design doc, Pipeline -> Cleaning waterfall).

A0  the original paper's version: exact duplicates removed, one line per observation
A1  exact duplicates removed, then lines summed per invoice x product   (main version)
A2  every positive line kept, then summed per invoice x product

The set of products is fixed from A0 (products with >= MIN_LINES_ACTIVE lines, the original
study's rule), so all three versions describe the same products.
"""
import pandas as pd

MIN_LINES_ACTIVE = 50
GROUP_KEY = ["invoice_id", "product_id"]


def aggregate(lines: pd.DataFrame) -> pd.DataFrame:
    """Sum the lines of one product on one invoice into one choice.

    Total quantity and total spending are both kept, so unit price = spending / units.
    """
    g = lines.groupby(GROUP_KEY, sort=False)
    out = g.agg(
        dataset=("dataset", "first"),
        line_id=("line_id", "min"),
        buyer_id=("buyer_id", "first"),
        date=("date", "min"),
        quantity=("quantity", "sum"),
        spend=("spend", "sum"),
        price_list=("price_list", "first"),
        pack_size=("pack_size", "first"),
        description=("description", "first"),
        country=("country", "first"),
        n_lines=("line_id", "size"),
    ).reset_index()
    out["unit_price"] = out["spend"] / out["quantity"]
    return out


def build_versions(std: pd.DataFrame, min_lines: int = MIN_LINES_ACTIVE) -> dict:
    """min_lines: the 'active product' rule (the original study's 50; a small dataset such as Austin's
    contracts needs a lower bar, stated wherever it is used)."""
    a0 = std[~std["is_dup"]].copy()
    counts = a0.groupby("product_id").size()
    active = set(counts[counts >= min_lines].index)
    keep = lambda df: df[df["product_id"].isin(active)].reset_index(drop=True)
    a0 = keep(a0)
    a0["n_lines"] = 1
    return {
        "A0": a0,
        "A1": keep(aggregate(std[~std["is_dup"]])),
        "A2": keep(aggregate(std)),
    }
