"""The standard line format every dataset adapter must produce.

Only the adapters know which dataset they read. Everything downstream (data versions,
reduced-form models, MenuChoice) reads this format and nothing else.
"""
import numpy as np
import pandas as pd

# column -> meaning (mirrors the "Standard line format" table in the design doc)
STANDARD_COLUMNS = {
    "dataset": "source dataset name",
    "line_id": "one order line (row number in the raw file)",
    "invoice_id": "the order",
    "buyer_id": "repeat buyer; missing for unidentified-customer records",
    "product_id": "the item",
    "date": "order timestamp",
    "quantity": "units on the line (> 0)",
    "unit_price": "realised price per unit (> 0)",
    "spend": "quantity x unit_price",
    "price_list": "which menu applies (e.g. guest / registered)",
    "pack_size": "units per case if known, else missing",
}

REQUIRED_NOT_NULL = ["dataset", "line_id", "invoice_id", "product_id", "date",
                     "quantity", "unit_price", "spend", "price_list"]


class SchemaError(ValueError):
    pass


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Raise SchemaError if df breaks the standard format; return df unchanged otherwise."""
    missing = [c for c in STANDARD_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing columns: {missing}")
    nulls = {c: int(df[c].isna().sum()) for c in REQUIRED_NOT_NULL if df[c].isna().any()}
    if nulls:
        raise SchemaError(f"nulls in required columns: {nulls}")
    if not (df["quantity"] > 0).all():
        raise SchemaError("quantity must be > 0 on every line")
    if not (df["unit_price"] > 0).all():
        raise SchemaError("unit_price must be > 0 on every line")
    if not np.allclose(df["spend"], df["quantity"] * df["unit_price"], rtol=1e-9):
        raise SchemaError("spend must equal quantity x unit_price")
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise SchemaError("date must be a datetime column")
    return df
