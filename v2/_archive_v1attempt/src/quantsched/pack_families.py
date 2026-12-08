"""Amazon pack families: the same product sold in several pack sizes (the consumer quantity schedule).

Amazon gives no pack size field, so it is read from product titles:
  outer pack  "Pack of 6", "6-Pack", "6 pack", "6 pk", "Case of 6", "Set of 6"
  inner count "24 Count", "24 ct", "24 rolls", "24 pods" ...
units per purchase unit = outer x inner (either defaults to 1 when absent).

A family is the title with every pack/count phrase removed, normalised, within one Amazon category.
Size words (oz, ml, lb, inch) are KEPT in the key, so a 12 oz and a 24 oz bottle are different products,
not pack sizes of one product. A family counts only if its products carry at least two different unit counts.

Known failure modes, checked by the audit (scripts/p0_amazon_pack_audit.py): titles that state a pack size
in words or not at all; different products that share a title after removal (colours, flavours, models).
"""
import re

import numpy as np
import pandas as pd

OUTER = [r"\bpack\s+of\s+(\d{1,3})\b", r"\bcase\s+of\s+(\d{1,3})\b", r"\bset\s+of\s+(\d{1,3})\b",
         r"\b(\d{1,3})\s*-?\s*(?:pack|pk|packs)\b"]
_MEASURE = r"(?:oz|ounce|ounces|fl|ml|l|liter|liters|litre|lb|lbs|pound|pounds|g|gram|grams|kg|inch|inches|in|ft|feet|mm|cm|gallon|gallons|gal|qt|quart|mg|mcg)"
# up to two words may sit between the number and the count word ("24 Family Mega Rolls"), but never a
# measure ("12 oz Bags" is a size, not a count)
INNER = [r"\b(\d{1,4})\s*-?\s*(?:(?!" + _MEASURE + r"\b)[a-z]+\s+){0,2}"
         r"(?:count|ct|counts|rolls|roll|pods|pouches|bars|sheets|tablets|capsules|caps|softgels|wipes|bags|k-cups|kcups|cups|pieces|pcs)\b"]
_OUTER = [re.compile(p, re.I) for p in OUTER]
_INNER = [re.compile(p, re.I) for p in INNER]


def _first(patterns, title):
    for p in patterns:
        m = p.search(title)
        if m:
            return int(m.group(1))
    return None


def parse_units(title: str):
    """(outer, inner, units, family_text) for one title; units is None when no pack phrase is found."""
    if not isinstance(title, str) or not title:
        return None, None, None, None
    outer = _first(_OUTER, title)
    inner = _first(_INNER, title)
    text = title
    for p in _OUTER + _INNER:
        text = p.sub(" ", text)
    text = re.sub(r"[^a-z0-9. ]+", " ", text.lower())
    text = re.sub(r"\b(?:total|each|value|bulk|count|pack)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if outer is None and inner is None:
        return None, None, None, text
    units = (outer or 1) * (inner or 1)
    return outer, inner, units, text


def build_families(lines: pd.DataFrame, min_sizes: int = 2) -> pd.DataFrame:
    """One row per product (ASIN) in a pack family with at least `min_sizes` distinct unit counts."""
    prods = (lines.dropna(subset=["title"])
             .groupby("product_id")
             .agg(title=("title", lambda s: s.mode().iloc[0]), category=("product_group", "first"),
                  purchases=("line_id", "size"), median_price=("unit_price_paid", "median"))
             .reset_index())
    parsed = prods["title"].map(parse_units)
    prods["outer"] = [p[0] for p in parsed]
    prods["inner"] = [p[1] for p in parsed]
    prods["units"] = [p[2] for p in parsed]
    prods["family_text"] = [p[3] for p in parsed]
    prods["family_key"] = prods["category"].fillna("NA") + "|" + prods["family_text"].fillna("")
    fam = prods[prods["family_text"].fillna("").str.len() >= 10].copy()   # very short leftovers are not identifying
    sizes = fam.dropna(subset=["units"]).groupby("family_key")["units"].nunique()
    keep = sizes[sizes >= min_sizes].index
    fam = fam[fam["family_key"].isin(keep) & fam["units"].notna()].copy()
    fam["family_id"] = fam.groupby("family_key").ngroup()
    fam["price_per_unit"] = fam["median_price"] / fam["units"]
    return fam.sort_values(["family_id", "units"])
