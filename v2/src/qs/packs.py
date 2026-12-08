"""Amazon pack parsing and pack families (Phase 0, Task 6).

First principles. Amazon has no pack-size field and no order id. A *quantity schedule* for a consumer is the price
per item of the same product sold in different pack sizes. Two things must therefore be read from the title:
  1. units per listing: how many items one purchased unit contains;
  2. the product's identity once pack words are removed (the family key).

Why the rules look like this (each guards a failure that would fake a schedule):
  * A number is a pack size only when it sits next to a multiplicity word in a multiplicity position:
    "Pack of 6", "6-Pack", "6 Count", "6 ct", "Set of 4", "six pack", "12 x 12 fl oz".
    "12 oz bags", "300 Thread Count", "CTK-720 CT-360", "3 x 18 Inch" are sizes/models/dimensions, not packs.
  * "Variety Pack", "Value Pack", "Ice Pack", "Pack n Play" carry no number: they are product words and stay in
    the family key.
  * "36 Count (Pack of 8)" is 8 packs of 36 = 288 items: count (items per pack) times packs.
  * If the title gives two different pack numbers, or the same number as a count and as a pack
    ("12 Count (Pack of 12)": 12 or 144?), the title is AMBIGUOUS: it is flagged and left out of families,
    never guessed.
  * "piece(s)/pcs" are not pack words: a 500-piece and a 1000-piece puzzle are different products.
  * No pack word at all means one pack per listing, marked 'assumed_single'. It is comparable with 'Pack of N'
    listings, but NOT with bare-count listings ('70 ct'): a package with no count stated is not one item
    (families.py drops such singles from families that contain count listings).
  * 'N Count (Pack of M)' is read, by Amazon's convention, as M packs of N items. Some sellers use N as the total
    (WaterWipes '240 Count (4 Packs)' = 240 in all): this cannot be told from the title; it is measured in the audit.
  * Item size (oz, ml, inch ...) stays in the key: a 12 oz and a 16 oz bottle are not the same product.
"""
import re

import numpy as np
import pandas as pd

WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12, "dozen": 12}
WORD_RE = "|".join(WORDS)
NUM = r"(\d{1,4})"
# size words that must NOT follow a pack-of number ("pack of 12 oz" is a size)
SIZE = r"(?:fl\.?\s*oz|oz|ounces?|ml|inch(?:es)?|in\b|ft|feet|cm|mm|lbs?|pounds?|g\b|gal|liters?|l\b|%|mil)"

# (name, regex, kind)   kind: 'pack' = number of packs/items in listing; 'count' = items per pack
PATTERNS = [
    ("pack_of", rf"\b(?:pack|case|box|set|bundle|lot|carton|bag|pair)s?\s*(?:of|x)\s*{NUM}\b(?!\s*{SIZE})", "pack"),
    ("n_pack", rf"(?<![\w.]){NUM}\s*[- ]?\s*(?:packs?|pks?)\b(?!\s*(?:n|and|&)\s*play)", "pack"),
    ("word_pack", rf"\b({WORD_RE})[- ]?(?:packs?|pks?)\b(?!\s*(?:n|and|&)\s*play)", "wordpack"),
    ("n_x_size", rf"(?<![\w.]){NUM}\s*x\s*\d+(?:\.\d+)?\s*(?:fl\.?\s*oz|oz|ounces?|ml|liters?|l\b|g\b|grams?|lbs?|pounds?)", "pack"),
    ("count", rf"(?<!thread\s)(?<![\w.]){NUM}\s*[- ]?\s*(?:count|ct)\b(?!\s*[-/]?\s*\d)", "count"),
]
COMPILED = [(n, re.compile(rx), k) for n, rx, k in PATTERNS]
STRIP_RE = re.compile("|".join(f"(?:{rx})" for _, rx, _ in PATTERNS))


def _prep(title: pd.Series) -> pd.Series:
    # object dtype so the str accessor uses Python's `re` (pyarrow's RE2 has no look-around, which the rules need)
    s = title.fillna("").astype(str).astype(object).str.lower()
    s = s.str.replace(r"[\u2010-\u2015\u2212]", "-", regex=True).str.replace("&amp;", "&", regex=False)
    return s


def parse_units(title: pd.Series) -> pd.DataFrame:
    """Return per title: pack_n, count_n, units, status, family_key.

    status: 'parsed' (a pack/count token), 'assumed_single' (no pack word), 'ambiguous', 'no_title'.
    """
    s = _prep(title)
    out = pd.DataFrame(index=title.index)
    packs = pd.DataFrame(index=title.index)
    counts = pd.DataFrame(index=title.index)
    for name, rx, kind in COMPILED:
        ex = s.str.extractall(rx)
        if ex.empty:
            continue
        v = ex[0]
        if kind == "wordpack":
            v = v.map(WORDS)
        v = pd.to_numeric(v, errors="coerce")
        g = v.groupby(level=0).agg(["min", "max"])
        if kind == "count":
            counts[name + "_min"], counts[name + "_max"] = g["min"], g["max"]
        else:
            packs[name + "_min"], packs[name + "_max"] = g["min"], g["max"]

    def reduce(df):
        if df.shape[1] == 0:
            return pd.Series(np.nan, index=title.index), pd.Series(False, index=title.index)
        mins = df.filter(like="_min").min(axis=1)
        maxs = df.filter(like="_max").max(axis=1)
        return mins, (maxs != mins) & mins.notna()

    pk, pk_conflict = reduce(packs.reindex(title.index))
    ct, ct_conflict = reduce(counts.reindex(title.index))
    out["pack_n"], out["count_n"] = pk, ct
    ambiguous = pk_conflict | ct_conflict | (pk.notna() & ct.notna() & (pk == ct) & (pk > 1))
    units = pk.fillna(1) * ct.fillna(1)
    status = np.where(title.isna() | (s.str.strip() == ""), "no_title",
                      np.where(ambiguous, "ambiguous", np.where(pk.notna() | ct.notna(), "parsed", "assumed_single")))
    out["units"] = np.where(ambiguous | (status == "no_title"), np.nan, units)
    # what the multiplicity word measures. A bare 'N count' says how many items are in the package; a listing with
    # no pack word does NOT say it holds one item (a diaper box has dozens), so 'single' is only comparable
    # with listings whose multiplicity is a pack number ('Pack of 3', '6-Pack'), never with a bare count.
    out["kind"] = np.select([pk.notna() & ct.notna(), ct.notna(), pk.notna()],
                            ["count_x_pack", "count", "packs"], default="single")
    out["status"] = status
    # family key: remove matched tokens, then punctuation
    key = s.str.replace(STRIP_RE, " ", regex=True)
    key = key.str.replace(r"[^a-z0-9.]+", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    out["family_key"] = key
    return out
