"""One entry point for the four datasets: standard-format lines plus each market's study settings.

load_standard(name) -> (std, split_date, home_market)
    std          standard-format lines of the cleaned data (all data versions are built from it)
    split_date   the cut for transfer over time (Design E): train before, test from this date
    home_market  the original study's home-market feature (Online Retail II only)
MIN_LINES[name]  products need at least this many purchases to enter the analysis
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
DATASETS = ("online_retail_ii", "iowa", "austin", "amazon", "iowa_2021_2025")
IOWA_YEARS = (2021, 2022, 2023, 2024, 2025)
SPLIT = {"online_retail_ii": "2010-12-01",   # the original study's Year1 / Year2 split
         "iowa": "2023-07-01",               # first / second half of the 2023 file
         "austin": "2024-01-01",
         "amazon": "2022-01-01",
         "iowa_2021_2025": "2025-01-01"}             # four years to train, 2025 to test
MIN_LINES = {"online_retail_ii": 50, "iowa": 50, "amazon": 50, "iowa_2021_2025": 50,
             "austin": 5}                      # Austin: few repeated contract items (stated in results)


def load_standard(name: str):
    if name == "online_retail_ii":
        from .adapters import online_retail as ad
        from .categories import product_categories
        std = ad.to_standard(ad.clean(ad.load_raw(RAW / "online_retail_II_raw.parquet"))[0])
        std["category"] = std["product_id"].map(product_categories(std))
        home = "United Kingdom"
    elif name == "iowa":
        from .adapters import iowa as ad
        std, home = ad.to_standard(ad.clean(ad.load_raw(RAW / "iowa2023.zip"))[0]), None
    elif name == "iowa_2021_2025":
        from .adapters import iowa as ad
        zips = [RAW / "iowa2023.zip" if y == 2023 else RAW / "iowa_years" / f"iowa{y}.zip" for y in IOWA_YEARS]
        std, home = ad.to_standard(ad.clean(ad.load_raw(zips))[0]), None
    elif name == "austin":
        from .adapters import austin as ad
        std, home = ad.to_standard(ad.clean(ad.load_raw(RAW / "austin_po_2021plus_raw.csv"))[0]), None
    elif name == "amazon":
        from .adapters import amazon as ad
        std, home = ad.to_standard(ad.clean(ad.load_raw(RAW / "amazon-purchases.csv"))[0]), None
    else:
        raise ValueError(f"unknown dataset {name}; expected one of {DATASETS}")
    return std, pd.Timestamp(SPLIT[name]), home


INCOME_GROUPS = {"Less than $25,000": "under $50k", "$25,000 - $49,999": "under $50k",
                 "$50,000 - $74,999": "$50k-$100k", "$75,000 - $99,999": "$50k-$100k",
                 "$100,000 - $149,999": "$100k+", "$150,000 or more": "$100k+"}
HOUSEHOLD_GROUPS = {"1 (just me!)": "1 person", "2": "2 people", "3": "3+ people", "4+": "3+ people"}
BUYER_ATTRIBUTES = ("income_group", "household_group")


def buyer_attributes(name: str):
    """Buyer-level facts recorded outside the transaction log, indexed by buyer_id; None if there are none.
    Amazon: the Open e-commerce 1.0 companion survey (same Dataverse record), household income and size,
    coarsened to three groups each so every group has enough shoppers; "Prefer not to say" stays missing."""
    if name != "amazon":
        return None
    s = pd.read_csv(RAW / "amazon_survey" / "survey.csv", sep="	")
    return pd.DataFrame({"income_group": s["Q-demos-income"].map(INCOME_GROUPS).to_numpy(),
                         "household_group": s["Q-amazon-use-hh-size"].map(HOUSEHOLD_GROUPS).to_numpy()},
                        index=s["Survey ResponseID"].astype(str).to_numpy())


def analysis_lines(name: str, version: str = "A1", min_lines: int | None = None):
    """The analysis sample of one data version, with category and cell key. Returns (lines, std, split).
    min_lines overrides the dataset's active-product rule (a sensitivity check; stated where used)."""
    from .menu import cell_key
    from .versions import build_versions
    std, split, _ = load_standard(name)
    cat = std.groupby("product_id")["category"].first()
    lines = build_versions(std, min_lines=min_lines or MIN_LINES[name])[version].copy()
    lines["category"] = lines["product_id"].map(cat)
    lines["cell"] = cell_key(lines)
    attrs = buyer_attributes(name)
    if attrs is not None:
        lines = lines.join(attrs, on="buyer_id")
    return lines, std, split
