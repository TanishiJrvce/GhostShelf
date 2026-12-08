"""Product categories, ported unchanged from the original study (common.py, 08_clean_v2.py).

Category = first keyword match on the product's MODAL description; otherwise "Other Giftware".
The 100-product human audit of these labels is still open.
"""
import re

import pandas as pd

CATEGORY_KEYWORDS = {
    "Seasonal & Christmas": ["CHRISTMAS", "XMAS", "SANTA", "REINDEER", "SNOWMAN", "EASTER",
                             "HALLOWEEN", "ADVENT", "BAUBLE", "TINSEL"],
    "Children & Toys": ["TOY", "GAME", "DOLL", "PLUSH", "CHILDRENS", "PUZZLE", "KIDS"],
    "Apparel & Jewellery": ["SCARF", "JEWELLERY", "BRACELET", "NECKLACE", "EARRING", "APRON",
                            "SOCK", "GLOVE", "PURSE"],
    "Bags & Luggage": ["BAG", "TOTE", "SHOPPER", "BACKPACK", "RUCKSACK"],
    "Kitchen & Dining": ["MUG", "PLATE", "BOWL", "TEAPOT", "BOTTLE", "CUP", "CUTLERY", "BAKING",
                         "JAR", "DISH", "COASTER", "CUTTER"],
    "Stationery & Craft": ["NOTEBOOK", "PEN", "PENCIL", "CARD", "STICKER", "WRAP", "PAPER", "TAPE",
                           "SCISSORS", "CALENDAR"],
    "Home Decor & Lighting": ["CANDLE", "LANTERN", "FRAME", "LIGHT", "CLOCK", "MIRROR", "SIGN",
                              "HANGER", "CUSHION", "DOORSTOP", "VASE"],
}
OTHER = "Other Giftware"


def assign_categories(desc: pd.Series) -> pd.Series:
    pats = [(c, re.compile(r"\b(?:%s)S?\b" % "|".join(re.escape(w) for w in ws)))
            for c, ws in CATEGORY_KEYWORDS.items()]

    def one(text):
        for c, p in pats:
            if p.search(text):
                return c
        return OTHER

    return desc.astype(str).str.upper().map(one)


def product_categories(lines: pd.DataFrame) -> pd.Series:
    """product_id -> category, from each product's modal description."""
    modal = lines.groupby("product_id")["description"].agg(lambda s: s.mode().iat[0])
    return assign_categories(modal)
