"""Unit tests for the pack parser: titles with known answers, including the traps."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qs.packs import parse_units  # noqa: E402

# (title, expected units or None if ambiguous, expected status)
CASES = [
    ("Dixie Paper Bowls, 10oz, 36 Count (Pack of 8)", 288, "parsed"),                      # count x packs
    ("MTR Paneer Butter Masala, 10.58-Ounce Boxes (Pack of 10)", 10, "parsed"),
    ("Fanta Grape, 12 fl oz (pack of 12)", 12, "parsed"),
    ("V8 Splash Smoothies Tropical Colada, 46 oz. Bottle (Pack of 6)", 6, "parsed"),
    ("Amazon Basics 4 Pack C Cell All-Purpose Alkaline Batteries", 4, "parsed"),
    ("Amazon Essentials Men's Big and Tall 2-Pack Performance Shorts", 2, "parsed"),
    ("SKYN Non-Latex Lubricated Condoms, 12 Count", 12, "parsed"),
    ("Colgate Enamel Health Sensitive Toothbrush, Extra Soft, 2 Count", 2, "parsed"),
    ("Buttonsmith Sherlock Magnet Set - Set of 4 1.25\" Magnets", 4, "parsed"),
    ("Lion Brand Yarn Feels Like Butta Soft Yarn, Velvety, 3-Pack, Yellow", 3, "parsed"),
    ("Housmile Pool Filters Cartridge Replacement, Three Pack, 3PCS", 3, "parsed"),
    ("Ayr Saline Nasal Gel, 0.75 Fl Oz Spray Bottle, (Pack of 1)", 1, "parsed"),
    ("Starbucks Fall Variety Pack Ground Coffee - 3 bags (11 oz)", 1, "assumed_single"),   # 'Variety Pack' has no number
    ("Maruchan Ramen, Chili Flavor, 3 oz", 1, "assumed_single"),                           # 3 oz is a size
    ("Starbucks Pike Place 12 oz bags", 1, "assumed_single"),                               # 12 oz bags is a size, not a count
    ("Pellon 300 Thread Count Cotton Fabric for Embroidery, White 20\"X24\"", 1, "assumed_single"),   # thread count
    ("PowerSource 9V AC-Adapter for Casio WK-200 CTK-720 CT-360 CTK-573", 1, "assumed_single"),       # model numbers
    ("POWERTEC 3 x 18 Inch Sanding Belts | 60 Grit | 10 Pack", 10, "parsed"),                # dimension 3 x 18 inch is not a pack
    ("Cooler Ice Pack - Thin Reusable Ice Packs for Lunch Box", 1, "assumed_single"),
    ("Waterproof Pack n Play Mattress Pad Cover, Pack and Play Sheet", 1, "assumed_single"),
    ("Sparkling Water 12 x 12 fl oz cans", 12, "parsed"),
    ("Vitamin C 12 Count (Pack of 12)", None, "ambiguous"),                                  # 12 or 144?
    ("Gift Set 2 Pack, Set of 4", None, "ambiguous"),                                        # conflicting pack numbers
    ("Puzzle 1000 Piece Jigsaw", 1, "assumed_single"),                                       # pieces are not pack words
]


def test_known_titles():
    t = pd.Series([c[0] for c in CASES])
    r = parse_units(t)
    for i, (title, units, status) in enumerate(CASES):
        assert r.status[i] == status, (title, r.status[i], status)
        if units is None:
            assert np.isnan(r.units[i]), title
        else:
            assert r.units[i] == units, (title, r.units[i], units)


def test_same_product_different_packs_share_a_key():
    t = pd.Series(["Fanta Grape, 12 fl oz (pack of 12)", "Fanta Grape, 12 fl oz (Pack of 24)", "Fanta Grape, 12 fl oz"])
    r = parse_units(t)
    assert r.family_key.nunique() == 1
    assert list(r.units) == [12, 24, 1]


def test_item_size_stays_in_the_key():
    t = pd.Series(["Fanta Grape, 12 fl oz (pack of 12)", "Fanta Grape, 16 fl oz (pack of 12)"])
    assert parse_units(t).family_key.nunique() == 2


def test_missing_title():
    r = parse_units(pd.Series([None, ""]))
    assert (r.status == "no_title").all()
