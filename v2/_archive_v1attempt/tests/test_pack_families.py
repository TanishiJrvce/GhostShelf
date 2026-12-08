"""Pack-size parsing on titles whose answer is known."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantsched.pack_families import parse_units

CASES = [
    ("Duracell AA Batteries, 20 Count", 1 * 20),
    ("Gatorade Thirst Quencher, 12 Fl Oz Bottles (Pack of 24)", 24),
    ("Charmin Ultra Soft Toilet Paper, 24 Family Mega Rolls", 24),
    ("Bounty Paper Towels, 6 Double Rolls", 6),
    ("Green Mountain Coffee K-Cup Pods, 72 Count", 72),
    ("Tide PODS 3 in 1 Laundry Detergent, 81 count", 81),
    ("USB C Cable 6ft, 2 Pack", 2),
    ("Pampers Swaddlers Diapers Size 4, 150 Count", 150),
    ("Kind Bars, Dark Chocolate Nuts, 12 Count (Pack of 2)", 24),
    ("Starbucks Ground Coffee, 12 oz Bags", None),
    ("Echo Dot (3rd Gen) Smart speaker", None),
    ("Hefty Trash Bags, 13 Gallon, 80 Count", 80),
    ("La Croix Sparkling Water, 12 Fl Oz, 12-Pack", 12),
    ("Command Hooks, Medium, 6 Hooks 12 Strips, Set of 4", 4),
]


@pytest.mark.parametrize("title,units", CASES)
def test_units(title, units):
    assert parse_units(title)[2] == units


def test_sizes_stay_in_family_text():
    a = parse_units("Gatorade Thirst Quencher, 12 Fl Oz Bottles (Pack of 24)")[3]
    b = parse_units("Gatorade Thirst Quencher, 12 Fl Oz Bottles (Pack of 8)")[3]
    c = parse_units("Gatorade Thirst Quencher, 20 Fl Oz Bottles (Pack of 8)")[3]
    assert a == b and a != c
