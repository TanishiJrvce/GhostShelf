"""Task 1 checks: checksums OK, faithful parquet copies match raw row counts."""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
INV = pd.read_csv(ROOT / "results" / "p0" / "raw_inventory.csv")


def test_all_checksums_ok():
    assert INV["checksum_ok"].all()


def test_every_raw_file_inventoried():
    raw = {p.relative_to(ROOT / "data" / "raw").as_posix()
           for p in (ROOT / "data" / "raw").rglob("*") if p.is_file()}
    assert raw == set(INV["file"])


def _interim_path(r):
    m = r["market"]
    d = ROOT / "data" / "interim" / m
    if m == "iowa":
        year = r["member"].split("_")[3]
        part = r["member"].split("part_")[-1].split(".")[0]
        return d / f"iowa_{year}_part{part}.parquet"
    stem = Path(r["member"]).stem
    return d / (r["member"] if r["member"].endswith(".parquet") else stem + ".parquet")


def test_interim_row_counts_equal_raw():
    for _, r in INV.iterrows():
        n = pq.ParquetFile(_interim_path(r)).metadata.num_rows
        assert n == r["rows"], (r["member"], n, r["rows"])


def test_iowa_total_rows():
    assert INV[INV.market == "iowa"]["rows"].sum() == 14_421_134
