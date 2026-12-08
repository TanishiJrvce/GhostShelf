"""Iowa liquor sales: copy each yearly zip into a string-typed parquet file, row for row.

Nothing is parsed, dropped or renamed here: the output is the raw CSV in a faster format, so every
later count (the cleaning waterfall) can be reconciled to these row counts. One parquet file per year.
"""
import io
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "iowa"
OUT = ROOT / "data" / "interim" / "iowa"


def convert_year(year: int) -> dict:
    """Stream every CSV part in iowa<year>.zip into data/interim/iowa/raw_<year>.parquet (all columns as strings)."""
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"raw_{year}.parquet"
    counts = {}
    writer = None
    schema = None
    with zipfile.ZipFile(RAW / f"iowa{year}.zip") as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            with z.open(info) as f:
                header = f.readline().decode("utf-8").strip().split(",")
            with z.open(info) as f:
                reader = pcsv.open_csv(
                    f,
                    read_options=pcsv.ReadOptions(block_size=64 << 20),
                    convert_options=pcsv.ConvertOptions(column_types={c: pa.string() for c in header},
                                                        strings_can_be_null=False),
                )
                n = 0
                for batch in reader:
                    tbl = pa.Table.from_batches([batch])
                    tbl = tbl.append_column("source_file", pa.array([info.filename] * len(tbl), pa.string()))
                    if writer is None:
                        schema = tbl.schema
                        writer = pq.ParquetWriter(out_path, schema, compression="zstd")
                    writer.write_table(tbl.cast(schema))
                    n += len(tbl)
            counts[info.filename] = n
    writer.close()
    return counts
