"""Phase 0, Task 1: verify raw files by checksum, record row counts and columns,
and write faithful (all-string, one row per raw row) parquet copies to data/interim/.

Run:  python scripts/p0_t1_inventory.py
Outputs: results/p0/raw_inventory.csv, results/p0/raw_columns.csv, data/interim/<market>/*.parquet
"""
import csv
import datetime as dt
import hashlib
import sys
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "results" / "p0"
OUT.mkdir(parents=True, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_checksums():
    d = {}
    for line in (ROOT / "docs" / "raw_checksums.txt").read_text().splitlines():
        line = line.strip()
        if line:
            digest, name = line.split(" *", 1)
            d[name.replace("\\", "/")] = digest
    return d


def csv_to_parquet(stream, out_path, delimiter=",", extra=None):
    """Stream a CSV with every column read as string; write parquet. Returns (rows, columns)."""
    read_opts = pacsv.ReadOptions(block_size=1 << 26)
    parse_opts = pacsv.ParseOptions(delimiter=delimiter, newlines_in_values=True)
    # first pass to get names, then force all string
    reader = pacsv.open_csv(stream, read_options=read_opts, parse_options=parse_opts,
                            convert_options=pacsv.ConvertOptions(strings_can_be_null=False))
    names = reader.schema.names
    stream.seek(0)
    conv = pacsv.ConvertOptions(column_types={n: pa.string() for n in names},
                                strings_can_be_null=False)
    reader = pacsv.open_csv(stream, read_options=read_opts, parse_options=parse_opts,
                            convert_options=conv)
    writer = None
    rows = 0
    for batch in reader:
        tbl = pa.Table.from_batches([batch])
        n = tbl.num_rows
        tbl = tbl.append_column("_raw_row", pa.array(range(rows + 1, rows + n + 1), pa.int64()))
        for k, v in (extra or {}).items():
            tbl = tbl.append_column(k, pa.array([v] * n, pa.string()))
        if writer is None:
            writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        rows += n
    if writer is not None:
        writer.close()
    return rows, names


def main():
    sums = load_checksums()
    inv, cols = [], []
    files = sorted(p for p in RAW.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(RAW).as_posix()
        digest = sha256_file(p)
        rec = dict(market=rel.split("/")[0], file=rel, bytes=p.stat().st_size,
                   file_modified=dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                   sha256=digest, checksum_expected=sums.get(rel, ""), checksum_ok=sums.get(rel) == digest)
        print("checksum", rel, rec["checksum_ok"], flush=True)

        market = rec["market"]
        odir = INTERIM / market
        odir.mkdir(parents=True, exist_ok=True)
        parts = []  # (member name, rows, names, types)
        if p.suffix == ".zip":
            year = p.stem.replace("iowa", "")
            with zipfile.ZipFile(p) as z:
                for info in sorted(z.infolist(), key=lambda i: i.filename):
                    part_no = info.filename.split("part_")[-1].split(".")[0]
                    out = odir / f"iowa_{year}_part{part_no}.parquet"
                    with z.open(info) as zf:
                        # zipfile streams are not seekable in a way pyarrow needs; spool via temp file
                        import tempfile
                        with tempfile.TemporaryFile() as tmp:
                            while True:
                                b = zf.read(1 << 24)
                                if not b:
                                    break
                                tmp.write(b)
                            tmp.seek(0)
                            rows, names = csv_to_parquet(tmp, out, extra={"_zip": p.name, "_member": info.filename})
                    parts.append((info.filename, rows, names, "string"))
                    print("  ", info.filename, rows, flush=True)
        elif p.suffix == ".parquet":
            pf = pq.ParquetFile(p)
            out = odir / p.name
            tbl = pf.read()
            pq.write_table(tbl, out, compression="zstd")
            parts.append((p.name, pf.metadata.num_rows, pf.schema_arrow.names,
                          [str(t) for t in pf.schema_arrow.types]))
        elif p.suffix == ".csv":
            delim = ","
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                head = f.readline()
            if head.count("\t") > head.count(","):
                delim = "\t"
            out = odir / (p.stem + ".parquet")
            with open(p, "rb") as f:
                rows, names = csv_to_parquet(f, out, delimiter=delim, extra={"_file": p.name})
            rec["delimiter"] = "TAB" if delim == "\t" else "COMMA"
            parts.append((p.name, rows, names, "string"))
        for member, rows, names, types in parts:
            r = dict(rec)
            r["member"] = member
            r["rows"] = rows
            r["n_columns"] = len(names)
            inv.append(r)
            for i, n in enumerate(names):
                cols.append(dict(market=market, file=rel, member=member, position=i + 1, column=n,
                                 type_as_read=types if isinstance(types, str) else types[i]))

    keys = ["market", "file", "member", "bytes", "file_modified", "rows", "n_columns", "delimiter",
            "sha256", "checksum_expected", "checksum_ok"]
    with open(OUT / "raw_inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(inv)
    with open(OUT / "raw_columns.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["market", "file", "member", "position", "column", "type_as_read"])
        w.writeheader()
        w.writerows(cols)
    bad = [r["file"] for r in inv if not r["checksum_ok"]]
    print("checksum failures:", sorted(set(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
