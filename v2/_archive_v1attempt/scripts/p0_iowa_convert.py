"""Phase 0, Iowa: raw zips -> string parquet, with row counts per source file (python scripts/p0_iowa_convert.py)."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantsched.adapters.iowa_raw import OUT, convert_year

t0 = time.time()
all_counts = {}
for year in range(2021, 2026):
    c = convert_year(year)
    all_counts[year] = c
    print(f"[{time.time() - t0:6.0f}s] {year}: {sum(c.values()):,} rows in {len(c)} files", flush=True)
(OUT / "raw_row_counts.json").write_text(json.dumps(all_counts, indent=1))
