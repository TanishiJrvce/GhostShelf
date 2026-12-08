"""Download Iowa Liquor Sales yearly files from the state's data portal (CC BY 4.0), verified.

    python scripts/download_iowa_years.py 2021 2022 2024 2025

The portal builds each export on request: the first request returns an empty zip (or a partial one)
while the build runs, and its cache then serves that bad copy for up to four hours. So every attempt
asks for a fresh address (a dummy ?v= query the cache has not seen) after waiting for the build. A file is kept only when it opens as a zip and every member passes its CRC check; otherwise
it is downloaded again (up to MAX_TRIES, waiting between tries).
"""
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

DATASET_ID = {2012: 1249, 2013: 1250, 2014: 1251, 2015: 1252, 2016: 1253, 2017: 1254, 2018: 1255, 2019: 1256,
              2020: 1257, 2021: 1258, 2022: 1259, 2023: 1260, 2024: 1261, 2025: 1262, 2026: 1263}
URL = "https://idh-be.iowa.gov/api/v1/datasets/{}/rows.csv"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw" / "iowa_years"
MAX_TRIES, WAIT = 24, 300
HEADERS = {"User-Agent": "menuchoice-research-downloader/1.0"}   # the portal refuses Python's default agent (403)


def verified(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) > 0 and z.testzip() is None
    except (zipfile.BadZipFile, OSError):
        return False


def fetch(year: int):
    DEST.mkdir(parents=True, exist_ok=True)
    out = DEST / f"iowa{year}.zip"
    if out.exists() and verified(out):
        print(f"{year}: already verified ({out.stat().st_size / 1e6:.0f} MB)", flush=True)
        return True
    for i in range(1, MAX_TRIES + 1):
        tmp = out.with_suffix(".part")
        try:
            with urllib.request.urlopen(urllib.request.Request(URL.format(DATASET_ID[year]) + f"?v={int(time.time())}", headers=HEADERS), timeout=600) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except Exception as e:  # network errors are retried, and reported
            print(f"{year}: attempt {i} failed: {e}", flush=True)
        if tmp.exists() and verified(tmp):
            tmp.replace(out)
            print(f"{year}: verified, {out.stat().st_size / 1e6:.0f} MB (attempt {i})", flush=True)
            return True
        size = tmp.stat().st_size if tmp.exists() else 0
        print(f"{year}: attempt {i} not a complete zip ({size / 1e6:.0f} MB); retrying in {WAIT}s", flush=True)
        time.sleep(WAIT)
    print(f"{year}: FAILED after {MAX_TRIES} attempts", flush=True)
    return False


if __name__ == "__main__":
    ok = [fetch(int(y)) for y in sys.argv[1:]]
    sys.exit(0 if all(ok) else 1)
