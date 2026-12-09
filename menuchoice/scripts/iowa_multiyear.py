"""Iowa across several years (the state's yearly files; whichever are present in data/raw).

    python scripts/iowa_multiyear.py [events|alpha|transfer|all]

Iowa has no quantity menu: the state posts one price per bottle each month, for every store. What it
does have is many posted price changes, so it is the market where the PRICE LEVEL response can be read
cleanly, and where MenuChoice's alpha can be checked for stability over time.

events    Stacked event study around posted price changes. Item-month panel built by streaming each
          yearly file (light on memory). An event is a month whose posted price moves by at least 3%
          after three months within 1% of each other. For event time k = -3..+3 (k = -1 the reference),
          price path, bottles per order line (order size), order lines (how many store orders), and
          total bottles, with event x item and calendar-month fixed effects, clustered by item; cuts and
          increases separately. Temporary discounts that revert are the retail-stockpiling setting
          (Hendel & Nevo 2006): order size up in the cut month, a dip after, is the stockpiling signature.
alpha     MenuChoice pilot fitted on each year on its own: is alpha stable across years?
transfer  Fit on the second-to-last year, score the last year (Design E across a year boundary).

Writes results/iowa_events.csv, iowa_alpha_by_year.csv, iowa_transfer_years.csv.
"""
import gc
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import gpu, pilot  # noqa: E402  (menuchoice loads pyarrow before torch)
from menuchoice.adapters import iowa as ad  # noqa: E402
from menuchoice.common_method import fe_fit  # noqa: E402
from menuchoice.economics import exact_elasticity  # noqa: E402
from menuchoice.menu import cell_key  # noqa: E402
from menuchoice.versions import build_versions  # noqa: E402

OUT = Path(os.environ.get("MENUCHOICE_OUT", ROOT / "results"))
RAW = ROOT / "data" / "raw"
A_GRID = [0.0, 0.02, 0.04, 0.08, 0.12, 0.16]
EVENT_MIN, STABLE_MAX, WINDOW = 0.03, 0.01, 3
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def year_zips():
    z = {2023: RAW / "iowa2023.zip"}
    for p in sorted((RAW / "iowa_years").glob("iowa20??.zip")):
        z[int(p.stem[4:])] = p
    return {y: p for y, p in sorted(z.items()) if p.exists()}


# ----------------------------------------------------------------------------- event study
def item_months(zips) -> pd.DataFrame:
    """Item x month: posted price (modal bottle price), order lines, bottles. Streamed in chunks."""
    parts = []
    for y, zp in zips.items():
        z = zipfile.ZipFile(zp)
        for name in sorted(i.filename for i in z.infolist() if i.filename.endswith(".csv")):
            for ch in pd.read_csv(z.open(name), usecols=["ordered_on", "item_no", "sales_bottles", "sales_dollars"],
                                  dtype={"item_no": str}, chunksize=1_000_000):
                ch = ch[(ch["sales_bottles"] > 0) & (ch["sales_dollars"] > 0) & ch["item_no"].notna()]
                ch = ch.assign(month=ch["ordered_on"].str[:7],
                               price=(ch["sales_dollars"] / ch["sales_bottles"]).round(2))
                g = ch.groupby(["item_no", "month", "price"]).agg(lines=("sales_bottles", "size"),
                                                                 bottles=("sales_bottles", "sum")).reset_index()
                parts.append(g)
        log(f"{y}: streamed")
    g = pd.concat(parts).groupby(["item_no", "month", "price"], as_index=False)[["lines", "bottles"]].sum()
    modal = g.sort_values("lines").groupby(["item_no", "month"]).tail(1)[["item_no", "month", "price"]]
    tot = g.groupby(["item_no", "month"], as_index=False)[["lines", "bottles"]].sum()
    return tot.merge(modal, on=["item_no", "month"])


def find_events(im: pd.DataFrame) -> pd.DataFrame:
    """Stacked event windows. Months with no orders for an item are missing, not zero (an item absent
    from a month may simply not be listed); a window needs all seven months present."""
    im = im.copy()
    im["t"] = pd.PeriodIndex(im["month"], freq="M").astype("int64")
    im["lp"] = np.log(im["price"])
    im = im.sort_values(["item_no", "t"])
    key = im.set_index(["item_no", "t"])
    lp = key["lp"]
    rows = []
    for item, s in lp.groupby(level=0):
        s = s.droplevel(0)
        ts = set(s.index)
        for t in s.index:
            if not all((t + k) in ts for k in range(-WINDOW, WINDOW + 1)):
                continue
            pre = s.loc[[t - 3, t - 2, t - 1]]
            if pre.max() - pre.min() > STABLE_MAX:
                continue
            jump = s.loc[t] - s.loc[t - 1]
            if abs(jump) < EVENT_MIN:
                continue
            rows.append((item, t, "cut" if jump < 0 else "increase", jump))
    ev = pd.DataFrame(rows, columns=["item_no", "t0", "kind", "jump"])
    panel = ev.assign(k=[list(range(-WINDOW, WINDOW + 1))] * len(ev)).explode("k")
    panel["k"] = panel["k"].astype(int)
    panel["t"] = panel["t0"] + panel["k"]
    panel = panel.merge(key[["month", "lines", "bottles", "lp"]].reset_index(), on=["item_no", "t"])
    panel["stack"] = panel["item_no"] + "|" + panel["t0"].astype(str)
    panel["product_id"] = panel["item_no"]
    panel["log_lines"] = np.log(panel["lines"])
    panel["log_bottles"] = np.log(panel["bottles"])
    panel["log_size"] = np.log(panel["bottles"] / panel["lines"])
    return panel


def event_study(treated: pd.DataFrame, control: pd.DataFrame, label: str) -> list:
    """Stacked difference-in-differences: event-time dummies for treated windows, control windows (same
    item-month construction, price unchanged at their centre) supply the calendar-month effects.
    Within one window event time and calendar month move together, so without controls the event
    path is not identified."""
    d = pd.concat([treated.assign(tr=1.0), control.assign(tr=0.0)], ignore_index=True)
    ks = [k for k in range(-WINDOW, WINDOW + 1) if k != -1]
    for k in ks:
        d[f"k{k}"] = ((d["k"] == k) & (d["tr"] == 1)).astype(float)
    xs = [f"k{k}" for k in ks]
    out = []
    for y, name in [("lp", "log posted price"), ("log_size", "log bottles per order line"),
                    ("log_lines", "log order lines"), ("log_bottles", "log total bottles")]:
        fit, _ = fe_fit(d, y, xs, ["stack", "month"], cluster="product_id")
        for k in ks:
            out.append(dict(kind=label, outcome=name, k=k, coef=float(fit.params[f"k{k}"]),
                            se=float(fit.bse[f"k{k}"]), events=treated["stack"].nunique(),
                            control_windows=control["stack"].nunique()))
        out.append(dict(kind=label, outcome=name, k=-1, coef=0.0, se=0.0, events=treated["stack"].nunique(),
                        control_windows=control["stack"].nunique()))
    return out


def windows(im: pd.DataFrame, centres: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Seven-month windows around (item_no, t) centres; only complete windows are kept."""
    key = im.set_index(["item_no", "t"])
    c = centres[["item_no", "t"]].rename(columns={"t": "t0"})
    w = c.assign(k=[list(range(-WINDOW, WINDOW + 1))] * len(c)).explode("k")
    w["k"] = w["k"].astype(int)
    w["t"] = w["t0"] + w["k"]
    w = w.merge(key[["month", "lines", "bottles", "lp"]].reset_index(), on=["item_no", "t"])
    full = w.groupby(["item_no", "t0"])["k"].transform("size") == 2 * WINDOW + 1
    w = w[full].copy()
    w["kind"] = kind
    w["stack"] = kind[:3] + "|" + w["item_no"] + "|" + w["t0"].astype(str)
    w["product_id"] = w["item_no"]
    w["log_lines"] = np.log(w["lines"])
    w["log_bottles"] = np.log(w["bottles"])
    w["log_size"] = np.log(w["bottles"] / w["lines"])
    return w


def run_events(zips):
    im = item_months(zips)
    log(f"item-month panel: {len(im):,} rows, {im['item_no'].nunique():,} items, months {im['month'].min()}..{im['month'].max()}")
    ev = find_events(im)
    im = im.assign(t=pd.PeriodIndex(im["month"], freq="M").astype("int64"), lp=np.log(im["price"]))
    s = im.sort_values(["item_no", "t"])
    s["jump"] = s.groupby("item_no")["lp"].diff()
    s["pre"] = s.groupby("item_no")["lp"].transform(lambda x: x.shift(1).rolling(3).max() - x.shift(1).rolling(3).min())
    calm = s[(s["jump"].abs() < 0.005) & (s["pre"] <= STABLE_MAX)]
    control = windows(im, calm, "control")
    # a control window must not contain a price change of its own
    moved = control.groupby("stack")["lp"].transform(lambda x: x.max() - x.min()) > STABLE_MAX
    control = control[~moved]
    log(f"events: {ev.groupby('kind')['stack'].nunique().to_dict()}; control windows {control['stack'].nunique():,}")
    rows = []
    for kind, tr in ev.groupby("kind"):
        rows += event_study(tr, control, kind)
    # placebo: half the control windows, chosen at random, pretend to be treated
    st = control["stack"].drop_duplicates().sample(frac=1.0, random_state=0)
    fake = control[control["stack"].isin(set(st[: len(st) // 2]))]
    rows += event_study(fake, control[~control["stack"].isin(set(fake["stack"]))], "placebo (random control windows)")
    res = pd.DataFrame(rows).sort_values(["kind", "outcome", "k"])
    res.to_csv(OUT / "iowa_events.csv", index=False)
    show = res[res["k"].isin([-3, -2, 0, 1, 2, 3])].pivot_table(index=["kind", "outcome"], columns="k", values="coef")
    log("event study (stacked DiD, relative to k = -1):\n" + show.round(4).to_string())


# ----------------------------------------------------------------------------- MenuChoice by year
def year_lines(zps, min_lines=50):
    std = ad.to_standard(ad.clean(ad.load_raw(zps))[0])
    cat = std.groupby("product_id")["category"].first()
    lines = build_versions(std, min_lines=min_lines)["A1"].copy()
    del std
    gc.collect()
    lines["category"] = lines["product_id"].map(cat)
    lines["cell"] = cell_key(lines)
    return lines


def run_alpha(zips):
    gpu.setup()
    rows = []
    for y, zp in zips.items():
        lines = year_lines(zp)
        grid = pilot.make_grid(lines)
        menu, data, model, e = pilot.fit_pilot(lines, grid, A_GRID)
        el = exact_elasticity(model, e["a_hat"])
        rows.append(dict(year=y, purchases=len(lines), products=lines["product_id"].nunique(),
                         stores=lines["buyer_id"].nunique(), alpha=e["a_hat"],
                         ll_gain_over_alpha0=e["ll_hat"] - e["ll"][0], **el))
        log(f"{y}: {rows[-1]}")
        pd.DataFrame(rows).to_csv(OUT / "iowa_alpha_by_year.csv", index=False)
        del lines, menu, data, model
        gpu.release()
    log("alpha by year:\n" + pd.DataFrame(rows).round(4).to_string(index=False))


def run_transfer(zips):
    gpu.setup()
    ys = sorted(zips)[-2:]
    lines = year_lines([zips[y] for y in ys])
    split = pd.Timestamp(f"{ys[1]}-01-01")
    grid = pilot.make_grid(lines[lines["date"] < split])
    tr, est, n_test = pilot.holdout(lines, grid, a_grid=A_GRID, split_date=split)
    tr["train_year"], tr["test_year"], tr["test_purchases_scored"] = ys[0], ys[1], n_test
    tr.to_csv(OUT / "iowa_transfer_years.csv", index=False)
    log(f"transfer {ys[0]} -> {ys[1]}:\n" + tr.round(4).to_string(index=False))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    zips = year_zips()
    log(f"years present: {list(zips)}")
    if what in ("events", "all"):
        run_events(zips)
    if what in ("alpha", "all"):
        run_alpha(zips)
    if what in ("transfer", "all") and len(zips) >= 2:
        run_transfer(zips)
