"""Model-free check on the price response: a stacked event study around changes in a product's
price LEVEL, on any market in the standard format.

A product's monthly price level is the cell level a_c of the step menu (log price net of the product's
own tier steps), the same quantity MenuChoice's alpha acts on, so the two estimates answer the same
question by different routes: the structural model (all months, functional form) and a transparent
before/after comparison around discrete level changes (no functional form, fewer months).

Event: |a_c(t) - a_c(t-1)| >= EVENT_MIN after three months within STABLE_MAX of each other; all seven
months t-3..t+3 must have purchases. Control windows: same construction, centred on a month with no
change and no change anywhere in the window. Stacked difference-in-differences with window and
calendar-month fixed effects, clustered by product (within a window, event time and calendar time move
together, so the controls are what identify the event path). Placebo: half the control windows, picked
at random, treated as events.

Implied elasticity of units per purchase = coef(log units per purchase, k=0) / coef(log price, k=0).
"""
import numpy as np
import pandas as pd

from .common_method import fe_fit

EVENT_MIN, STABLE_MAX, WINDOW = 0.03, 0.01, 3
OUTCOMES = [("lp", "log price level"), ("log_size", "log units per purchase"),
            ("log_lines", "log purchases"), ("log_units", "log total units")]


def posted_levels(lines: pd.DataFrame) -> pd.Series:
    """Per cell: log of the POSTED price, the modal unit price in the product's most common tier.
    The cell level a_c averages log price net of fitted tier steps over every line, so it moves with
    the month's tier mix whenever a fitted step differs from the real one; the posted price does not
    (97.6% of Online Retail II lines sit at the modal price of their product-month-tier)."""
    from .menu import tier_of
    d = lines.assign(tier=tier_of(lines["quantity"].to_numpy()), p=lines["unit_price"].round(2))
    ref = d.groupby("product_id")["tier"].agg(lambda x: x.mode().iloc[0])
    d = d[d["tier"] == d["product_id"].map(ref)]
    return np.log(d.groupby("cell")["p"].agg(lambda x: x.mode().iloc[0]))


def series_panel(lines: pd.DataFrame, levels: pd.Series) -> pd.DataFrame:
    """Series (product x price list) x month: price level, purchases, units."""
    d = lines.assign(month=pd.to_datetime(lines["date"]).dt.to_period("M"))
    g = d.groupby(["product_id", "price_list", "month", "cell"]).agg(lines=("quantity", "size"),
                                                                     units=("quantity", "sum")).reset_index()
    g["lp"] = g["cell"].map(levels)
    g = g[g["lp"].notna()]
    g["series"] = g["product_id"].astype(str) + "|" + g["price_list"].astype(str)
    g["t"] = g["month"].astype("int64")
    g["month"] = g["month"].astype(str)
    return g[["series", "product_id", "month", "t", "lp", "lines", "units"]]


def _windows(panel, centres, kind):
    key = panel.set_index(["series", "t"])
    c = centres[["series", "t"]].rename(columns={"t": "t0"})
    w = c.assign(k=[list(range(-WINDOW, WINDOW + 1))] * len(c)).explode("k")
    w["k"] = w["k"].astype(int)
    w["t"] = w["t0"] + w["k"]
    w = w.merge(key[["product_id", "month", "lines", "units", "lp"]].reset_index(), on=["series", "t"])
    w = w[w.groupby(["series", "t0"])["k"].transform("size") == 2 * WINDOW + 1].copy()
    w["kind"] = kind
    w["stack"] = kind[:3] + "|" + w["series"] + "|" + w["t0"].astype(str)
    w["log_lines"] = np.log(w["lines"])
    w["log_units"] = np.log(w["units"])
    w["log_size"] = np.log(w["units"] / w["lines"])
    return w


def find_windows(panel: pd.DataFrame):
    s = panel.sort_values(["series", "t"]).copy()
    g = s.groupby("series")
    s["jump"] = g["lp"].diff()
    s["gap"] = g["t"].diff()
    prev = g["lp"].shift(1)
    s["pre_range"] = prev.groupby(s["series"]).transform(lambda x: x.rolling(3).max() - x.rolling(3).min())
    s["pre_gaps"] = s.groupby("series")["gap"].transform(lambda x: x.rolling(3).max())
    ok = (s["gap"] == 1) & (s["pre_gaps"] == 1) & (s["pre_range"] <= STABLE_MAX)
    ev = s[ok & (s["jump"].abs() >= EVENT_MIN)]
    events = pd.concat([_windows(panel, ev[ev["jump"] < 0], "cut"), _windows(panel, ev[ev["jump"] > 0], "increase")])
    calm = s[ok & (s["jump"].abs() < 0.005)]
    control = _windows(panel, calm, "control")
    moved = control.groupby("stack")["lp"].transform(lambda x: x.max() - x.min()) > STABLE_MAX
    return events, control[~moved]


def stacked_did(treated, control, label):
    d = pd.concat([treated.assign(tr=1.0), control.assign(tr=0.0)], ignore_index=True)
    ks = [k for k in range(-WINDOW, WINDOW + 1) if k != -1]
    for k in ks:
        d[f"k{k}"] = ((d["k"] == k) & (d["tr"] == 1)).astype(float)
    xs = [f"k{k}" for k in ks]
    out = []
    for y, name in OUTCOMES:
        fit, _ = fe_fit(d, y, xs, ["stack", "month"], cluster="product_id")
        for k in ks:
            out.append(dict(kind=label, outcome=name, k=k, coef=float(fit.params[f"k{k}"]),
                            se=float(fit.bse[f"k{k}"])))
        out.append(dict(kind=label, outcome=name, k=-1, coef=0.0, se=0.0))
    n = dict(events=treated["stack"].nunique(), products=treated["product_id"].nunique(),
             control_windows=control["stack"].nunique())
    return [dict(r, **n) for r in out]


def run(panel: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    events, control = find_windows(panel)
    rows = []
    for kind, tr in events.groupby("kind"):
        if tr["stack"].nunique() >= 10:
            rows += stacked_did(tr, control, kind)
    st = control["stack"].drop_duplicates().sample(frac=1.0, random_state=seed)
    fake = set(st[: len(st) // 2])
    if len(fake) >= 10:
        rows += stacked_did(control[control["stack"].isin(fake)], control[~control["stack"].isin(fake)],
                            "placebo (random control windows)")
    return pd.DataFrame(rows).sort_values(["kind", "outcome", "k"]).reset_index(drop=True)


def implied_elasticity(res: pd.DataFrame) -> pd.DataFrame:
    """Per kind: units-per-purchase and total-units elasticities at k = 0 (ratio to the price jump),
    with a delta-method standard error that ignores the (tiny) price-coefficient uncertainty."""
    out = []
    for kind, d in res[res["k"] == 0].groupby("kind"):
        r = d.set_index("outcome")
        p = r.loc["log price level", "coef"]
        if abs(p) < 1e-3:
            continue
        for o in ["log units per purchase", "log purchases", "log total units"]:
            out.append(dict(kind=kind, outcome=o, price_jump=p, elasticity=r.loc[o, "coef"] / p,
                            se=r.loc[o, "se"] / abs(p), events=int(r["events"].iloc[0])))
    return pd.DataFrame(out)
