"""Phase 0 Task 4: where do Austin order totals sit relative to procurement thresholds?

Description only (not a bunching estimate).

Institution -> record.  One order_id is one purchasing document (PO, CT, DO, ...).  The
thresholds in the City's rules apply to the value of the purchase document, not to a
line, so the unit here is the order total = sum of line `amount` per order_id.
(Order channel, date and buyer are constant within an order_id: checked at run time.)
Bands are written "up to $X" / "$X.01 and above", so an order of exactly $X is on the
LOW side.  Bins are therefore right-closed: (lo, hi].  Fiscal year = Austin FY, 1 Oct-30 Sep,
named for the year in which it ends (FY2022 = 1 Oct 2021-30 Sep 2022).

Bins: fixed thresholds ($3,000, $5,000) use $100 bins within +-$1,500; the large ones
($50,000, $78,000, $100,000) use proportional bins of 1% of the threshold within +-25%.
Windows overlap between thresholds by design; each threshold is its own set of rows.

Run:  python scripts/p0_t4_austin_counts.py   (from v2/)
Writes results/p0/austin_threshold_counts.csv and refreshes the generated block between
the GENERATED markers of docs/data_cards/austin_rules.md (if that file exists).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LINES = ROOT / "data/lines/austin/lines.parquet"
OUT = ROOT / "results/p0/austin_threshold_counts.csv"
CARD = ROOT / "docs/data_cards/austin_rules.md"
BEGIN, END = "<!-- GENERATED:BEGIN -->", "<!-- GENERATED:END -->"

# threshold -> (bin width, number of bins each side)
SPEC = {
    3000: (100.0, 15),
    5000: (100.0, 15),
    50000: (500.0, 25),
    78000: (780.0, 25),
    100000: (1000.0, 25),
}
NEAR = 5  # "just below / just above" = the 5 bins adjacent to the threshold


def order_totals() -> tuple[pd.DataFrame, dict]:
    d = pd.read_parquet(LINES, columns=["order_id", "date", "channel", "buyer", "amount",
                                        "flag_exact_repeat_row"])
    chk = d.groupby("order_id").agg(c=("channel", "nunique"), t=("date", "nunique"),
                                    b=("buyer", "nunique"))
    info = {"lines": len(d), "orders": len(chk),
            "orders_mixed_channel_date_buyer": int((chk > 1).any(axis=1).sum()),
            "exact_repeat_lines_kept": int(d.flag_exact_repeat_row.sum()),
            "nonpositive_amount_lines": int((d.amount <= 0).sum())}
    o = d.groupby("order_id", sort=False).agg(date=("date", "first"), channel=("channel", "first"),
                                              total=("amount", "sum")).reset_index()
    o["fy"] = o.date.dt.year + (o.date.dt.month >= 10).astype(int)
    return o, info


def counts_for(o: pd.DataFrame, T: int, w: float, nb: int) -> pd.DataFrame:
    # right-closed bin index k: (T+(k-1)w, T+kw]; k=0 is (T-w, T], k=1 is (T, T+w]
    k = np.ceil((o.total.to_numpy() - T) / w - 1e-9).astype(np.int64)
    # (-1e-9 guards float noise so that a total of exactly T+k*w falls in bin k)
    sel = (k >= -nb + 1) & (k <= nb)
    s = o.loc[sel, ["fy", "channel"]].copy()
    s["k"] = k[sel]
    s["exact"] = (o.total.to_numpy()[sel] == T)
    allc = s.assign(channel="ALL")
    s = pd.concat([s, allc], ignore_index=True)
    g = s.groupby(["fy", "channel", "k"]).agg(n_orders=("k", "size"), n_exactly_T=("exact", "sum"))
    # full grid so empty bins are explicit zeros
    idx = pd.MultiIndex.from_product([sorted(o.fy.unique()), ["ALL"] + sorted(o.channel.unique()),
                                      range(-nb + 1, nb + 1)], names=["fy", "channel", "k"])
    g = g.reindex(idx, fill_value=0).reset_index()
    g.insert(0, "threshold", T)
    g["bin_lo"] = T + (g.k - 1) * w
    g["bin_hi"] = T + g.k * w
    g["side"] = np.where(g.k <= 0, "at_or_below", "above")
    return g[["threshold", "fy", "channel", "bin_lo", "bin_hi", "k", "side", "n_orders", "n_exactly_T"]]


def near_summary(c: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (T, fy, ch), g in c.groupby(["threshold", "fy", "channel"]):
        below = int(g[(g.k <= 0) & (g.k > -NEAR)].n_orders.sum())
        above = int(g[(g.k >= 1) & (g.k <= NEAR)].n_orders.sum())
        w = g.bin_hi.iloc[0] - g.bin_lo.iloc[0]
        far_below = int(g[(g.k <= -NEAR) & (g.k > -2 * NEAR)].n_orders.sum())
        rows.append((T, fy, ch, below, above, far_below,
                     round(below / above, 2) if above else np.nan,
                     round(below / far_below, 2) if far_below else np.nan, int(g.n_exactly_T.sum())))
    return pd.DataFrame(rows, columns=["threshold", "fy", "channel", "near_below", "near_above",
                                       "next_below", "below_over_above", "near_over_next_below",
                                       "exactly_T"])


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in df.itertuples(index=False):
        cells = []
        for c, v in zip(cols, r):
            if isinstance(v, float) and np.isnan(v):
                cells.append("")
            elif c == "fy":
                cells.append(f"FY{v}")
            elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> int:
    o, info = order_totals()
    c = pd.concat([counts_for(o, T, w, nb) for T, (w, nb) in SPEC.items()], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    c.to_csv(OUT, index=False)
    ns = near_summary(c)

    blocks = [f"Orders: {info['orders']:,} (from {info['lines']:,} lines). Orders with mixed channel/date/buyer: "
              f"{info['orders_mixed_channel_date_buyer']}. Lines flagged exact-repeat kept: {info['exact_repeat_lines_kept']}. "
              f"Non-positive line amounts: {info['nonpositive_amount_lines']}. "
              f"Order dates {o.date.min().date()} to {o.date.max().date()}.\n"]
    # orders by FY and channel, and share below $3,000 (card-free small-purchase evidence)
    t = o.pivot_table(index="fy", columns="channel", values="total", aggfunc="size", fill_value=0)
    t["ALL"] = t.sum(axis=1)
    blocks.append("**Orders per fiscal year and channel**\n\n" + md_table(t.reset_index()))
    sm = o.groupby("fy").total.agg(orders="size", share_le_3000=lambda x: round((x <= 3000).mean(), 3),
                                   share_le_5000=lambda x: round((x <= 5000).mean(), 3),
                                   share_gt_50000=lambda x: round((x > 50000).mean(), 3),
                                   share_gt_100000=lambda x: round((x > 100000).mean(), 3),
                                   median_total=lambda x: round(x.median(), 0))
    blocks.append("**Order-size distribution by fiscal year**\n\n" + md_table(sm.reset_index()))
    cs = o.groupby("channel").total.agg(orders="size", min_total="min", p50=lambda x: round(x.median(), 0),
                                        p99=lambda x: round(x.quantile(.99), 0), max_total="max",
                                        share_gt_5000=lambda x: round((x > 5000).mean(), 4),
                                        share_gt_3000=lambda x: round((x > 3000).mean(), 4)).round(2)
    blocks.append("**Order totals by channel (all years)**\n\n" + md_table(cs.reset_index()))
    po = o[o.channel == "PO"]
    pf = po.groupby("fy").total.agg(po_orders="size", po_max="max", po_gt_5000=lambda x: int((x > 5000).sum()))
    blocks.append("**PO channel by fiscal year: ceiling check**\n\n" + md_table(pf.round(2).reset_index()))
    for T, (w, nb) in SPEC.items():
        s = ns[(ns.threshold == T) & (ns.channel == "ALL")].drop(columns=["threshold", "channel"])
        blocks.append(f"**${T:,}: orders in the {NEAR} bins just below vs just above** (bin width ${w:,.0f}; "
                      f"`next_below` = the {NEAR} bins beneath those; ALL channels)\n\n" + md_table(s))
        ch = ns[(ns.threshold == T) & (ns.channel != "ALL")]
        ch = ch[(ch.near_below + ch.near_above) > 0].drop(columns=["threshold"])
        if len(ch):
            blocks.append(f"By channel (only fy/channel cells with an order in the window), ${T:,}:\n\n" + md_table(ch))
    gen = "\n\n".join(blocks)

    print(f"wrote {OUT} ({len(c):,} rows)")
    print(gen)
    if CARD.exists():
        txt = CARD.read_text(encoding="utf-8")
        if BEGIN in txt and END in txt:
            pre, rest = txt.split(BEGIN, 1)
            _, post = rest.split(END, 1)
            CARD.write_text(pre + BEGIN + "\n\n" + gen + "\n\n" + END + post, encoding="utf-8")
            print(f"refreshed generated block in {CARD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
