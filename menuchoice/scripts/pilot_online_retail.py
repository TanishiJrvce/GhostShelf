"""The pilot on Online Retail II (version A1), one stage at a time.

    python scripts/pilot_online_retail.py fit        # Stage 1 + 2 on the full sample, profile, flattening
    python scripts/pilot_online_retail.py placebo    # monthly price levels permuted: a should collapse
    python scripts/pilot_online_retail.py recovery   # simulate at a = 0 and a = a_hat, re-run both stages
    python scripts/pilot_online_retail.py holdout    # train Year1, score Year2
    python scripts/pilot_online_retail.py bootstrap  # product-cluster bootstrap, both stages re-run

Each stage writes results/pilot_<stage>.csv; `collect` merges them into final_numbers_long.csv.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import pilot  # noqa: E402
from menuchoice.counterfactual import flatten  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
RAW = ROOT / "data" / "raw" / "online_retail_II_raw.parquet"
stage = sys.argv[1]
t0 = time.time()
a1 = pilot.load_a1(RAW)
grid = pilot.make_grid(a1[a1["date"] < pilot.SPLIT_DATE])
print(f"A1 choices {len(a1):,}; q_max {grid.q_max}; tail to {grid.q_top:.0f}", flush=True)


def save(name, df):
    df.to_csv(OUT / f"pilot_{name}.csv", index=False)
    print(df.to_string(index=False), flush=True)
    print(f"[{name}] {time.time() - t0:.0f}s", flush=True)


if stage in ("fit", "placebo", "recovery"):
    menu, data, model, est = pilot.fit_pilot(a1, grid)
    a_hat = est["a_hat"]
    print(f"a_hat {a_hat:.4f}  profile 90% (uncalibrated) {est['interval_uncalibrated']}", flush=True)

if stage == "fit":
    rows = [dict(metric="a_hat", value=a_hat),
            dict(metric="a profile 90% lower (uncalibrated)", value=est["interval_uncalibrated"][0]),
            dict(metric="a profile 90% upper (uncalibrated)", value=est["interval_uncalibrated"][1]),
            dict(metric="log-likelihood gain over a = 0", value=est["ll_hat"] - est["ll"][0]),
            dict(metric="cells", value=len(data.cells)), dict(metric="choices", value=model.N)]
    rows += [dict(metric=f"profile ll(a={a:g}) - ll_hat", value=l - est["ll_hat"]) for a, l in zip(est["grid"], est["ll"])]
    rows += [dict(metric=f"flattening: {k}", value=v) for k, v in flatten(model, a_hat, pilot.rare_options(data, model)).items()]
    rows += [dict(metric=f"menu step vs tier 1, % (tier {k}, median product)",
                  value=100 * (np.exp(float(np.median(menu.delta[k]))) - 1)) for k in range(1, 6)]
    save("fit", pd.DataFrame(rows))
elif stage == "placebo":
    save("placebo", pilot.placebo(data, menu))
elif stage == "recovery":
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    save("recovery", pd.concat([pilot.recovery(model, grid, a, reps=reps) for a in (0.0, a_hat)]))
elif stage == "holdout":
    df, est, n_test = pilot.holdout(a1, grid)
    df["year2_choices_scored"] = n_test
    save("holdout", df)
elif stage == "bootstrap":
    draws = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    b = pilot.bootstrap(a1, grid, draws=draws)
    save("bootstrap", b)
