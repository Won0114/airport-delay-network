"""Repeated-window stability of lag-1 Granger out-degree rankings (Jan 1 - Sep 30, 2025).

Usage:
    python stability.py <airport_hourly.parquet> <out_dir>

Splits the pre-shutdown period into consecutive non-overlapping windows of
7, 10, 11, 14 and 28 days, fits a lag-1 Granger network in each, and compares
out-degree rankings of adjacent windows and of 7-/14-day sub-windows with their
enclosing 28-day window. Completed flights and mean residual delay on the same
windows serve as reference rankings.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from granger import load_panel, residual_matrix, granger_network, out_degree

START = pd.Timestamp("2025-01-01")
END = pd.Timestamp("2025-09-30")


def windows(length):
    out, s = [], START
    while s + pd.Timedelta(days=length - 1) <= END:
        out.append((s, s + pd.Timedelta(days=length - 1)))
        s += pd.Timedelta(days=length)
    return out


def rho(a, b):
    return spearmanr(a, b).statistic


def main(parquet, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = load_panel(parquet)
    Y, U = residual_matrix(d)
    aps = list(Y.columns)
    flights = (d.pivot(index="hour_utc", columns="Origin", values="n_completed")
               .astype(float).sort_index())
    rows, ranks = [], {}
    for L in (7, 10, 11, 14, 28):
        for k, (a, b) in enumerate(windows(L)):
            e = granger_network(Y, a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"), p=1)
            od = out_degree(e, aps)
            t0, t1 = a.tz_localize("UTC"), b.tz_localize("UTC") + pd.Timedelta(hours=23)
            sel = (Y.index >= t0) & (Y.index <= t1)
            ranks[(L, k)] = dict(od=od, fl=flights[sel].sum(), dl=Y[sel].mean())
            rows.append(dict(length=L, k=k, start=a.date(), end=b.date(),
                             edges=int(e.significant.sum()), tests=int(e.success.sum()),
                             **{f"od_{x}": int(od[x]) for x in aps}))
            print(L, k, rows[-1]["edges"], flush=True)
    pd.DataFrame(rows).to_csv(out / "stability_windows.csv", index=False)

    comp = []
    for L in (7, 10, 11, 14, 28):
        n = len(windows(L))
        for k in range(n - 1):
            r0, r1 = ranks[(L, k)], ranks[(L, k + 1)]
            comp.append(dict(kind="adjacent", length=L, k=k,
                             rho_outdeg=rho(r0["od"], r1["od"]),
                             rho_flights=rho(r0["fl"], r1["fl"]),
                             rho_delay=rho(r0["dl"], r1["dl"])))
    w28 = windows(28)
    for L in (7, 14):
        for k, (a, b) in enumerate(windows(L)):
            for K, (A, B) in enumerate(w28):
                if a >= A and b <= B:
                    comp.append(dict(kind=f"nested_{L}_in_28", length=L, k=k,
                                     rho_outdeg=rho(ranks[(L, k)]["od"], ranks[(28, K)]["od"])))
    c = pd.DataFrame(comp)
    c.to_csv(out / "stability_comparisons.csv", index=False)
    print(c.groupby(["kind", "length"])[["rho_outdeg", "rho_flights", "rho_delay"]]
          .describe(percentiles=[.25, .5, .75]).filter(like="50%"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
