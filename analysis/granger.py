"""Conditional hourly Granger networks for the 61 study airports.

Usage:
    python granger.py <airport_hourly.parquet> <out_dir>

Model (source i -> target j, lag order p):
    y_j,t = a + sum_l b_l y_j,t-l + sum_l c_l ybar_-ij,t-l + sum_l d_l y_i,t-l + e_t
y is the hourly mean departure delay, centred by the airport's 2023-2024 mean
for the same local weekday and hour, and missing when the hour is not usable
(complete counts, delay observed, >= 3 completed flights). ybar_-ij averages
the available residuals of all airports except i and j. The restricted model
sets d = 0; F-test with p and n-k df (k = 3p+1); a test is successful when
n-k >= 20; Benjamini-Hochberg at 5% over successful tests in each network.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SERIES = ["mean_dep_delay", "median_dep_delay", "share_dep_del15", "cancel_rate"]


def load_panel(path, min_completed=3):
    d = pd.read_parquet(path)
    d["usable"] = (d["counts_complete"].astype(bool) & d["delay_available"].astype(bool)
                   & (d["n_completed"].fillna(0) >= min_completed)
                   & d["source_covered"].astype(bool))
    d["year"] = d["local_hour_start"].dt.year
    d["dow"] = d["local_hour_start"].dt.dayofweek
    d["hod"] = d["local_hour_start"].dt.hour
    return d


def residual_matrix(d, series="mean_dep_delay", min_completed=3):
    """Hours x airports matrix of centred values (NaN where not usable)."""
    usable = d["usable"] if min_completed == 3 else (
        d["counts_complete"].astype(bool) & d["delay_available"].astype(bool)
        & (d["n_completed"].fillna(0) >= min_completed) & d["source_covered"].astype(bool))
    v = d[series].astype(float).where(usable)
    base = (v[d["year"].isin([2023, 2024])]
            .groupby([d["Origin"], d["dow"], d["hod"]]).mean())
    key = pd.MultiIndex.from_arrays([d["Origin"], d["dow"], d["hod"]])
    centred = v.to_numpy() - base.reindex(key).to_numpy()
    m = pd.DataFrame({"hour": d["hour_utc"], "ap": d["Origin"], "y": centred})
    Y = m.pivot(index="hour", columns="ap", values="y").sort_index()
    U = (pd.DataFrame({"hour": d["hour_utc"], "ap": d["Origin"], "u": usable})
         .pivot(index="hour", columns="ap", values="u").sort_index())
    return Y, U


def bh(p, alpha=0.05):
    p = np.asarray(p)
    n = len(p)
    if n == 0:
        return np.zeros(0, bool)
    o = np.argsort(p)
    thr = alpha * np.arange(1, n + 1) / n
    ok = p[o] <= thr
    sig = np.zeros(n, bool)
    if ok.any():
        sig[o[: np.max(np.nonzero(ok)) + 1]] = True
    return sig


def lagged(a, l):
    out = np.full_like(a, np.nan)
    out[l:] = a[:-l]
    return out


def granger_network(Y, start, end, p=1, min_df=20, alpha=0.05):
    """Y: full hourly residual matrix. start/end: inclusive UTC dates."""
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23)
    aps = list(Y.columns)
    A = Y.to_numpy()
    idx = np.nonzero((Y.index >= t0) & (Y.index <= t1))[0]
    W = A[idx[0]: idx[-1] + 1]      # lags use only hours inside the window
    win = slice(p, None)
    S = np.nansum(W, axis=1)
    C = np.sum(~np.isnan(W), axis=1)
    rows = []
    k = 3 * p + 1
    for j, tj in enumerate(aps):
        yj = W[:, j]
        for i, si in enumerate(aps):
            if i == j:
                continue
            yi = W[:, i]
            s = S - np.nan_to_num(yj) - np.nan_to_num(yi)
            c = C - (~np.isnan(yj)) - (~np.isnan(yi))
            with np.errstate(invalid="ignore", divide="ignore"):
                ybar = np.where(c > 0, s / c, np.nan)
            cols_r = [lagged(yj, l) for l in range(1, p + 1)] + [lagged(ybar, l) for l in range(1, p + 1)]
            cols_f = [lagged(yi, l) for l in range(1, p + 1)]
            y = yj[win]
            Xr = np.column_stack([np.ones(len(yj))] + cols_r)[win]
            Xf = np.column_stack([Xr, np.column_stack(cols_f)[win]])
            ok = ~np.isnan(y) & ~np.isnan(Xf).any(axis=1)
            n = int(ok.sum())
            if n - k < min_df:
                rows.append((si, tj, n, False, np.nan, np.nan))
                continue
            yy = y[ok]
            rr = np.linalg.lstsq(Xr[ok], yy, rcond=None)[1]
            rf = np.linalg.lstsq(Xf[ok], yy, rcond=None)[1]
            rss_r = float(rr[0]) if len(rr) else float(np.sum((yy - Xr[ok] @ np.linalg.lstsq(Xr[ok], yy, rcond=None)[0]) ** 2))
            rss_f = float(rf[0]) if len(rf) else float(np.sum((yy - Xf[ok] @ np.linalg.lstsq(Xf[ok], yy, rcond=None)[0]) ** 2))
            F = ((rss_r - rss_f) / p) / (rss_f / (n - k))
            pv = float(stats.f.sf(F, p, n - k))
            rows.append((si, tj, n, True, F, pv))
    e = pd.DataFrame(rows, columns=["source", "target", "n", "success", "F", "p"])
    e["significant"] = False
    m = e["success"].to_numpy()
    e.loc[m, "significant"] = bh(e.loc[m, "p"].to_numpy(), alpha)
    return e


def out_degree(e, aps):
    return e[e.significant].groupby("source").size().reindex(aps, fill_value=0)


def usable_hours(U, start, end):
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23)
    w = U[(U.index >= t0) & (U.index <= t1)]
    return w.sum().astype(int)


WINDOWS = {
    "normal": ("2025-03-01", "2025-03-28"),
    "newark": ("2025-04-28", "2025-05-31"),
    "faa_cuts": ("2025-11-07", "2025-11-17"),
    "faa_cuts_10d": ("2025-11-07", "2025-11-16"),
}


def main(parquet, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = load_panel(parquet)
    Y, U = residual_matrix(d)
    aps = list(Y.columns)
    summary = []
    for name, (a, b) in WINDOWS.items():
        for p in (1, 2, 3):
            if name == "faa_cuts_10d" and p > 1:
                continue
            e = granger_network(Y, a, b, p=p)
            e.to_csv(out / f"edges_{name}_lag{p}.csv", index=False)
            summary.append(dict(window=name, series="mean", lag=p, rule=3,
                                tests=int(e.success.sum()), edges=int(e.significant.sum())))
            print(name, p, summary[-1])
        uh = usable_hours(U, a, b)
        uh.rename("usable_hours").to_csv(out / f"usable_hours_{name}.csv")
    # robustness: alternative series and stricter usable rule (lag 1)
    for series in SERIES[1:]:
        Ys, _ = residual_matrix(d, series)
        for name in ("normal", "newark", "faa_cuts"):
            e = granger_network(Ys, *WINDOWS[name], p=1)
            e.to_csv(out / f"edges_{name}_lag1_{series}.csv", index=False)
            summary.append(dict(window=name, series=series, lag=1, rule=3,
                                tests=int(e.success.sum()), edges=int(e.significant.sum())))
            print(summary[-1])
    Y5, _ = residual_matrix(d, "mean_dep_delay", min_completed=5)
    for name in ("normal", "newark", "faa_cuts"):
        e = granger_network(Y5, *WINDOWS[name], p=1)
        e.to_csv(out / f"edges_{name}_lag1_min5.csv", index=False)
        summary.append(dict(window=name, series="mean", lag=1, rule=5,
                            tests=int(e.success.sum()), edges=int(e.significant.sum())))
        print(summary[-1])
    pd.DataFrame(summary).to_csv(out / "network_summary.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
