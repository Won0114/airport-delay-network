"""Final-report analysis for the airport delay network project.

Addresses the progress-report feedback in one run:
  1. Usable hourly observations per airport in each Granger window.
  2. Physical (route / rotation) networks recomputed on the SAME UTC windows
     as the Granger networks, on both the broad graph and the 61-airport
     induced graph.
  3. Conditional Granger networks (lag 1-3) on the three reference windows,
     with rank and edge comparisons against the aligned physical networks.
  4. Ranking stability over repeated non-overlapping windows (7/11/14/28 days)
     and 7/14-day sub-windows nested in 28-day windows.

Inputs (produced by prepare_data.py):
  processed/final/airport_hourly.parquet
  processed/flights_utc/flights_YYYY_MM.parquet   (needs LateAircraftDelay, Tail_Number)

Run from the repository folder:
  .\\.venv\\Scripts\\python.exe -m pip install scipy networkx
  .\\.venv\\Scripts\\python.exe final_analysis.py
  (add --skip-stability for a fast first pass)

Outputs go to reports/final/. Zip that folder and share it.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------- settings
PANEL = Path("processed/final/airport_hourly.parquet")
FLIGHTS_DIR = Path("processed/flights_utc")
OUT = Path("reports/final")

# Inclusive UTC dates. Physical networks now use the same windows.
REF_WINDOWS = {
    "march": ("2025-03-01", "2025-03-28"),
    "newark": ("2025-04-28", "2025-05-25"),
    "faa_cuts": ("2025-11-07", "2025-11-17"),
}
BASELINE = ("2023-01-01", "2024-12-31")       # weekday x hour centering
STABILITY_SPAN = ("2025-01-01", "2025-09-30")  # before the Oct 2025 shutdown
STABILITY_LENGTHS = [7, 11, 14, 28]
MIN_COMPLETED = 3        # three-flight rule
MIN_RESID_DF = 20        # a test "succeeds" if n - k >= this
FDR = 0.05
TOP_K = 10
LAGS = [1, 2, 3]


# ---------------------------------------------------------------- helpers
def utc_bounds(start: str, end: str):
    lo = pd.Timestamp(start, tz="UTC")
    hi = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    return lo, hi


def spearman(a: pd.Series, b: pd.Series) -> float:
    df = pd.concat([a, b], axis=1).dropna()
    if len(df) < 3 or df.iloc[:, 0].nunique() < 2 or df.iloc[:, 1].nunique() < 2:
        return float("nan")
    return float(stats.spearmanr(df.iloc[:, 0], df.iloc[:, 1]).statistic)


def top_set(s: pd.Series, k: int = TOP_K) -> set:
    """Top-k keeping ties at the cutoff."""
    s = s.dropna()
    if s.empty:
        return set()
    cutoff = s.sort_values(ascending=False).iloc[min(k, len(s)) - 1]
    return set(s[s >= cutoff].index)


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else float("nan")


def volume_adjust(score: pd.Series, volume: pd.Series) -> pd.Series:
    """Residual of score on log(volume)."""
    df = pd.concat([score.rename("s"), np.log(volume.clip(lower=1e-9)).rename("v")], axis=1).dropna()
    if len(df) < 3:
        return pd.Series(np.nan, index=score.index)
    slope, intercept = np.polyfit(df["v"], df["s"], 1)
    return (df["s"] - (intercept + slope * df["v"])).reindex(score.index)


def bh(pvals: np.ndarray, q: float = FDR) -> np.ndarray:
    m = len(pvals)
    if m == 0:
        return np.zeros(0, bool)
    order = np.argsort(pvals)
    thresh = q * np.arange(1, m + 1) / m
    passed = pvals[order] <= thresh
    keep = np.zeros(m, bool)
    if passed.any():
        last = np.max(np.nonzero(passed)[0])
        keep[order[: last + 1]] = True
    return keep


# ---------------------------------------------------------------- panel
def load_panel() -> tuple[pd.DataFrame, list[str]]:
    cols = ["Origin", "hour_utc", "local_hour_start", "n_completed",
            "counts_complete", "delay_available", "mean_dep_delay"]
    p = pd.read_parquet(PANEL, columns=cols)
    p["hour_utc"] = pd.to_datetime(p["hour_utc"], utc=True)
    p["eligible"] = (
        p["counts_complete"].fillna(False).astype(bool)
        & p["delay_available"].fillna(False).astype(bool)
        & (p["n_completed"].fillna(0) >= MIN_COMPLETED)
    )
    local = pd.to_datetime(p["local_hour_start"])
    p["wd"] = local.dt.weekday
    p["hr"] = local.dt.hour

    lo, hi = utc_bounds(*BASELINE)
    base = p[p["eligible"] & (p["hour_utc"] >= lo) & (p["hour_utc"] < hi)]
    pattern = base.groupby(["Origin", "wd", "hr"])["mean_dep_delay"].mean().rename("pattern")
    p = p.join(pattern, on=["Origin", "wd", "hr"])
    p["resid"] = (p["mean_dep_delay"] - p["pattern"]).where(p["eligible"])
    airports = sorted(p["Origin"].unique())
    return p, airports


def window_matrix(panel: pd.DataFrame, airports, start, end) -> pd.DataFrame:
    lo, hi = utc_bounds(start, end)
    w = panel[(panel["hour_utc"] >= lo) & (panel["hour_utc"] < hi)]
    Y = w.pivot(index="hour_utc", columns="Origin", values="resid")
    full = pd.date_range(lo, hi - pd.Timedelta(hours=1), freq="h")
    return Y.reindex(index=full, columns=airports)   # keep the full UTC grid


# ---------------------------------------------------------------- Granger
def granger_network(Y: pd.DataFrame, p: int):
    """Conditional pairwise Granger tests on one window. Returns edge table."""
    A = Y.to_numpy(dtype=float)              # T x N, NaN = unusable hour
    T, N = A.shape
    avail = ~np.isnan(A)
    S = np.nansum(A, axis=1)
    C = avail.sum(axis=1)
    names = list(Y.columns)

    def lagged(x, l):
        out = np.full_like(x, np.nan)
        out[l:] = x[:-l]
        return out

    rows = []
    for j in range(N):
        yj = A[:, j]
        Lj = [lagged(yj, l) for l in range(1, p + 1)]
        for i in range(N):
            if i == j:
                continue
            yi = A[:, i]
            cnt = C - avail[:, i] - avail[:, j]
            tot = S - np.where(avail[:, i], yi, 0) - np.where(avail[:, j], yj, 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                mbar = np.where(cnt > 0, tot / cnt, np.nan)
            Lm = [lagged(mbar, l) for l in range(1, p + 1)]
            Li = [lagged(yi, l) for l in range(1, p + 1)]
            Xr = np.column_stack([np.ones(T), *Lj, *Lm])
            Xf = np.column_stack([Xr, *Li])
            ok = ~np.isnan(yj) & ~np.isnan(Xf).any(axis=1)
            n, k = int(ok.sum()), Xf.shape[1]
            rec = {"source": names[i], "target": names[j], "n": n, "success": False,
                   "F": np.nan, "pval": np.nan}
            if n - k >= MIN_RESID_DF:
                y = yj[ok]
                rr = np.linalg.lstsq(Xr[ok], y, rcond=None)[0]
                rf = np.linalg.lstsq(Xf[ok], y, rcond=None)[0]
                rss_r = float(np.sum((y - Xr[ok] @ rr) ** 2))
                rss_f = float(np.sum((y - Xf[ok] @ rf) ** 2))
                if rss_f > 0:
                    F = ((rss_r - rss_f) / p) / (rss_f / (n - k))
                    rec.update(success=True, F=F, pval=float(stats.f.sf(F, p, n - k)))
            rows.append(rec)
    E = pd.DataFrame(rows)
    E["significant"] = False
    s = E["success"]
    E.loc[s, "significant"] = bh(E.loc[s, "pval"].to_numpy())
    return E


def out_degree(E: pd.DataFrame, airports) -> pd.Series:
    return E[E["significant"]].groupby("source").size().reindex(airports, fill_value=0)


# ---------------------------------------------------------------- physical
def load_flights(start: str, end: str) -> pd.DataFrame:
    lo, hi = utc_bounds(start, end)
    lo_ext = lo - pd.Timedelta(days=1)           # find inbound legs before the window
    months = pd.period_range(lo_ext.tz_localize(None) - pd.Timedelta(days=1),
                             hi.tz_localize(None), freq="M")
    cols = ["Origin", "Dest", "Tail_Number", "scheduled_dep_utc",
            "Cancelled", "Diverted", "LateAircraftDelay"]
    parts = []
    for m in months:
        f = FLIGHTS_DIR / f"flights_{m.year}_{m.month:02d}.parquet"
        if f.exists():
            parts.append(pd.read_parquet(f, columns=cols))
    if not parts:
        raise FileNotFoundError(f"No flight files for {start}..{end} in {FLIGHTS_DIR}")
    df = pd.concat(parts, ignore_index=True)
    df["scheduled_dep_utc"] = pd.to_datetime(df["scheduled_dep_utc"], utc=True)
    df = df[(df["scheduled_dep_utc"] >= lo_ext) & (df["scheduled_dep_utc"] < hi)]
    df["in_window"] = df["scheduled_dep_utc"] >= lo
    df["completed"] = df["Cancelled"].eq(0) & df["Diverted"].eq(0)
    return df


def physical_scores(fl: pd.DataFrame, days: int, airports, scope: str):
    """scope = 'broad' (all airports) or 'induced' (61-airport subgraph)."""
    keep = set(airports)
    w = fl[fl["in_window"] & fl["completed"]].copy()
    if scope == "induced":
        w = w[w["Origin"].isin(keep) & w["Dest"].isin(keep)]

    # Route graph: completed flights per day; regular = operates on >= half the days.
    w["date"] = w["scheduled_dep_utc"].dt.floor("D")
    route = w.groupby(["Origin", "Dest"]).agg(flights=("date", "size"), op_days=("date", "nunique"))
    route["per_day"] = route["flights"] / days
    reg = route[route["op_days"] >= days / 2]
    G_reg = nx.DiGraph()
    G_reg.add_edges_from(reg.index)
    reg_out = pd.Series(dict(G_reg.out_degree()), dtype=float)
    btw = pd.Series(nx.betweenness_centrality(G_reg), dtype=float) if G_reg.number_of_nodes() else pd.Series(dtype=float)

    # Rotation graph: late-aircraft minutes at the turnaround airport,
    # credited to the origin of the inbound leg, per day.
    r = fl[fl["Tail_Number"].notna() & fl["Cancelled"].eq(0)].sort_values(["Tail_Number", "scheduled_dep_utc"])
    prev_origin = r.groupby("Tail_Number")["Origin"].shift()
    prev_dest = r.groupby("Tail_Number")["Dest"].shift()
    prev_time = r.groupby("Tail_Number")["scheduled_dep_utc"].shift()
    link = (r["in_window"] & r["completed"] & prev_dest.eq(r["Origin"])
            & ((r["scheduled_dep_utc"] - prev_time) <= pd.Timedelta(hours=24)))
    rot = pd.DataFrame({
        "source": prev_origin[link], "target": r.loc[link, "Origin"],
        "late": r.loc[link, "LateAircraftDelay"].fillna(0).clip(lower=0),
    })
    if scope == "induced":
        rot = rot[rot["source"].isin(keep) & rot["target"].isin(keep)]
    rot_e = rot.groupby(["source", "target"])["late"].sum() / days
    rot_e = rot_e[rot_e > 0]
    rot_out = rot_e.groupby(level=0).sum()

    G_rot = nx.DiGraph()
    G_rot.add_weighted_edges_from((s, t, wt) for (s, t), wt in rot_e.items())
    # Upstream PageRank: reverse edges so score flows back to delay sources.
    pr = pd.Series(nx.pagerank(G_rot.reverse(copy=True), weight="weight"), dtype=float) if G_rot.number_of_nodes() else pd.Series(dtype=float)

    volume = w.groupby("Origin").size() / days
    scores = pd.DataFrame({
        "completed_per_day": volume,
        "regular_out_degree": reg_out,
        "betweenness": btw,
        "rotation_delay": rot_out,
        "upstream_pagerank": pr,
    }).reindex(airports)
    scores[["regular_out_degree", "rotation_delay"]] = scores[["regular_out_degree", "rotation_delay"]].fillna(0)
    edges = {"rotation": set(rot_e.index), "regular_route": set(reg.index)}
    return scores, edges


# ---------------------------------------------------------------- analyses
def usable_hours(panel, airports):
    rows = []
    for name, (s, e) in REF_WINDOWS.items():
        lo, hi = utc_bounds(s, e)
        w = panel[(panel["hour_utc"] >= lo) & (panel["hour_utc"] < hi)]
        g = w.groupby("Origin").agg(total_hours=("hour_utc", "size"),
                                    usable_hours=("eligible", "sum"))
        g = g.reindex(airports)
        g["usable_share"] = g["usable_hours"] / g["total_hours"]
        g.insert(0, "window", name)
        rows.append(g.rename_axis("Origin").reset_index())
    return pd.concat(rows, ignore_index=True)


def reference_comparisons(panel, airports, uh):
    summary, airport_rows, lag_rows = [], [], []
    for name, (s, e) in REF_WINDOWS.items():
        t0 = time.time()
        days = (pd.Timestamp(e) - pd.Timestamp(s)).days + 1
        Y = window_matrix(panel, airports, s, e)
        nets = {p: granger_network(Y, p) for p in LAGS}
        nets[1].assign(window=name).to_csv(OUT / f"granger_edges_{name}_lag1.csv", index=False)
        deg = {p: out_degree(nets[p], airports) for p in LAGS}
        for p in LAGS:
            lag_rows.append({"window": name, "lag": p,
                             "successful_tests": int(nets[p]["success"].sum()),
                             "significant_edges": int(nets[p]["significant"].sum()),
                             "spearman_vs_lag1": spearman(deg[p], deg[1])})

        u = uh[uh["window"] == name].set_index("Origin")
        tested_out = nets[1][nets[1]["success"]].groupby("source").size().reindex(airports, fill_value=0)
        try:
            fl = load_flights(s, e)
        except FileNotFoundError as err:
            print(f"  {name}: {err} -> Granger-only results")
            summary.append({"window": name, "scope": "granger_only", "days": days,
                            "granger_edges": int(nets[1]["significant"].sum()),
                            "successful_tests": int(nets[1]["success"].sum()),
                            "rho_outdeg_usable_hours": spearman(deg[1], u["usable_hours"]),
                            "rho_outdeg_tested_out": spearman(deg[1], tested_out)})
            a = pd.DataFrame({"granger_out_lag1": deg[1], "granger_out_lag2": deg[2],
                              "granger_out_lag3": deg[3], "successful_out_tests_lag1": tested_out})
            a = a.join(u[["total_hours", "usable_hours", "usable_share"]])
            a.insert(0, "window", name)
            airport_rows.append(a.rename_axis("Origin").reset_index())
            continue
        phys = {}
        for scope in ("broad", "induced"):
            sc, edges = physical_scores(fl, days, airports, scope)
            phys[scope] = sc
            g1 = deg[1]
            adj_g = volume_adjust(g1.astype(float), sc["completed_per_day"])
            adj_r = volume_adjust(np.log1p(sc["rotation_delay"]), sc["completed_per_day"])
            gr_edges = set(map(tuple, nets[1].loc[nets[1]["significant"], ["source", "target"]].to_numpy()))
            tested = set(map(tuple, nets[1].loc[nets[1]["success"], ["source", "target"]].to_numpy()))
            rot_tested = edges["rotation"] & tested
            row = {
                "window": name, "scope": scope, "days": days,
                "granger_edges": len(gr_edges), "successful_tests": len(tested),
                "rho_rotation": spearman(g1, sc["rotation_delay"]),
                "rho_rotation_adj": spearman(adj_g, adj_r),
                "rho_volume": spearman(g1, sc["completed_per_day"]),
                "rho_regular_out": spearman(g1, sc["regular_out_degree"]),
                "rho_betweenness": spearman(g1, sc["betweenness"]),
                "rho_upstream_pr": spearman(g1, sc["upstream_pagerank"]),
                "top10_shared": len(top_set(g1) & top_set(sc["rotation_delay"])),
                "top10_size_granger": len(top_set(g1)),
                "top10_size_rotation": len(top_set(sc["rotation_delay"])),
                "edge_jaccard_rotation": jaccard(gr_edges, edges["rotation"] & tested),
                "granger_in_rotation": len(gr_edges & edges["rotation"]),
                "granger_in_regular_route": len(gr_edges & edges["regular_route"]),
                "rotation_prevalence_tested": len(rot_tested) / len(tested) if tested else np.nan,
                "rho_outdeg_usable_hours": spearman(g1, u["usable_hours"]),
                "rho_outdeg_tested_out": spearman(g1, tested_out),
            }
            summary.append(row)
        # Does restricting to the induced graph change physical ranks?
        for col in ["rotation_delay", "regular_out_degree", "betweenness", "upstream_pagerank"]:
            summary[-1][f"rho_broad_vs_induced_{col}"] = spearman(phys["broad"][col], phys["induced"][col])

        a = phys["induced"].add_suffix("_induced").join(phys["broad"].add_suffix("_broad"))
        a["granger_out_lag1"] = deg[1]
        a["granger_out_lag2"] = deg[2]
        a["granger_out_lag3"] = deg[3]
        a["successful_out_tests_lag1"] = tested_out
        a = a.join(u[["total_hours", "usable_hours", "usable_share"]])
        a.insert(0, "window", name)
        airport_rows.append(a.rename_axis("Origin").reset_index())
        print(f"  {name}: done in {time.time() - t0:.0f}s")
    return (pd.DataFrame(summary), pd.concat(airport_rows, ignore_index=True),
            pd.DataFrame(lag_rows))


def stability(panel, airports):
    lo = pd.Timestamp(STABILITY_SPAN[0])
    hi = pd.Timestamp(STABILITY_SPAN[1])
    degs = {}
    for L in STABILITY_LENGTHS:
        starts = pd.date_range(lo, hi - pd.Timedelta(days=L - 1), freq=f"{L}D")
        for st in starts:
            en = st + pd.Timedelta(days=L - 1)
            Y = window_matrix(panel, airports, st.date().isoformat(), en.date().isoformat())
            degs[(L, st)] = out_degree(granger_network(Y, 1), airports)
        print(f"  length {L}: {len(starts)} windows")

    adj_rows = []
    for L in STABILITY_LENGTHS:
        keys = sorted(k for k in degs if k[0] == L)
        for a, b in zip(keys, keys[1:]):
            adj_rows.append({"length": L, "start_a": a[1].date(), "start_b": b[1].date(),
                             "spearman": spearman(degs[a], degs[b]),
                             "top10_jaccard": jaccard(top_set(degs[a]), top_set(degs[b])),
                             "edges_a": int(degs[a].sum())})
    nest_rows = []
    for (L, st), ref in [(k, v) for k, v in degs.items() if k[0] == 28]:
        for sub in (7, 14):
            for k2, d2 in degs.items():
                if k2[0] == sub and st <= k2[1] and k2[1] + pd.Timedelta(days=sub - 1) <= st + pd.Timedelta(days=27):
                    nest_rows.append({"sub_length": sub, "ref_start": st.date(), "sub_start": k2[1].date(),
                                      "spearman_vs_28d": spearman(d2, ref),
                                      "top10_jaccard_vs_28d": jaccard(top_set(d2), top_set(ref))})
    long = pd.concat([d.rename("out_degree").rename_axis("Origin").reset_index().assign(length=L, start=st.date())
                      for (L, st), d in degs.items()], ignore_index=True)
    return pd.DataFrame(adj_rows), pd.DataFrame(nest_rows), long


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-stability", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print("Loading panel ...")
    panel, airports = load_panel()
    print(f"  {len(airports)} airports")

    uh = usable_hours(panel, airports)
    uh.to_csv(OUT / "usable_hours.csv", index=False)

    print("Reference windows ...")
    summ, per_airport, lags = reference_comparisons(panel, airports, uh)
    summ.to_csv(OUT / "aligned_comparison_summary.csv", index=False)
    per_airport.to_csv(OUT / "aligned_airport_scores.csv", index=False)
    lags.to_csv(OUT / "lag_sensitivity.csv", index=False)

    result = {"reference": summ.to_dict(orient="records"), "lags": lags.to_dict(orient="records")}
    if not args.skip_stability:
        print("Stability windows (this is the slow part) ...")
        adj, nest, long = stability(panel, airports)
        long.to_csv(OUT / "stability_window_degrees.csv", index=False)
        adj.to_csv(OUT / "stability_adjacent.csv", index=False)
        nest.to_csv(OUT / "stability_nested.csv", index=False)
        def flat(df):
            df = df.round(3)
            df.columns = ["_".join(map(str, c)) for c in df.columns]
            return {str(k): v for k, v in df.to_dict(orient="index").items()}
        result["stability_adjacent"] = flat(adj.groupby("length")[["spearman", "top10_jaccard"]].describe())
        result["stability_nested"] = flat(nest.groupby("sub_length")[["spearman_vs_28d", "top10_jaccard_vs_28d"]].describe())

    with open(OUT / "final_summary.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"Done. Zip and share the folder: {OUT.resolve()}")


if __name__ == "__main__":
    main()
