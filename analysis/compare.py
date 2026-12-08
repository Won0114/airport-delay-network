"""Compare Granger and physical networks on the same UTC windows.

Usage:
    python compare.py <granger_dir> <physical_dir> <airport_hourly.parquet> <out_dir>

Outputs airport-level rank correlations (raw and volume-adjusted), top-k lists,
and edge overlap against a degree-preserving null (500 swap randomisations).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

WINDOWS = {"normal": ("2025-03-01", "2025-03-28"),
           "newark": ("2025-04-28", "2025-05-31"),
           "faa_cuts": ("2025-11-07", "2025-11-17"),
           "faa_cuts_10d": ("2025-11-07", "2025-11-16")}


def rho(a, b):
    return spearmanr(a, b).statistic


def resid(y, x):
    b = np.polyfit(x, y, 1)
    return y - np.polyval(b, x)


def top_set(s, k=10):
    s = s.sort_values(ascending=False)
    return set(s[s >= s.iloc[k - 1]].index)


def top_list(s, k=6):
    return " ".join(s.sort_values(ascending=False, kind="mergesort").index[:k])


def degree_preserving_null(edges, tested, phys, n=500, seed=0):
    """Swap targets of random edge pairs; keep only swaps that stay among tested pairs."""
    rng = np.random.default_rng(seed)
    E = [tuple(e) for e in edges]
    tested = set(tested)
    out = []
    for _ in range(n):
        cur = list(E)
        cur_set = set(cur)
        for _ in range(10 * len(cur)):
            i, j = rng.integers(len(cur), size=2)
            (a, b), (c, d) = cur[i], cur[j]
            if a == c or b == d:
                continue
            n1, n2 = (a, d), (c, b)
            if a == d or c == b or n1 in cur_set or n2 in cur_set:
                continue
            if n1 not in tested or n2 not in tested:
                continue
            cur_set -= {cur[i], cur[j]}
            cur[i], cur[j] = n1, n2
            cur_set |= {n1, n2}
        out.append(sum(e in phys for e in cur))
    return np.array(out)


def main(gdir, pdir, parquet, out):
    gdir, pdir, out = Path(gdir), Path(pdir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    h = pd.read_parquet(parquet, columns=["hour_utc", "Origin", "n_completed"])
    rows, tops, overlap = [], [], []
    for name, (a, b) in WINDOWS.items():
        D = (pd.Timestamp(b) - pd.Timestamp(a)).days + 1
        e = pd.read_csv(gdir / f"edges_{name}_lag1.csv")
        uh = pd.read_csv(gdir / f"usable_hours_{name}.csv", index_col=0)["usable_hours"]
        aps = sorted(uh.index)
        od = e[e.significant].groupby("source").size().reindex(aps, fill_value=0)
        t0, t1 = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC") + pd.Timedelta(hours=23)
        hw = h[(h.hour_utc >= t0) & (h.hour_utc <= t1)]
        vol = hw.groupby("Origin")["n_completed"].sum().reindex(aps) / D
        lv = np.log(vol)
        od_adj = pd.Series(resid(od.to_numpy(float), lv.to_numpy()), index=aps)
        res = {"window": name, "sig_edges": int(e.significant.sum()), "tests": int(e.success.sum()),
               "rho_volume": rho(od, vol), "rho_usable_hours": rho(od, uh)}
        pw = name if (pdir / f"physical_scores_{name}_induced.csv").exists() else "faa_cuts"
        res["physical_window"] = pw
        for scope in ("full", "induced"):
            p = pd.read_csv(pdir / f"physical_scores_{pw}_{scope}.csv", index_col=0).reindex(aps)
            res[f"rho_rotation_{scope}"] = rho(od, p["rotation_delay"])
            res[f"rho_upstream_pr_{scope}"] = rho(od, p["upstream_pagerank"])
            res[f"rho_routedeg_{scope}"] = rho(od, p["route_out_degree"])
            if scope == "induced":
                rot_adj = pd.Series(resid(np.log1p(p["rotation_delay"]).to_numpy(), lv.to_numpy()), index=aps)
                res["rho_adjusted"] = rho(od_adj, rot_adj)
                res["rho_rotation_volume"] = rho(p["rotation_delay"], vol)
                tg, tr = top_set(od), top_set(p["rotation_delay"])
                res["shared_top10"] = len(tg & tr)
                res["top10_sizes"] = f"{len(tg)}/{len(tr)}"
                tops.append({"window": name,
                             "flights": top_list(vol), "route_outdeg": top_list(p["route_out_degree"]),
                             "rotation": top_list(p["rotation_delay"]), "granger": top_list(od),
                             "rotation_voladj": top_list(rot_adj), "granger_voladj": top_list(od_adj)})
                ranks = pd.DataFrame({"granger_outdeg": od, "usable_hours": uh,
                                      "completed_per_day": vol,
                                      "rotation_delay": p["rotation_delay"],
                                      "rotation_rank": p["rotation_delay"].rank(ascending=False, method="min"),
                                      "granger_voladj": od_adj, "rotation_voladj": rot_adj})
                ranks.to_csv(out / f"airport_ranks_{name}.csv", index_label="airport")
        rows.append(res)
        if name == "faa_cuts_10d":
            continue
        # edge overlap on tested pairs, induced graph
        s = e[e.success]
        tested = list(zip(s.source, s.target))
        sig = list(zip(s[s.significant].source, s[s.significant].target))
        rot = pd.read_csv(pdir / f"rotation_edges_{name}.csv")
        route = pd.read_csv(pdir / f"route_edges_{name}.csv")
        phys_rot = set(zip(rot[rot.minutes > 0].a, rot[rot.minutes > 0].b))
        phys_route = set(zip(route[route.regular].Origin, route[route.regular].Dest))
        for label, P in (("rotation", phys_rot), ("route", phys_route)):
            obs = sum(x in P for x in sig)
            null = degree_preserving_null(sig, tested, P)
            overlap.append(dict(window=name, link=label, observed=obs, edges=len(sig),
                                tested_share=np.mean([x in P for x in tested]),
                                null_mean=null.mean(), null_sd=null.std(ddof=1),
                                z=(obs - null.mean()) / null.std(ddof=1),
                                p_one_sided=(np.sum(null >= obs) + 1) / (len(null) + 1)))
            print(overlap[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "rank_comparisons.csv", index=False)
    pd.DataFrame(tops).to_csv(out / "top_airports.csv", index=False)
    pd.DataFrame(overlap).to_csv(out / "edge_overlap.csv", index=False)
    print(pd.DataFrame(rows).T)
    print(pd.DataFrame(tops).T)


if __name__ == "__main__":
    main(*sys.argv[1:5])
