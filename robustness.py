"""Robustness checks promised in the proposal.

1. Alternative hourly delay measures (median delay, share delayed 15+ min, cancellation rate)
2. Stricter usable-hour rule (>= 5 completed flights instead of 3)
3. FAA-40 membership of top airports
4. Granger edges on direct (regular) routes and rotation links vs a degree-preserving null
5. RQ1 top-10 tables and volume-adjusted leaders

Inputs: processed/final/airport_hourly.parquet, physical_network/
Output: reports/robustness/
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import final_analysis as fa

PHYS = Path("physical_network")
OUT = Path("reports/robustness")
WIN = {"newark_34d": ("newark_atc_outage", "2025-04-28", "2025-05-31"),
       "faa_cuts": ("shutdown_flight_cuts", "2025-11-07", "2025-11-17"),
       "march": ("normal", "2025-03-01", "2025-03-28")}


def panel_with(metric, min_completed=3):
    p = pd.read_parquet(fa.PANEL)
    p["hour_utc"] = pd.to_datetime(p["hour_utc"], utc=True)
    ok = p["counts_complete"].fillna(False).astype(bool)
    if metric != "cancel_rate":
        ok &= p["delay_available"].fillna(False).astype(bool) & (p["n_completed"].fillna(0) >= min_completed)
    else:
        ok &= p["n_scheduled"].fillna(0) >= min_completed
    p["eligible"] = ok
    local = pd.to_datetime(p["local_hour_start"])
    p["wd"], p["hr"] = local.dt.weekday, local.dt.hour
    lo, hi = fa.utc_bounds(*fa.BASELINE)
    base = p[ok & (p["hour_utc"] >= lo) & (p["hour_utc"] < hi)]
    pat = base.groupby(["Origin", "wd", "hr"])[metric].mean().rename("pattern")
    p = p.join(pat, on=["Origin", "wd", "hr"])
    p["resid"] = (p[metric].astype(float) - p["pattern"]).where(ok)
    return p


def degree_preserving_null(sig, tested, target_set, n_rep=500, seed=0):
    """Expected overlap of a random edge set with the same out- and in-degrees, drawn
    only from tested pairs (directed edge swaps)."""
    rng = np.random.default_rng(seed)
    edges = list(sig)
    tested = set(tested)
    obs = len(sig & target_set)
    sims = []
    for _ in range(n_rep):
        E = edges.copy()
        S = set(E)
        for _ in range(10 * len(E)):
            i, j = rng.integers(len(E), size=2)
            (a, b), (c, d) = E[i], E[j]
            if a == d or c == b or (a, d) in S or (c, b) in S:
                continue
            if (a, d) not in tested or (c, b) not in tested:
                continue
            S -= {(a, b), (c, d)}
            S |= {(a, d), (c, b)}
            E[i], E[j] = (a, d), (c, b)
        sims.append(len(S & target_set))
    sims = np.array(sims)
    return obs, sims.mean(), sims.std(), float((sims >= obs).mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    airports = None
    # --- 1 & 2: alternative measures and stricter threshold
    variants = {"mean_delay": ("mean_dep_delay", 3), "mean_delay_min5": ("mean_dep_delay", 5),
                "median_delay": ("median_dep_delay", 3), "share_del15": ("share_dep_del15", 3),
                "cancel_rate": ("cancel_rate", 3)}
    deg = {}
    for v, (metric, mc) in variants.items():
        p = panel_with(metric, mc)
        airports = sorted(p["Origin"].unique())
        for w, (_, gs, ge) in WIN.items():
            E = fa.granger_network(fa.window_matrix(p, airports, gs, ge), 1)
            deg[(v, w)] = (fa.out_degree(E, airports).astype(float), E)
        print("variant", v)
    rows = []
    for w, (period, _, _) in WIN.items():
        phys = pd.read_csv(PHYS / f"physical_{period}_airports.csv").set_index("airport").reindex(airports)
        base = deg[("mean_delay", w)][0]
        for v in variants:
            g, E = deg[(v, w)]
            rows.append({"window": w, "variant": v, "sig_edges": int(E["significant"].sum()),
                         "successful_tests": int(E["success"].sum()),
                         "rho_vs_mean_delay": fa.spearman(g, base),
                         "rho_vs_rotation": fa.spearman(g, phys["delay_out_per_day"]),
                         "rho_vs_volume": fa.spearman(g, phys["departures_per_day"]),
                         "LGA_outdeg": int(g["LGA"]), "MEM_outdeg": int(g["MEM"])})
    pd.DataFrame(rows).to_csv(OUT / "alt_measures.csv", index=False)

    # --- 3, 4, 5
    faa40 = pd.read_csv(PHYS / "physical_shutdown_flight_cuts_airports.csv").set_index("airport")["faa40"]
    top_rows, ov_rows = [], []
    for w, (period, _, _) in WIN.items():
        phys = pd.read_csv(PHYS / f"physical_{period}_airports.csv").set_index("airport").reindex(airports)
        g, E = deg[("mean_delay", w)]
        vol = phys["departures_per_day"]
        gadj = fa.volume_adjust(g, vol)
        for name, s in (("volume", vol), ("rotation", phys["delay_out_per_day"]),
                        ("route_outdeg", phys["route_out_degree"]), ("granger", g),
                        ("granger_adj", gadj), ("rotation_adj", phys["volume_adjusted"])):
            top = s.sort_values(ascending=False).head(10)
            top_rows.append({"window": w, "measure": name, "top10": " ".join(top.index),
                             "faa40_in_top10": int(faa40.reindex(top.index).fillna(False).sum())})
        sig = set(map(tuple, E.loc[E["significant"], ["source", "target"]].to_numpy()))
        tested = set(map(tuple, E.loc[E["success"], ["source", "target"]].to_numpy()))
        keep = set(airports)
        rot = pd.read_csv(PHYS / f"rotation_{period}_base_edges.csv")
        rot = set(map(tuple, rot[(rot.weight > 0) & rot.source.isin(keep) & rot.target.isin(keep)][["source", "target"]].to_numpy()))
        rt = pd.read_csv(PHYS / f"route_{period}_base_edges.csv")
        rt = set(map(tuple, rt[(rt.weight > 0) & (rt.day_share >= 0.5) & rt.source.isin(keep) & rt.target.isin(keep)][["source", "target"]].to_numpy()))
        for lab, tgt in (("rotation", rot), ("regular_route", rt)):
            obs, mu, sd, pval = degree_preserving_null(sig, tested, tgt & tested)
            ov_rows.append({"window": w, "physical": lab, "granger_edges": len(sig), "observed_overlap": obs,
                            "null_mean": round(mu, 1), "null_sd": round(sd, 2), "z": round((obs - mu) / sd, 2) if sd else np.nan,
                            "p_upper": pval, "prevalence_tested": len(tgt & tested) / len(tested)})
        # FAA40 comparison of out-degree
        f = faa40.reindex(airports).fillna(False).astype(bool)
        ov_rows.append({"window": w, "physical": "faa40_mean_outdeg", "observed_overlap": round(g[f].mean(), 2),
                        "null_mean": round(g[~f].mean(), 2)})
    pd.DataFrame(top_rows).to_csv(OUT / "top10_tables.csv", index=False)
    pd.DataFrame(ov_rows).to_csv(OUT / "edge_overlap_null.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
