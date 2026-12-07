"""Window- and scope-aligned comparison using the team's Part 1 physical outputs.

Instructor items 1 and 2:
  (1) align physical and Granger windows
      - Newark: Granger re-estimated on the physical window Apr 28 - May 31 (34 days)
      - FAA cuts: both use Nov 7 - 17 (11 days)
      - Normal: physical = 906 pooled normal days; Granger = March 2025 (context only,
        the weather calendar needs flight-level weather-delay data)
  (2) align graph scope: physical scores recomputed on the graph induced on the
      61 study airports from the Part 1 edge lists, next to the broad-graph scores.

Inputs: processed/final/airport_hourly.parquet, physical_network/ (Part 1 export)
Output: reports/aligned/
"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import final_analysis as fa

PHYS = Path(sys.argv[1] if len(sys.argv) > 1 else "physical_network")
OUT = Path("reports/aligned")

PAIRS = {  # name: (physical period, Granger start, Granger end, aligned?)
    "normal_vs_march": ("normal", "2025-03-01", "2025-03-28", "context"),
    "newark_28d": ("newark_atc_outage", "2025-04-28", "2025-05-25", "overlap (28 vs 34 d)"),
    "newark_34d": ("newark_atc_outage", "2025-04-28", "2025-05-31", "aligned"),
    "faa_cuts": ("shutdown_flight_cuts", "2025-11-07", "2025-11-17", "aligned"),
}


def induced_scores(period, airports):
    keep = set(airports)
    rot = pd.read_csv(PHYS / f"rotation_{period}_base_edges.csv")
    rot = rot[rot["source"].isin(keep) & rot["target"].isin(keep)]
    rot_pos = rot[rot["weight"] > 0]
    out_strength = rot_pos.groupby("source")["weight"].sum()
    G = nx.DiGraph()
    G.add_nodes_from(airports)
    G.add_weighted_edges_from(rot_pos[["source", "target", "weight"]].itertuples(index=False))
    upr = pd.Series(nx.pagerank(G.reverse(copy=True), weight="weight"))

    route = pd.read_csv(PHYS / f"route_{period}_base_edges.csv")
    route = route[route["source"].isin(keep) & route["target"].isin(keep)
                  & (route["weight"] > 0) & (route["day_share"] >= 0.5)]
    R = nx.DiGraph()
    R.add_nodes_from(airports)
    R.add_edges_from(route[["source", "target"]].itertuples(index=False))
    s = pd.DataFrame({
        "delay_out_per_day": out_strength,
        "upstream_pagerank": upr,
        "route_out_degree": pd.Series(dict(R.out_degree())),
        "route_betweenness": pd.Series(nx.betweenness_centrality(R)),
    }).reindex(airports)
    s["delay_out_per_day"] = s["delay_out_per_day"].fillna(0)
    rot_edges = set(map(tuple, rot_pos[["source", "target"]].to_numpy()))
    route_edges = set(map(tuple, route[["source", "target"]].to_numpy()))
    return s, rot_edges, route_edges


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel, airports = fa.load_panel()
    rows, per_airport = [], []
    for name, (period, gs, ge, status) in PAIRS.items():
        Y = fa.window_matrix(panel, airports, gs, ge)
        E = fa.granger_network(Y, 1)
        E.to_csv(OUT / f"granger_edges_{name}.csv", index=False)
        g = fa.out_degree(E, airports).astype(float)
        sig = set(map(tuple, E.loc[E["significant"], ["source", "target"]].to_numpy()))
        tested = set(map(tuple, E.loc[E["success"], ["source", "target"]].to_numpy()))

        broad = pd.read_csv(PHYS / f"physical_{period}_airports.csv").set_index("airport").reindex(airports)
        vol = broad["departures_per_day"]
        ind, rot_edges, route_edges = induced_scores(period, airports)
        g_adj = fa.volume_adjust(g, vol)

        for scope, sc in (("broad", broad), ("induced", ind)):
            r_adj = fa.volume_adjust(np.log(sc["delay_out_per_day"].clip(lower=1e-6)), vol)
            row = {"comparison": name, "physical_period": period, "granger_window": f"{gs}..{ge}",
                   "alignment": status, "scope": scope,
                   "granger_edges": len(sig), "successful_tests": len(tested),
                   "rho_rotation": fa.spearman(g, sc["delay_out_per_day"]),
                   "rho_rotation_adj": fa.spearman(g_adj, r_adj),
                   "rho_upstream_pr": fa.spearman(g, sc["upstream_pagerank"]),
                   "rho_route_outdeg": fa.spearman(g, sc["route_out_degree"]),
                   "rho_betweenness": fa.spearman(g, sc["route_betweenness"]),
                   "rho_volume": fa.spearman(g, vol),
                   "top10_shared": len(fa.top_set(g) & fa.top_set(sc["delay_out_per_day"])),
                   "top10_sizes": f"{len(fa.top_set(g))}/{len(fa.top_set(sc['delay_out_per_day']))}"}
            if scope == "induced":
                for col in ["delay_out_per_day", "upstream_pagerank", "route_out_degree", "route_betweenness"]:
                    row[f"rho_broad_vs_induced_{col}"] = fa.spearman(broad[col], ind[col])
                rt = rot_edges & tested
                ro = route_edges & tested
                row.update({
                    "granger_edges_on_rotation": len(sig & rot_edges),
                    "share_granger_on_rotation": len(sig & rot_edges) / len(sig) if sig else np.nan,
                    "rotation_prevalence_tested": len(rt) / len(tested),
                    "edge_jaccard_rotation": fa.jaccard(sig, rt),
                    "granger_edges_on_regular_route": len(sig & route_edges),
                    "route_prevalence_tested": len(ro) / len(tested),
                })
            rows.append(row)

        a = pd.DataFrame({"granger_out": g, "volume": vol,
                          "rotation_broad": broad["delay_out_per_day"],
                          "rotation_induced": ind["delay_out_per_day"],
                          "upr_broad": broad["upstream_pagerank"], "upr_induced": ind["upstream_pagerank"]})
        a.insert(0, "comparison", name)
        per_airport.append(a.rename_axis("airport").reset_index())
        print(f"{name}: {len(sig)} Granger edges")

    pd.DataFrame(rows).to_csv(OUT / "aligned_summary.csv", index=False)
    pd.concat(per_airport).to_csv(OUT / "aligned_airport_scores.csv", index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
