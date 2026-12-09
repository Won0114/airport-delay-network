"""Convert Part 1 aligned-window outputs (aligned_windows.py) to the format compare.py reads.

Usage:
    python part1_aligned.py <part1_utc_dir> <out_dir>

<part1_utc_dir> holds part3_rankings.csv and edges_<window>_induced61_{rotation,route}.csv
from Part 1. Rotation links there are selected by the scheduled UTC departure hour of
the second leg, with +-2 days of context so links across the window edge are complete;
route networks use the local flight dates the window covers.
"""
import sys
from pathlib import Path

import pandas as pd

WINDOWS = {"march": "normal", "newark": "newark", "faa": "faa_cuts"}


def main(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(src / "part3_rankings.csv")
    for fw, w in WINDOWS.items():
        for scope, tag in (("induced61", "induced"), ("full", "full")):
            t = r[(r.window == fw) & (r.scope == scope)].set_index("airport")
            pd.DataFrame({
                "departures_per_day": t["completed_per_day"],
                "route_out_degree": t["route_out_degree"],
                "rotation_delay": t["delay_out_per_day"],
                "delay_per_turn": t["delay_out_per_turnaround"],
                "upstream_pagerank": t["upstream_pagerank"],
                "rotation_vol_adj": t["volume_adjusted"],
            }).sort_index().to_csv(out / f"physical_scores_{w}_{tag}.csv", index_label="airport")
        rot = pd.read_csv(src / f"edges_{fw}_induced61_rotation.csv")
        pd.DataFrame({"a": rot["src"], "b": rot["dst"], "minutes": rot["weight"],
                      "turns": rot["links"], "w": rot["weight_per_day"]}
                     ).to_csv(out / f"rotation_edges_{w}.csv", index=False)
        route = pd.read_csv(src / f"edges_{fw}_induced61_route.csv")
        pd.DataFrame({"Origin": route["src"], "Dest": route["dst"], "w": route["flown_per_day"],
                      "regular": route["day_share"] >= 0.5}
                     ).to_csv(out / f"route_edges_{w}.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
