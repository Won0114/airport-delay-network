"""Smoothed event-to-control ratios of rotation delay (Section 4, event tests).

Usage:
    python event_ratios.py <physical_part1_dir> <out_dir>

For airport a and event e: (E + 10) / (C + 10), where E is the mean daily rotation
delay sent from a during the event and C the same quantity on the same calendar
dates in the other two years (Part 1 tables physical_<event>_vs_matched.csv).
The placebo max-p values in the report come from the Part 1 analysis of the full
36-month flight tables, which are too large for this repository.
"""
import sys
from pathlib import Path

import pandas as pd

EVENTS = ["shutdown_flight_cuts", "shutdown_other_days", "newark_atc_outage",
          "crowdstrike_it_outage"]


def main(pdir, out):
    pdir, out = Path(pdir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ev in EVENTS:
        d = pd.read_csv(pdir / f"physical_{ev}_vs_matched.csv", index_col=0)
        d["smoothed_ratio"] = (d["delay_out_per_day"] + 10) / (d["delay_out_per_day_matched"] + 10)
        d["event"] = ev
        rows.append(d.reset_index())
    r = pd.concat(rows).sort_values(["event", "smoothed_ratio"], ascending=[True, False])
    r.to_csv(out / "event_smoothed_ratios.csv", index=False)
    print(r.groupby("event").head(3)[["event", "airport", "smoothed_ratio",
                                      "departures_per_day_ratio"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
