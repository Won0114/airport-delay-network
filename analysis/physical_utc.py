"""Route and aircraft-rotation networks on the UTC comparison windows.

Usage:
    python physical_utc.py <raw_dir> <airport_timezones.csv> <airports.csv> <out_dir>

<raw_dir> holds the BTS monthly zips bts_2025_02/03/04/05/11.zip (February supplies
inbound legs for rotations early on March 1). Flights are
assigned to a window by the scheduled UTC departure hour of the outbound leg.

Route network: w_ab = completed flights a->b per day. A route is regular if it
operates on at least half of the window's days.
Rotation network: consecutive completed legs of one tail number, ordered by
actual departure time, form a link a->b->. when the first leg ends where the
second starts, scheduled ground time is in [0, 360] min and actual ground time
is >= 0. w_ab = late-aircraft minutes of the outbound leg per day; the rotation
delay of a is its out-strength. Two scopes: the full BTS graph and the graph
induced on the 61 study airports.
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["FlightDate", "Tail_Number", "Origin", "Dest", "CRSDepTime",
        "DepDelay", "CRSElapsedTime", "ActualElapsedTime",
        "Cancelled", "Diverted", "LateAircraftDelay"]
WINDOWS = {
    "normal": ("2025-03-01", "2025-03-28"),
    "newark": ("2025-04-28", "2025-05-31"),
    "faa_cuts": ("2025-11-07", "2025-11-17"),
    "faa_cuts_10d": ("2025-11-07", "2025-11-16"),
}


def load_flights(raw, tz):
    frames = []
    for f in sorted(Path(raw).glob("bts_*.zip")):
        z = zipfile.ZipFile(f)
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        frames.append(pd.read_csv(z.open(name), usecols=COLS, low_memory=False))
    d = pd.concat(frames, ignore_index=True)
    hhmm = d["CRSDepTime"].astype(int)
    local = (pd.to_datetime(d["FlightDate"])
             + pd.to_timedelta(hhmm // 100, unit="h") + pd.to_timedelta(hhmm % 100, unit="m"))
    zones = d["Origin"].map(tz)
    parts = []
    for zone, idx in d.groupby(zones).groups.items():
        parts.append(local.loc[idx].dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
                     .dt.tz_convert("UTC"))
    d["dep_utc"] = pd.concat(parts).reindex(d.index)
    d = d[d["dep_utc"].notna()].copy()
    d["completed"] = (d["Cancelled"] == 0) & (d["Diverted"] == 0)
    return d


def rotation_links(d):
    c = d[d["completed"] & d["Tail_Number"].notna() & d["DepDelay"].notna()
          & d["ActualElapsedTime"].notna()].copy()
    c["act_dep"] = c["dep_utc"] + pd.to_timedelta(c["DepDelay"], unit="m")
    c["act_arr"] = c["act_dep"] + pd.to_timedelta(c["ActualElapsedTime"], unit="m")
    c["sch_arr"] = c["dep_utc"] + pd.to_timedelta(c["CRSElapsedTime"], unit="m")
    c = c.sort_values(["Tail_Number", "act_dep"])
    prev = c.groupby("Tail_Number").shift(1)
    link = pd.DataFrame({
        "a": prev["Origin"], "b": c["Origin"], "prev_dest": prev["Dest"],
        "dep_utc": c["dep_utc"],
        "sch_ground": (c["dep_utc"] - prev["sch_arr"]).dt.total_seconds() / 60,
        "act_ground": (c["act_dep"] - prev["act_arr"]).dt.total_seconds() / 60,
        "late_aircraft": c["LateAircraftDelay"].fillna(0),
    })
    ok = ((link["prev_dest"] == link["b"]) & link["sch_ground"].between(0, 360)
          & (link["act_ground"] >= 0))
    return link[ok]


def in_window(t, a, b):
    t0 = pd.Timestamp(a, tz="UTC")
    t1 = pd.Timestamp(b, tz="UTC") + pd.Timedelta(days=1)
    return (t >= t0) & (t < t1)


def pagerank(nodes, edges, weight, damping=0.85, iters=200):
    """PageRank on the reversed weighted graph (upstream PageRank)."""
    ix = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    M = np.zeros((n, n))
    for (a, b), w in zip(edges, weight):
        if w > 0:
            M[ix[a], ix[b]] += w        # reversed edge b -> a carries weight
    out = M.sum(axis=0)
    r = np.full(n, 1 / n)
    for _ in range(iters):
        contrib = np.where(out > 0, r / np.where(out > 0, out, 1), 0)
        dangling = r[out == 0].sum()
        r = (1 - damping) / n + damping * (M @ contrib + dangling / n)
    return pd.Series(r, index=nodes)


def main(raw, tzfile, airports, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tz = pd.read_csv(tzfile, encoding="utf-8-sig").set_index("airport")["timezone"]
    study = pd.read_csv(airports)
    study = sorted(study.loc[study["selected"], "airport"])
    d = load_flights(raw, tz)
    links = rotation_links(d)
    for name, (a, b) in WINDOWS.items():
        D = (pd.Timestamp(b) - pd.Timestamp(a)).days + 1
        f = d[in_window(d["dep_utc"], a, b) & d["completed"]]
        f = f.assign(day=f["dep_utc"].dt.date)
        route = (f.groupby(["Origin", "Dest"]).agg(flights=("day", "size"), days=("day", "nunique"))
                 .reset_index())
        route["w"] = route["flights"] / D
        route["regular"] = route["days"] >= D / 2
        route.to_csv(out / f"route_edges_{name}.csv", index=False)
        L = links[in_window(links["dep_utc"], a, b)]
        rot = (L.groupby(["a", "b"]).agg(minutes=("late_aircraft", "sum"), turns=("late_aircraft", "size"))
               .reset_index())
        rot["w"] = rot["minutes"] / D
        rot.to_csv(out / f"rotation_edges_{name}.csv", index=False)
        dep = f.groupby("Origin").size() / D
        for scope in ("full", "induced"):
            if scope == "induced":
                r_ = rot[rot["a"].isin(study) & rot["b"].isin(study)]
                ro = route[route["Origin"].isin(study) & route["Dest"].isin(study)]
                nodes = study
            else:
                r_, ro = rot, route
                nodes = sorted(set(rot["a"]) | set(rot["b"]) | set(route["Origin"]) | set(route["Dest"]))
            s = r_.groupby("a")["w"].sum().reindex(nodes, fill_value=0)
            turns = r_.groupby("a")["turns"].sum().reindex(nodes, fill_value=0)
            pr = pagerank(nodes, list(zip(r_["a"], r_["b"])), r_["w"].to_numpy())
            reg = ro[ro["regular"]]
            outdeg = reg.groupby("Origin").size().reindex(nodes, fill_value=0)
            dp = dep.reindex(nodes, fill_value=0)
            x, y = np.log1p(dp), np.log1p(s)
            beta = np.polyfit(x, y, 1)
            score = pd.DataFrame({
                "departures_per_day": dp, "route_out_degree": outdeg,
                "rotation_delay": s, "delay_per_turn": s * D / turns.replace(0, np.nan),
                "upstream_pagerank": pr, "rotation_vol_adj": y - np.polyval(beta, x),
            })
            score.loc[study].to_csv(out / f"physical_scores_{name}_{scope}.csv", index_label="airport")
        print(name, D, len(f), len(L), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
