"""Robustness and airport-level checks reported in Section 5.4.

Usage:
    python robustness.py <granger_dir> <stability_dir> <compare_dir> <airports.csv> <out_dir>
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr


def od(path, aps):
    e = pd.read_csv(path)
    return e[e.significant].groupby("source").size().reindex(aps, fill_value=0)


def main(gdir, sdir, cdir, airports, out):
    gdir, sdir, cdir, out = map(Path, (gdir, sdir, cdir, out))
    out.mkdir(parents=True, exist_ok=True)
    ap = pd.read_csv(airports)
    faa = set(ap.loc[ap["faa40"], "airport"])
    rows = []
    for w in ("normal", "newark", "faa_cuts"):
        r = pd.read_csv(cdir / f"airport_ranks_{w}.csv", index_col=0)
        aps = list(r.index)
        base = r["granger_outdeg"]
        rec = {"window": w,
               "mean_outdeg_faa40": base[base.index.isin(faa)].mean(),
               "mean_outdeg_other": base[~base.index.isin(faa)].mean()}
        for p in (2, 3):
            o = od(gdir / f"edges_{w}_lag{p}.csv", aps)
            rec[f"rho_lag{p}_vs_lag1"] = spearmanr(o, base).statistic
            rec[f"rho_lag{p}_vs_rotation"] = spearmanr(o, r["rotation_delay"]).statistic
        for s in ("median_dep_delay", "share_dep_del15", "cancel_rate", "min5"):
            f = gdir / (f"edges_{w}_lag1_min5.csv" if s == "min5" else f"edges_{w}_lag1_{s}.csv")
            o = od(f, aps)
            rec[f"edges_{s}"] = int(o.sum())
            rec[f"rho_{s}_vs_mean"] = spearmanr(o, base).statistic
            rec[f"rho_{s}_vs_rotation"] = spearmanr(o, r["rotation_delay"]).statistic
            rec[f"LGA_{s}"] = int(o["LGA"])
            rec[f"MEM_{s}"] = int(o["MEM"])
        rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_csv(out / "robustness.csv", index=False)
    print(res.T)

    sw = pd.read_csv(sdir / "stability_windows.csv")
    ref = []
    for L in (10, 11):
        s = sw[sw.length == L]
        for a in ("LGA", "MEM"):
            v = s[f"od_{a}"]
            ref.append(dict(length=L, airport=a, windows=len(v), zeros=int((v == 0).sum()),
                            median=v.median(), max=int(v.max())))
    ref = pd.DataFrame(ref)
    ref.to_csv(out / "reference_distribution.csv", index=False)
    print(ref)


if __name__ == "__main__":
    main(*sys.argv[1:6])
