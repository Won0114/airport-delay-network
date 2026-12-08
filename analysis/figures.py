"""Figures 1-3 of the final report.

Usage:
    python figures.py <compare_dir> <stability_dir> <physical_part1_dir> <out_dir>

<physical_part1_dir> holds physical_propagation_curve.csv and
physical_shutdown_flight_cuts_vs_matched.csv (Part 1 outputs).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

BLUE, GREY, INK, INK2 = "#257de0", "#b8c4d4", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42,
})
TITLES = {"normal": "Normal, Mar 1–28", "newark": "Newark, Apr 28–May 31",
          "faa_cuts": "FAA cuts, Nov 7–17"}
# label -> text offset in points (chosen to avoid overlaps)
LABEL = {"normal": {"TPA": (3, 3), "ATL": (-4, 6), "MCO": (6, -2), "LGA": (3, 3), "ORD": (3, 3), "DFW": (3, -8)},
         "newark": {"LGA": (3, 3), "BOS": (3, 3), "DFW": (3, 3), "DEN": (3, 3), "ATL": (3, 3)},
         "faa_cuts": {"FLL": (3, 3), "MEM": (-6, 4), "MCO": (3, 3), "ATL": (3, 3), "ORD": (3, 3), "LGA": (3, 3)}}


def fig1(cdir, out):
    rc = pd.read_csv(cdir / "rank_comparisons.csv").set_index("window")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, w in zip(axes, TITLES):
        r = pd.read_csv(cdir / f"airport_ranks_{w}.csv", index_col=0)
        ax.scatter(r["rotation_rank"], r["granger_outdeg"], s=14, color=BLUE,
                   edgecolor="white", linewidth=0.6, zorder=3)
        for a, off in LABEL[w].items():
            ax.annotate(a, (r.loc[a, "rotation_rank"], r.loc[a, "granger_outdeg"]),
                        xytext=off, textcoords="offset points", fontsize=7, color=INK)
        ax.set_title(f"{TITLES[w]} ($\\rho$ = {rc.loc[w, 'rho_rotation_induced']:.2f})", fontsize=8.5)
        ax.set_xlabel("Rotation-delay rank")
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlim(0, 63)
        ax.set_ylim(-0.6, r["granger_outdeg"].max() + 1.5)
    axes[0].set_ylabel("Granger out-degree")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out / "fig1.pdf")


def fig2(pdir, out):
    c = pd.read_csv(pdir / "physical_propagation_curve.csv")
    ev = pd.read_csv(pdir / "physical_shutdown_flight_cuts_vs_matched.csv", index_col=0)
    ev["ratio"] = (ev["delay_out_per_day"] + 10) / (ev["delay_out_per_day_matched"] + 10)
    top = ev.sort_values("ratio", ascending=False).head(8)
    maxp = {"LGA": 0.018, "CMH": 0.043, "DTW": 0.162, "BNA": 0.166, "JFK": 0.199,
            "ORD": 0.209, "DCA": 0.224, "CLE": 0.267}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.1, 1]})
    labels = [s.replace("<=0", "≤0").replace("0-15", "0–15").replace("15-30", "15–30").replace("30-60", "30–60")
              .replace("60-120", "60–\n120").replace("120-240", "120–\n240") for s in c["inbound_delay"]]
    a.bar(range(len(c)), c["mean_dep_delay"], color=BLUE, width=0.7)
    for i, v in enumerate(c["mean_dep_delay"]):
        a.text(i, v + 5, f"{v:.0f}", ha="center", fontsize=7, color=INK)
    a.set_xticks(range(len(c)), labels, fontsize=7.5)
    a.set_xlabel("Inbound-leg delay (min)")
    a.set_ylabel("Mean next-leg dep. delay (min)")
    a.set_title("(a) Delay carried by the aircraft, 2023–2025", fontsize=8.5)
    a.grid(axis="x", visible=False)
    y = range(len(top))[::-1]
    cols = [BLUE if maxp.get(x, 1) < 0.05 else GREY for x in top.index]
    b.barh(list(y), top["ratio"], color=cols, height=0.65)
    for yy, (ap, r) in zip(y, top["ratio"].items()):
        b.text(r + 0.15, yy, f"{r:.1f}×  max-$p$ {maxp.get(ap, float('nan')):.3f}",
               va="center", fontsize=7, color=INK)
    b.set_yticks(list(y), top.index, fontsize=7.5)
    b.set_xlim(0, 13)
    b.set_xlabel("Smoothed ratio vs. matched control")
    b.set_title("(b) FAA cuts (Nov 7–17): largest ratios", fontsize=8.5)
    b.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out / "fig2.pdf")


def fig3(sdir, out):
    c = pd.read_csv(sdir / "stability_comparisons.csv")
    adj = c[c.kind == "adjacent"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True,
                               gridspec_kw={"width_ratios": [4, 2]})
    for ax, groups, title in (
            (a, [(f"{L} d", adj[adj.length == L].rho_outdeg) for L in (7, 11, 14, 28)],
             "Adjacent non-overlapping windows"),
            (b, [("7 d in 28 d", c[c.kind == "nested_7_in_28"].rho_outdeg),
                 ("14 d in 28 d", c[c.kind == "nested_14_in_28"].rho_outdeg)],
             "Sub-window vs. its 28-day window")):
        for i, (lab, v) in enumerate(groups):
            jitter = [(k % 7 - 3) * 0.04 for k in range(len(v))]
            ax.scatter([i + j for j in jitter], v, s=10, color=GREY, zorder=2, edgecolor="none")
            m = v.median()
            ax.plot([i - 0.28, i + 0.28], [m, m], color=BLUE, lw=2, zorder=3)
            ax.text(i + 0.32, m, f"{m:.2f}", va="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(len(groups)), [g[0] for g in groups])
        ax.set_xlim(-0.5, len(groups) - 0.3)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="x", visible=False)
    a.set_ylabel("Spearman $\\rho$ of out-degree ranks")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out / "fig3.pdf")


def main(cdir, sdir, pdir, out):
    cdir, sdir, pdir, out = map(Path, (cdir, sdir, pdir, out))
    out.mkdir(parents=True, exist_ok=True)
    fig1(cdir, out)
    fig2(pdir, out)
    fig3(sdir, out)


if __name__ == "__main__":
    main(*sys.argv[1:5])
