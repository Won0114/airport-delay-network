"""Recompute physical-Granger comparisons on UTC-aligned physical windows (Part 1, part3_rankings.csv)."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import final_analysis as fa, robustness as rb
R = pd.read_csv("physical_network_utc/part3_rankings.csv")
W = {"march": ("2025-03-01", "2025-03-28"), "newark": ("2025-04-28", "2025-05-31"), "faa": ("2025-11-07", "2025-11-17")}
def phys(w, sc="induced61", ap=None): return R[(R.window == w) & (R.scope == sc)].set_index("airport").reindex(ap)
out = {}
variants = {"mean_delay": ("mean_dep_delay", 3), "mean_delay_min5": ("mean_dep_delay", 5),
            "median_delay": ("median_dep_delay", 3), "share_del15": ("share_dep_del15", 3), "cancel_rate": ("cancel_rate", 3)}
rows = []; G = {}
for v, (m, mc) in variants.items():
    p = rb.panel_with(m, mc); ap = sorted(p.Origin.unique())
    for w, (s, e) in W.items():
        g = fa.out_degree(fa.granger_network(fa.window_matrix(p, ap, s, e), 1), ap).astype(float); G[(v, w)] = g
        rows.append(dict(window=w, variant=v, rho_rot_ind=fa.spearman(g, phys(w, ap=ap).delay_out_per_day),
                         rho_rot_full=fa.spearman(g, phys(w, "full", ap).delay_out_per_day)))
A = pd.DataFrame(rows); A.to_csv("reports/robustness/alt_measures_utc.csv", index=False); print(A.round(2).to_string())
panel, ap = fa.load_panel()
for w, (s, e) in W.items():
    for lag in (2, 3):
        g = fa.out_degree(fa.granger_network(fa.window_matrix(panel, ap, s, e), lag), ap).astype(float)
        print(w, "lag", lag, "rho rot ind", round(fa.spearman(g, phys(w, ap=ap).delay_out_per_day), 2),
              "full", round(fa.spearman(g, phys(w, "full", ap).delay_out_per_day), 2))
g10 = fa.out_degree(fa.granger_network(fa.window_matrix(panel, ap, "2025-11-07", "2025-11-16"), 1), ap).astype(float)
print("faa 7-16 edges", g10.sum(), "rho ind", round(fa.spearman(g10, phys("faa", ap=ap).delay_out_per_day), 3),
      "full", round(fa.spearman(g10, phys("faa", "full", ap).delay_out_per_day), 3))
g28 = fa.out_degree(fa.granger_network(fa.window_matrix(panel, ap, "2025-04-28", "2025-05-25"), 1), ap).astype(float)
print("newark28 edges", g28.sum(), "rho ind", round(fa.spearman(g28, phys("newark", ap=ap).delay_out_per_day), 3),
      "full", round(fa.spearman(g28, phys("newark", "full", ap).delay_out_per_day), 3))
# FAA-list mean outdeg unchanged (granger only). Figure
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=False)
titles = {"march": "Normal, Mar 1–28", "newark": "Newark, Apr 28–May 31", "faa": "FAA cuts, Nov 7–17"}
for ax, w in zip(axs, W):
    g = G[("mean_delay", w)]; d = phys(w, ap=ap); r = d.delay_out_per_day.rank(ascending=False)
    ax.scatter(r, g, s=22, color="#2a6fb0", edgecolor="white", linewidth=0.6, zorder=3)
    lab = set(g.sort_values(ascending=False).head(3).index) | set(r.sort_values().head(3).index) | {"LGA"}
    placed = []
    for a in sorted(lab, key=lambda a: r[a]):
        dy = 3
        if any(abs(r[a] - x) < 6 and abs(g[a] - y) < 0.6 for x, y in placed): dy = -10
        placed.append((r[a], g[a]))
        ax.annotate(a, (r[a], g[a]), xytext=(3, dy), textcoords="offset points", fontsize=7.5)
    rho = fa.spearman(g, d.delay_out_per_day)
    ax.set_title(f"{titles[w]}  (ρ = {rho:.2f})", fontsize=9); ax.set_xlabel("Rotation-delay rank (1 = highest)", fontsize=8.5)
    ax.grid(alpha=0.25, linewidth=0.6); ax.tick_params(labelsize=8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axs[0].set_ylabel("Granger out-degree", fontsize=8.5)
plt.tight_layout(); plt.savefig("/home/claude/neurips/fig_agreement.pdf"); plt.savefig("reports/final/fig_agreement.png", dpi=200)
