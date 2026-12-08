"""Write the appendix LaTeX tables (Tables 6-7) from the result CSVs.

Usage:
    python tables.py <results_dir> <out_dir>
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr


def coverage(res, out):
    e = pd.read_csv(res / "granger" / "edges_faa_cuts_lag1.csv")
    u = pd.read_csv(res / "granger" / "usable_hours_faa_cuts.csv", index_col=0)["usable_hours"]
    s = e[e.success]
    t = pd.DataFrame({"u": u, "tests": s.groupby("source").size(),
                      "medn": s.groupby("source")["n"].median(),
                      "od": s[s.significant].groupby("source").size()}).fillna(0).sort_index()
    fmt = lambda r: f"{r.Index} & {int(r.u)} & {int(r.tests)} & {int(round(r.medn))} & {int(r.od)}"
    rows = list(t.itertuples())
    half = (len(rows) + 1) // 2
    L, R = rows[:half], rows[half:]
    lines = [r"\begin{tabular}{lcccc@{\hspace{1.5em}}lcccc}", r"\toprule",
             r"Airport & Usable h & Tests & Median $n$ & Out-deg. & Airport & Usable h & Tests & Median $n$ & Out-deg. \\",
             r"\midrule"]
    for i in range(half):
        lines.append(fmt(L[i]) + " & " + (fmt(R[i]) if i < len(R) else " & & & & ") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "coverage_rows.tex").write_text("\n".join(lines) + "\n")


def robustness(res, out):
    label = {"normal": "Normal (March)", "newark": "Newark (34 d)", "faa_cuts": "FAA cuts (11 d)"}
    series = [("Mean delay (reference)", "edges_{w}_lag1.csv"),
              ("Mean delay, $\\ge$5 flights", "edges_{w}_lag1_min5.csv"),
              ("Median delay", "edges_{w}_lag1_median_dep_delay.csv"),
              ("Share delayed 15+ min", "edges_{w}_lag1_share_dep_del15.csv"),
              ("Cancellation rate", "edges_{w}_lag1_cancel_rate.csv")]
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Series & Sig.\ edges & Tests & $\rho$ vs.\ reference & $\rho$ vs.\ rotation & LGA & MEM \\",
             r"\midrule"]
    for w, lab in label.items():
        r = pd.read_csv(res / "compare" / f"airport_ranks_{w}.csv", index_col=0)
        aps = list(r.index)
        lines.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{lab}}}}} \\")
        for name, pat in series:
            e = pd.read_csv(res / "granger" / pat.format(w=w))
            od = e[e.significant].groupby("source").size().reindex(aps, fill_value=0)
            lines.append(f"{name} & {int(e.significant.sum())} & {int(e.success.sum())} & "
                         f"{spearmanr(od, r['granger_outdeg']).statistic:.2f} & "
                         f"{spearmanr(od, r['rotation_delay']).statistic:.2f} & {od['LGA']} & {od['MEM']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "robustness_rows.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    coverage(res, out)
    robustness(res, out)
