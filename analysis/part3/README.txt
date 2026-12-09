PART 3
Airport Network Comparisons and Event Analysis

Start with the standalone Part3_Integrated_Report.pdf. This archive contains
the English report source, figures, numerical tables, and reproducible code.
The PDF is delivered separately.

Reproduce the analysis
----------------------
Put these two supplied archives in the same folder as the Python scripts:
  physical_network.zip
  results_granger(1).zip

Optional: also place the original airport_hourly.parquet in that folder.

python -m pip install -r requirements.txt
python part3_analysis.py --physical physical_network.zip --results "results_granger(1).zip" --hourly airport_hourly.parquet --out reproduced

Omit --hourly to use the operating summaries and reference-window volumes
from Part 2. With --hourly, the code verifies the six operating fields in all
183 supplied airport-period rows and computes traffic comparisons for all 24
settings. The original archives are inputs and are available separately.
Use an empty output directory. The report is generated as part3_report_en.md
with relative links to the figures. To regenerate the prose from existing
result tables, run: python write_report.py results

Comparison rules
----------------
Part 1 physical metrics are computed on the full network and reported for
the 61 candidate airports. Part 2 networks use the 61 candidates. Rankings
are compared on shared airport IDs using average ranks for ties. Cross-network
top-ten sets retain boundary ties, and both actual set sizes are reported.
Part 2's original fixed-size top-ten order is retained for its sensitivity
audit. Rank correlations compare measures in their respective graphs.

Period alignment:
- March Granger vs pooled normal physical: contextual comparison.
- Newark Granger vs Newark physical: overlapping dates, 28 vs 34 days at
  the reference setting. The physical window ends on May 31 and the Granger
  reference ends on May 25.
- FAA cuts: the 11-day references share nominal November 7-17 dates.
  Part 2 specifies UTC. Part 1 supplies calendar dates. Its archive does not
  specify an hourly boundary convention. The 7-day FAA results are labeled
  overlapping.

Cross-network edge overlap uses only pairs that could be tested in the
Granger run and whose endpoints belong to the shared cohort. Physical rotation
edges require positive delay weight. Physical route edges require positive
operated weight and day_share >= 0.5. The overlap table gives Jaccard,
the share of Granger edges with a physical edge, and physical prevalence
over the full set of successful tests. These have different denominators.

Part 1 matched event comparisons use the provided other-year, non-event
windows. Normal vs weather compares the provided labeled day groups.
Group ratios use summed per-day quantities over the shared candidates.
Rotation delay per turnaround is weighted by turnarounds. FAA40 splits
refer to membership flags in the supplied tables. They do not identify
a treatment effect. Part 1 week-block bootstrap summaries are reported
separately from Part 2's window/lag sensitivity and consensus frequencies.

Key outputs in results/
-----------------------
part3_report_en.md                 English report source
figures/                           Report figures and supporting plots
cross_network_rank_comparisons.csv 336 metric comparisons across 24 runs
cross_network_reference_airports.csv  Airport ranks for the three references
cross_network_edge_overlap.csv     48 directed edge comparisons
granger_edge_physical_support.csv  Pair-level physical match flags
physical_airport_scores.csv        Part 1 airport metrics across ten periods
physical_volume_comparisons.csv    Volume vs physical metrics
physical_period_rank_comparisons.csv  Weather and matched-event rank comparisons
physical_event_airport_changes.csv  Airport-level event/control quantities
physical_event_group_changes.csv   Candidate cohort and FAA40 group ratios
physical_bootstrap_summary.csv     Part 1 block-bootstrap stability
network_comparisons.csv            104 Granger setting and period comparisons
matched_test_comparisons.csv       Comparisons on common successful tests
all_rankings_and_testability.csv   Supplied Granger ranks and test coverage
traffic_rank_comparisons.csv       Completed volume vs Granger out-degree
volume_adjusted_airport_scores.csv Granger residual scores and ranks
edge_support_across_settings.csv   Granger consensus support
period_operations_all_windows.csv  Cohort operations over eight windows
airport_operations_all_windows.csv Airport operations over eight windows
daily_operations.csv               Daily operating conditions
*_validation.csv, input_audit.csv   Source checks
analysis_provenance.json            Input fingerprints and settings

Interpretation
--------------
The results are descriptive. March weather status is unverified. Part 1
covers weather/normal and historical matches. Part 2 has no weather-stratified
or historical matched-event networks and no 11-day March counterpart for the
FAA reference. Preserve those boundaries when interpreting the comparisons.
