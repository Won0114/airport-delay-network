#!/usr/bin/env bash
# Reproduce every table and figure of the final report from the hourly panel
# (built by ../prepare_data.py) and the four BTS monthly zips used for the
# UTC-window physical networks.
#   bash analysis/run_all.sh <airport_hourly.parquet> <raw_dir_with_bts_2025_03_04_05_11.zip>
set -euo pipefail
H="$1"; RAW="$2"; A="$(dirname "$0")"; OUT=results
python "$A/granger.py"      "$H" "$OUT/granger"
python "$A/stability.py"    "$H" "$OUT/stability"
python "$A/part1_aligned.py" inputs/part1/aligned "$OUT/physical"          # Part 1 aligned-window networks (used in the report)
python "$A/physical_utc.py" "$RAW" inputs/airport_timezones.csv inputs/airports.csv "$OUT/physical_rebuild"  # independent cross-check
python "$A/compare.py"      "$OUT/granger" "$OUT/physical" "$H" "$OUT/compare"
python "$A/robustness.py"   "$OUT/granger" "$OUT/stability" "$OUT/compare" inputs/airports.csv "$OUT/robust"
python "$A/event_ratios.py" inputs/part1 "$OUT/events"
python "$A/figures.py"      "$OUT/compare" "$OUT/stability" inputs/part1 figures
python "$A/tables.py"       "$OUT" report
