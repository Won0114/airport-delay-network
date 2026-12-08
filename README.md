# ELEC 573 — Who Spreads the Delay? Airport Delay Networks, 2023–2025

Wonhyeok Choi, Yiyu Liu, Honghao Zhang (Rice University, ELEC 573 Network Science and Analytics).

This repository holds the data pipeline and the analysis code for the final report.
It compares three notions of airport importance on 61 U.S. airports: traffic and
route topology, delay carried along aircraft rotations, and out-degree in a
conditional hourly Granger network.

## Reproducing the final report

1. Build the hourly panel `airport_hourly.parquet` with `download_bts.py` and
   `prepare_data.py` (Sections below). It has 1,607,472 airport-hours.
2. For the independent physical cross-check (`physical_utc.py`), keep the BTS monthly
   zips `bts_2025_02.zip`, `bts_2025_03.zip`, `bts_2025_04.zip`, `bts_2025_05.zip` and
   `bts_2025_11.zip` in one folder. February is needed for the inbound legs of early
   March 1 rotations; without it the March rebuild misses those links. The report
   itself uses the Part 1 aligned-window outputs in `inputs/part1/aligned/`.
3. Run, from the repository root:

```bash
pip install -r requirements.txt
bash analysis/run_all.sh path/to/airport_hourly.parquet path/to/raw_dir
```

| Script | Report content |
|---|---|
| `analysis/granger.py` | Conditional Granger networks (Eq. 2–3), lags 1–3, alternative delay series, stricter usable-hour rule, usable hours per airport (Table 6) |
| `analysis/stability.py` | Repeated-window stability, Jan–Sep 2025 (Figure 3, LGA/MEM reference distributions) |
| `analysis/part1_aligned.py` | Reads the Part 1 aligned-window networks (`inputs/part1/aligned/`, from Part 1's `aligned_windows.py`) used in the report |
| `analysis/physical_utc.py` | Independent rebuild of the aligned-window networks from the BTS zips, as a cross-check (rotation ranks agree at rho >= 0.997) |
| `analysis/compare.py` | Rank correlations, volume adjustment, top airports, edge overlap with a degree-preserving null (Tables 2–4, Figure 1) |
| `analysis/robustness.py` | Lag, delay-measure and coverage robustness; FAA-list split (Section 5.4, Table 7) |
| `analysis/event_ratios.py` | Smoothed event-to-control ratios of rotation delay (Table 5) |
| `analysis/figures.py` | Figures 1–3 |
| `analysis/tables.py` | Appendix Tables 6–7 (LaTeX) |
| `report/` | LaTeX source of the final report (NeurIPS 2026 template) |
| `analysis/part3/` | Team Part 3 integration scripts (comparison against the Part 1 period networks) |

`inputs/` holds the airport list, time zones, and the Part 1 physical-network
tables built from the full 36-month flight records (next-leg delay curve and
event-versus-control tables). The placebo max-p values, cascade multipliers and
physical sensitivity table (Section 5.3, Appendix C) come from the Part 1 scripts
(`event_placebo.py`, `cascade_flights.py`, `stability.py`) run on the full 36-month
flight tables; `analysis/event_ratios.py` reproduces the smoothed ratios themselves. `results/` and `figures/` hold the
outputs used in the report.

---

# Data pipeline

**Wonhyeok Choi's data preparation branch:** `wonhyeok/data-pipeline`

This branch downloads and prepares the **2023–2025 BTS Reporting Carrier On-Time
Performance data** for our airport-delay project. It provides cleaned flight
records and a complete airport-hour table for the network analysis team.

**Status: data preparation is complete for the current dataset.** Network building,
Granger tests, airport influence rankings, and forecasting are separate tasks.
The original team implementation remains on the shared `main` branch.

## 1. What has been completed?

| Item | Verified result |
|---|---:|
| Study period | January 2023–December 2025 |
| Monthly source files | 36 |
| Flight records preserved | 20,928,579 |
| Flights with a resolved UTC departure time | 20,928,559 |
| Flights with unresolved UTC departure times | 20 |
| Candidate airports | 61 |
| Known-UTC flights at candidate airports | 17,338,888 |
| Rows in the final airport-hour table | 1,607,472 |

These figures describe the validated local dataset. A rerun downloads the source
files currently served by BTS and recomputes the results.

## 2. Which files do I use?

There are only two scripts to run:

| Repository file | Purpose |
|---|---|
| `download_bts.py` | Download the 36 original monthly ZIP files. |
| `prepare_data.py` | Validate, clean, convert times to UTC, aggregate, select candidate airports, and build the final hourly grid. |
| `requirements.txt` | Python packages needed by the scripts. |
| `.gitignore` | Keep datasets, generated reports, and local environments out of GitHub. |
| `README.md` | Instructions and processing decisions. |

**For analysis, start with `processed/final/airport_hourly.parquet`.**
The associated airport list is `processed/final/airports.csv`.

## 3. How do I run it?

Run the commands below in the repository folder using PowerShell. A virtual
environment does not need to be activated; these commands call its Python directly.

### First-time setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Download and prepare the full dataset

```powershell
.\.venv\Scripts\python.exe download_bts.py
.\.venv\Scripts\python.exe prepare_data.py
```

Downloads are sequential and can take time. Running the downloader again skips
existing ZIP files that pass its integrity check. Preparation processes one month
at a time and replaces generated outputs for the requested months.

### Already have the cleaned monthly files?

Rebuild only the candidate-airport list, final hourly grid, and final reports:

```powershell
.\.venv\Scripts\python.exe prepare_data.py --finalize-only
```

This still requires the original ZIP files for count verification, the requested
months' cleaned flight and hourly files, and all 12 cleaned flight files for the
2023 airport-selection baseline. **The existing completed dataset does not need
to be rerun just to use it.**

For a small preparation check, use `--start 2023-01 --end 2023-01`. A partial
preparation run creates monthly outputs without automatically building the final
grid. The normal full-period run performs every stage.

## 4. Where are the outputs?

All paths are relative to the repository folder. Data and reports stay local;
cloning this repository provides the code, not the generated datasets.

```text
raw/                         Original monthly BTS ZIPs
processed/
  flights_utc/               Cleaned flight records with UTC times and quality flags
  hourly/                    Monthly aggregates for hours with known scheduled flights
  final/
    airport_hourly.parquet   Final complete airport-hour table
    airports.csv             The 61 candidate airports and their selection criteria
reports/pipeline/
  monthly_audit.csv          Source-data checks, generated by preparation
  utc_summary.csv            Monthly UTC counts, generated by preparation
  utc_exceptions.csv         Unresolved UTC records, generated by preparation
  airport_ranking_2023.csv   All baseline airports ranked by scheduled departures
  airport_coverage.csv       Coverage and missing-delay statistics for each candidate
  final_checks.csv           Monthly source/cleaned/aggregate count reconciliation
  final_utc_exceptions.csv   Unresolved records checked during finalization
  final_summary.json         Final dimensions and validation result
```

Preparation reports describe the months requested in that preparation run.
Finalization reports describe the months requested in that finalization run.

## 5. What cleaning decisions were made?

- **Preserve records:** keep flight rows, cancellation/diversion records, missing
  tail numbers, and original values. Remove only entirely empty unnamed columns.
- **Validate before processing:** check required columns, dates, calendar coverage,
  flight-key duplicates, status flags, and scheduled HHMM values. Structural
  problems stop processing for review rather than silently deleting records.
- **Flag questionable values:** mark missing or nonpositive scheduled elapsed times,
  missing tail numbers, and missing delay values among completed flights.
- **Keep observed delays:** retain negative delays (early departures) and extreme
  delays. Do not clip, interpolate, replace missing delays with zero, or remove
  seasonal patterns in this pipeline.
- **Use UTC scheduled departure time:** map airport-local scheduled departures to
  IANA timezones. PBI has an explicit `America/New_York` metadata override.
- **Keep uncertain timestamps unresolved:** 18 flights fall in ambiguous daylight-
  saving hours; 2 have scheduled departure code `2400` with a pending date
  interpretation. They remain in flight records and exception reports, but do not
  enter an arbitrarily assigned hourly bin.

## 6. How were the 61 airports chosen?

Take the **60 airports with the most scheduled departures in 2023**, then add
FAA November 2025 flight-cut airports present in that baseline. Rankings count all
scheduled records, including cancellations and unresolved UTC records.

Of the FAA's 40 airports, 38 are already in the top 60. Adding ANC gives 61
candidates. TEB has no records in the 2023 baseline and is not included.

The same candidate list is used throughout 2023–2025. This is a selection rule,
not a finding about airport influence or proof of adequate weekly observations.
No minimum-flight threshold or coverage-based airport exclusion has been applied.

## 7. What does one final row mean?

**One row = one origin airport × one UTC scheduled-departure hour.**
For example, a 14:00 UTC row includes flights scheduled to depart from that airport
between 14:00 and 14:59 UTC, even if they actually departed later or were cancelled.

| Column | Meaning |
|---|---|
| `Origin` | Origin airport code. |
| `hour_utc` | UTC hour start; includes timezone information. |
| `local_hour_start` | Equivalent airport-local hour, without timezone information. Use UTC as the unique time key. |
| `n_scheduled` | Scheduled flight records assigned to this hour. |
| `n_cancelled`, `n_diverted`, `n_completed` | Counts by status; completed means neither cancelled nor diverted. |
| `n_dep_delay_valid`, `n_arr_delay_valid`, `n_dep_del15_valid` | Number of valid observations used for the corresponding delay measures. |
| `mean_dep_delay`, `median_dep_delay` | Departure-delay statistics, in minutes. |
| `mean_arr_delay` | Arrival delay of the outbound flights in this departure-hour cohort. It is **not** a destination arrival-hour measure. |
| `share_dep_del15` | Fraction of valid completed-flight observations delayed at least 15 minutes at departure, from 0 to 1. |
| `cancel_rate` | Cancelled flights divided by scheduled flights, from 0 to 1. |
| `source_covered` | Airport-local date falls within the requested source period. |
| `flag_unresolved_flights_possible` | An unresolved flight could belong to this hour. |
| `counts_complete` | Hour is covered and has no potentially unassigned flight. |
| `no_scheduled_flights` | Counts are complete and the scheduled count is zero. |
| `delay_available` | Counts are complete and a mean departure delay is observed. |

Delay measures use **completed, non-diverted flights with valid values**.
Cancellation rates use all scheduled flights with resolved UTC timestamps.

### Empty, incomplete, and boundary hours

The final grid retains every hour and includes one day of UTC padding on each
side to cover the full airport-local study period.

- Within coverage, hours with no assigned flights have zero counts; delays and
  cancellation rates remain missing. Zero mean delay means an observed mean of
  zero minutes, not an absence of flights.
- At hours flagged for a potentially unresolved flight, counts are lower bounds.
  Both possible UTC hours are flagged for DST ambiguity; both possible midnight
  dates are flagged for pending `2400` records. No timestamp is guessed.
- Outside `source_covered`, counts and statistics are missing. These padding hours
  are not evidence of zero operations.
- Monthly filenames refer to the original BTS flight-date month. UTC conversion
  can place a record in the adjacent UTC month.

**Preserve the UTC time grid when constructing lags.** Dropping missing hours and
joining the remaining rows would turn unequal real-time gaps into apparent
one-hour steps. Use the counts, coverage flags, and `airport_coverage.csv` to set
the later analysis rules. Seasonal adjustment and sufficient-sample checks remain
part of the downstream analysis.

## 8. What was verified?

For all 36 months, original ZIP row counts match cleaned flight counts, and hourly
scheduled counts match flights with resolved UTC timestamps. The final selected-
airport grid preserves those airports' known-UTC scheduled counts, has unique
airport-hour keys, and has equal, consecutive hourly timestamps for every airport.
Empty-hour delays and uncovered-hour counts remain missing.

These checks establish processing consistency; they do not resolve every source
data issue or establish the stability of a Granger network. Consult
`reports/pipeline/final_summary.json`, `final_checks.csv`, and
`airport_coverage.csv` before analysis.

## Sources

- [BTS monthly source files](https://transtats.bts.gov/PREZIP/)
- [FAA November 2025 flight-cut airport list](https://www.faa.gov/newsroom/dot-faa-freeze-flight-reduction-plan-6-response-strong-air-traffic-controller-staffing)
