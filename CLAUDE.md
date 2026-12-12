# CLAUDE.md

CS 506 final project: predict which B line trains run express between Kenmore and Harvard Ave
(the BU stops). The current final workflow uses MBTA LAMP data from Jan 2022 through Nov 16, 2026.
`README.md` is the completed project report; `docs/final_checkin.md` is the draft source.

## Legacy pipeline (October/November)

These scripts are the earlier workflow. Run them from `src/` with `../.venv/bin/python` or use
`make legacy` from the repository root:

1. `extract.py`: raw CSVs in `datasets/` → `data_processed/data_cleaned/headways_bline.parquet`,
   `traveltimes_bline.parquet` (Green-B only, all B line stops).
2. `process.py`: labels express runs → `express_trains.parquet`, `GeneralStats.json`,
   `data_quality.json`, plus `data_cleaned/stop_events|trips|current_stops.parquet`.
3. `visualize.py`: `figures/fig1–fig7` + `dwellTime.csv` + `figure_data/figN_*.csv`.
4. `download_schedule.py`: LAMP Subway Performance daily files → `data_cleaned/schedule_bline.parquet`.
5. `features.py`: `data_cleaned/model_table.parquet` (one row per current-stop candidate).
6. `model.py`: `model_results.json` + `data_cleaned/model/` (predictions, importance, tree).
7. `visualize_model.py`: `figures/fig8–fig12` + `figure_data/`. `audit_new_data.py`: `new_data_audit.json`.

Legacy constants (stop ids, 25 s threshold, 6:00–22:00 window) live in `src/common.py`.

## Current final workflow: `notebooks/final_checkin.ipynb`

- The notebook is the supported final pipeline; its code is inline. Outputs go to
  `data_processed/final/` and `figures/final/`. `src/` remains the legacy workflow above.
- Data: LAMP Subway Performance daily files Jan 2022 – Nov 16, 2026 (alert archive ends 2026-11-17).
  Months Feb–May + Sep–Nov only (user dropped Dec/Jan), window 8:00–22:00 (fig 3).
- Feed change: dwells were mostly in 6 s steps until Nov 2024, switched Dec 2024–Mar 2025, timed to
  the second since Apr 2025 (fig 1b). Old-feed labels have ~2x the 3-stop runs.
- Split (user-approved): train Apr–May + Sep–Nov 2025, tune Feb–May 2026, test Sep 1 – Nov 16 2026.
  2022–Nov 2024 joins training only if it helps on tune (5a); switch-over months dropped.
- Times are clock seconds after local midnight (DST days fixed); alerts matched on `arr_unix`.
- MIN_SKIPPED stays 3 (user confirmed; 4 would erase the BU Central → Harvard Ave express).
- Prediction stays at ARRIVAL (user: departure is useless to riders).
- Models: LR, Nov HGB, LightGBM, XGBoost, CatBoost, Extra Trees, PyTorch NN (search on train → tune),
  then out-of-fold by week over train+tune, meta models (LR, Extra Trees, RF) on base log-odds + raw
  features, and a blend of the metas. Threshold = best F1 on out-of-fold predictions.
  PyTorch must stay at 1 thread (OpenMP deadlock with LightGBM on macOS).
- External data (cached in `datasets/external/`): Red Sox games (MLB Stats API) and hourly BU
  weather (Open-Meteo). Forward selection kept temperature, rain and stops behind; Red Sox games,
  end-of-line lateness and snow were tested and dropped. No congestion feature (user: B line has
  its own tracks past BU). Fenway non-baseball events skipped (no complete public list).
- Last recorded results are from before the rolling-fold update: the 3-layer stack had 27.8%
  precision and 51.0% recall (562 flagged, 156 caught of 306). Regenerate outputs before presenting
  these as current. Report one model's precision and recall without mixing models.

## Legacy model (November)

- Prediction time = when the train ARRIVES at the current stop. Dwell at that stop is not a
  feature (only known at departure, likely partly caused by the express call).
- Split by month: train Jan–Jun, tune + pick threshold on Jul, report Aug–Sep once.
- Main metric: average precision (express is 0.8% of rows).

## Definitions (agreed with the user; do not change without asking)

- **Corridor**: Kenmore, Blandford St, BU East, BU Central, Amory St, Babcock St, Packard's Corner,
  Harvard Ave, both directions. direction_id 0 = West, 1 = East.
- **Final modeling window**: 8:00–22:00, chosen from the all-hours analysis in Fig. 3. The legacy
  pipeline uses a 6:00–22:00 window.
- **Rolled through** a stop: dwell = departure − arrival < 25 s.
- **Express run**: a train stops at a corridor stop (src stop), then rolls through at least
  **3 corridor stops** in a row (`MIN_SKIPPED`). 1–2 skips are mostly trains with nobody waiting,
  and runs from Babcock westbound / near Kenmore eastbound don't affect BU riders. The run
  continues until the train stops again (dst stop), which can be beyond Harvard Ave.
- **Current stop** = the src stop. Every corridor stop where a train stopped and that still has
  3 corridor stops after it is a candidate (WB: Kenmore–Amory, EB: Harvard Ave–BU Central).
- **Express %** at a stop = express departures from that stop / departures from that stop.
- **Train in front / behind**: the previous / next B departure at the same stop, same day and
  direction, ordered by time. Never order by `trip_id`, which has no pattern.
  - minutes in front = (our departure − its departure from the current stop) / 60
  - minutes behind = (its arrival at the current stop − our departure) / 60
  - stops = where that train last departed on the B line at the moment we depart (between Kenmore
    and Blandford counts as "at Kenmore"). A train that hasn't left its terminal counts from
    Government Center (WB) / Boston College (EB).

## Data facts

- Express runs do NOT leave missing stop rows. The feed logs a departure at every stop passed.
  Detect skips by dwell time instead.
- Timestamps end in `Z` but are local Boston time. `*_sec` = seconds after midnight of the
  service day, and can exceed 86400 after midnight.
- `headway_trunk_seconds` = gap to any Green Line branch; `headway_branch_seconds` = B only.
- Arrivals come from the LR travel-time files (`to_stop_arrival_sec`); departures from headways.
- About 19 days had the corridor replaced by shuttles; those (date, direction) pairs are dropped.

## Working with this user

- Do only what is asked. Don't add fields, files, figures, panels or stats that weren't requested.
- No confidence intervals or error bars on figures.
- Every figure gets a CSV of its exact plotted numbers. Every data table must be produced by
  the scripts, never written by hand.
- Data the user asked for goes in `data_processed/`; intermediate tables go in
  `data_processed/data_cleaned/` (gitignored).
- When a definition (express, current stop, a denominator) is ambiguous, ask in plain words with
  a concrete example before building on it. Don't invent thresholds.
- Figure titles must stay true to the current data. Re-check them after any definition change.
- The root README is the completed project report; `docs/final_checkin.md` is retained as the draft.
