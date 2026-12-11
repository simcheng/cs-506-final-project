# CS 506 Final Project: Predicting B Line Express Runs Near BU

- **Project:** Predict which B line trains run express between Kenmore and Harvard Ave (BU stops)
- **Data:** MBTA LAMP Subway Performance and service alerts, Jan 2022–Nov 16, 2026; February–May and September–November only; weather and Red Sox game data.
- **Code:** `notebooks/final_checkin.ipynb` runs the pipeline from collection and cleaning through figures, features, models, and results.
- Every reported number comes from saved outputs in `data_processed/final/` or the CSV data behind the figures.

### Project evolution since November

| | November | Final |
|---|---|---|
| Data | Jan–Sep 2026 (ArcGIS) | **Jan 2022 – Nov 16, 2026** (LAMP) |
| Months | All, including summer | **Feb–May and Sep–Nov** (summer and the winter break have few BU students; see [Fig. 2](#fig-2)) |
| Hours | 6:00–22:00 | **8:00–22:00** (see [Fig. 3](#fig-3)) |
| Split | Train Jan–Jun, tune Jul, test Aug–Sep 2026 | **Train Apr–Nov 2025, tune Feb–May 2026, test Sep 1 – Nov 16, 2026**, all on the second-level feed (see [Fig. 1b](#fig-1b)); 2022–2024 added to training with a flag |
| Features | 5 (gaps, schedule, alert, stop/hour/weekend) | Same 5 + **stops behind, rain, temperature** (Red Sox games, end-of-line lateness and snow tested, not kept) |
| Models | LR, tree, sklearn boosting, MLP | LR, November boosting, **tuned LightGBM, XGBoost, CatBoost, Extra Trees, PyTorch neural net, and a 3-layer stack** |

---

## 1. Build and run

```bash
make setup
make inputs
make final
```

The notebook is the supported final workflow. `src/` contains the October/November scripts, which `make legacy` runs separately.

`make inputs` checks for `datasets/lamp/LAMP_RT_ALERTS.parquet` and one headway plus one light-rail travel-time CSV for Feb 2024, Oct 2024, Mar 2025, and Nov 2025. It searches the ArcGIS folders recursively. The notebook downloads LAMP daily files, the Red Sox schedule, and weather; these are cached in `datasets/performance/` and `datasets/external/`. It stops if any requested LAMP day other than the documented 2026-01-06 HTTP 403 source gap is missing. On macOS, LightGBM/XGBoost need `brew install libomp`.

## 2. Data collection

### Sources, rationale, and collection method

| Data | What we use it for | Where |
|---|---|---|
| **LAMP Subway Performance** (one parquet file per day, 1,781 days) | Every train's arrival, dwell, departure, headway and **schedule** at every stop | Downloaded by the notebook from [MBTA Performance Data](https://performancedata.mbta.com) |
| **LAMP_RT_ALERTS** | Archive of every MBTA service alert (delay-alert feature). Our copy ends 2026-11-17, so the data stops on Nov 16 | Downloaded by hand from [MBTA Performance Data](https://performancedata.mbta.com) into `datasets/lamp/` |
| ArcGIS headways + travel times | Only to check that LAMP gives the same times | [Headways](https://mbta-massdot.opendata.arcgis.com/datasets/fffd5e8ff7f042deb7834f3badf49e58/about) and [travel times](https://mbta-massdot.opendata.arcgis.com/datasets/5f71a5c035fc4a4dad1b7fa73ba27ef8/about); files in `datasets/headway/`, `datasets/travelTime/` |
| **MLB Stats API** | Red Sox home games at Fenway: first pitch, length, rain delay (tested as a feature) | Downloaded by the notebook from [MLB Stats API](https://statsapi.mlb.com), cached in `datasets/external/` |
| **Open-Meteo historical weather** | Hourly rain, snowfall and temperature at BU (weather features) | Downloaded by the notebook from [Open-Meteo](https://open-meteo.com), cached in `datasets/external/` |

**Why LAMP and not the ArcGIS files we used before:** the 2022–2023 ArcGIS files are in an older format with **no `trip_id`**, so a train can't be followed stop by stop and we can't tell where it skipped. LAMP has `trip_id` for every year, and it has the schedule, which ArcGIS doesn't. Both come from the same MBTA feed. We checked one month per school term in 2024–2025, joining on (day, trip, stop) at corridor stops:

| Month | Trip-stops matched | Same arrival | Same departure | Same stopped / rolled-through call |
|---|---|---|---|---|
| Feb 2024 | 35,740 | 100.00% | 99.96% | 99.96% |
| Oct 2024 | 63,448 | 99.99% | 99.86% | 99.93% |
| Mar 2025 | 61,121 | 100.00% | 99.96% | 99.97% |
| Nov 2025 | 53,788 | 100.00% | 99.95% | 99.98% |

**Why not 2020–2021:** COVID service, and the B line consolidated its stops in 2021 (BU West + St. Paul St became Amory St; Pleasant St closed). Before Nov 2021 the corridor had different stops, so "rolled through 3 stops" meant something different.

## 3. Data cleaning

### Cleaning workflow and data products

1. **Keep the B line.** From the daily files, keep `route_id = Green-B` rows at B line stops.
2. **Times → clock seconds after midnight**, Boston time (can pass 86,400 after midnight). Departure = arrival + dwell. On the two daylight-saving days a year, "clock" matters: 8:00 has to be 8 × 3,600 s even though 7 or 9 real hours have passed since midnight. (An earlier version counted real hours, which put those days' times an hour off. That was also the ~2.7% LAMP/ArcGIS mismatch in Mar and Nov 2025; it's 100% now.)
3. **Drop shuttle days.** If any corridor stop has fewer than 20 departures in a (day, direction), the corridor was replaced by shuttle buses or barely ran. We kept 3,200 of 3,486 (day, direction) pairs: 8.25M stop events over 1,602 days.
4. **Label express runs** (see [definitions](#cleaning-definitions)). A trip needs a dwell at all 8 corridor stops, giving 366,037 labelled trips.
5. **Find the trains in front and behind** at every current stop, ordered by departure time.
6. **Cut to Feb–May + Sep–Nov and 8:00–22:00** (the [visual analysis](#visual-analysis) in section 6, [Figs. 2](#fig-2)–[3](#fig-3)), giving 761,545 rows, 8,296 express.
7. **Drop the feed switch-over months** (Feb–Mar 2025; see [Fig. 1b](#fig-1b)), leaving 715,867 rows for modelling.

<a id="cleaning-definitions"></a>

**Definitions (same as October/November):**

- **Rolled through** a stop: dwell < 25 s (see [Fig. 1](#fig-1-why-25-s-means-rolled-through) for reasoning).
- **Express run:** a train stops at a corridor stop (the *current stop*), then rolls through at least 3 corridor stops in a row (the [three-stop analysis](#three-stop-rule) in section 6).
- **Current stop:** any corridor stop where the train stopped and that still has 3 corridor stops after it (Westbound: Kenmore–Amory, Eastbound: Harvard Ave–BU Central). One row of data = one current stop.

#### Parquet files

All in `data_processed/final/` (intermediate ones in `data_cleaned/`, gitignored).

**`data_cleaned/stop_events.parquet`**: one row per B line train × stop (8.25M rows, shuttle days removed)

| Column | Type | Meaning |
|---|---|---|
| `service_date` | date | MBTA service day (a train after midnight still belongs to the day before) |
| `direction_id` | int | 0 = westbound (to Boston College), 1 = eastbound |
| `trip_id`, `vehicle_id` | str | Trip and train ids. `ADDED-…` trips aren't in the timetable |
| `n_cars` | int | Cars in the train (1 or 2, rarely 3) |
| `stop_id`, `stop_sequence` | str, int | Platform id and order on the trip |
| `arr_unix` | int | Arrival as a Unix timestamp (for matching alerts) |
| `arr_sec`, `dep_sec`, `dwell_sec` | int | Arrival, departure (clock seconds after midnight) and time at the platform |
| `hw_branch_sec`, `hw_trunk_sec` | int | Seconds since the previous B / any Green Line train left this stop |
| `sched_arr_sec`, `sched_hw_branch_sec` | int | Scheduled arrival and scheduled B headway |

**`data_cleaned/trips.parquet`**: one row per labelled trip (366,037 rows)

| Column | Meaning |
|---|---|
| `service_date`, `trip_id`, `direction_id` | Keys |
| `first_dep_sec`, `last_dep_sec` | Departure from the first / last corridor stop |
| `passed_0` … `passed_7` | Rolled through corridor stop 0–7 (travel order) |
| `express_from_0` … `express_from_4` | An express run starts at corridor stop 0–4 |
| `express` | Any express run on this trip |

**`data_cleaned/current_stops_window.parquet`**: one row per current stop, Feb–May + Sep–Nov, 8:00–22:00 (761,545 rows). Keys, `goes_express`, `rolled_after` (stops rolled through in a row right after), our arrival/departure/dwell, schedule, the trains in front / behind / two behind (`*_trip`, their departure or arrival at this stop, and where each one was on the B line when we arrived: `*_pos`, `*_last_dep`), and `split`.

**`model_table.parquet`**: the modelling table, one row per current stop (715,867 rows). Every feature in [section 4](#feature-extraction), plus `goes_express` (label) and `split` (old / train / tune / test).

## 4. Feature extraction

<a id="feature-extraction"></a>

### Feature definitions and selection

We predict at the moment the train **arrives** at the current stop, so every feature only uses what is known then. That's when it's useful: a rider on the platform wants to know before the train pulls in whether to board or wait for the next one. Dwell at the current stop is **not** a feature: it is only known when the train leaves, and by then the driver has announced the express anyway.

**The November features (kept as is):**

| Feature | Definition (when the train arrives at the current stop) | Why |
|---|---|---|
| Train front gap | Minutes since the previous B train left this stop (0 if it's still there) | Long gap = crowded platform + late train |
| Train behind ETA | Typical travel time (median over the 2025 training months) from where the next B train last departed to this stop, minus the time it has already spent | Express runs fix bunching: the train behind picks up the riders |
| Minutes behind schedule | Actual minus scheduled arrival, signed (late = +). Blank for `ADDED` trips, whose schedule match is a guess | Expressing a late train puts it back on schedule |
| Delay alert active | A Green-B DELAY alert is active (1,227 alerts; 12% of rows) | Disruptions cause bunching |
| Current stop, hour, weekend | — | Express runs start at a few stops ([Fig. 4](#fig-4)) and hours ([Fig. 3](#fig-3)) |

**New: `old_feed` flag.** 1 on 2022–2024 rows, 0 on everything from Apr 2025 (so always 0 in tune and test). It lets the models learn from the old years while setting apart what's different about their labels ([section 5a](#old-years)).

**Extra features we tested** (all known on arrival):

| Feature | Definition |
|---|---|
| Stops behind | How many stops back the next train is |
| 2nd train behind ETA | Same ETA for the train two behind |
| Stops ahead | How many stops ahead the previous train is |
| Previous dwell | How long our train stood at the stop before (crowding) |
| Scheduled headway | Planned minutes between B trains at this time |
| Recent express runs | Express runs in this direction that finished in the last 30 min (dispatcher "in express mode") |
| Cars, cars behind | 1- or 2-car train (us / the train behind) |
| **Red Sox game** (2 features) | Minutes since first pitch / since the final out of today's Red Sox home game at Fenway (MLB Stats API). Blank on days with no home game |
| **Lateness at the end of the line** | Minutes our train will have to spare at the end of the line before its next trip's scheduled start, if it runs the rest of the way on schedule (negative = its next trip will start late). Blank for `ADDED` trips |
| **Rain, snow, temperature** | Preceding-hour precipitation total (mm), snowfall (cm), and instantaneous temperature (°C) at the arrival hour at BU (Open-Meteo historical weather) |

Other Fenway events (concerts, football) are not included: there's no complete public list of them, and most happen in June–August, which we cut anyway. Congestion with the other Green Line branches isn't a feature either: west of Kenmore the B line has its own tracks.

**Which extras we kept.** With one fixed LightGBM setting, we added the extra that raised the tune-month AP the most, and repeated while the best one added at least 0.003 (`feature_selection.csv`).

| Step | Feature added | Tune AP | Gain | Kept |
|---|---|---|---|---|
| 0 | November features + `old_feed` | 0.1998 | — | ✓ |
| 1 | **Temperature** | 0.2241 | +0.0243 | ✓ |
| 1 | Stops behind | 0.2144 | +0.0146 | |
| 1 | 2nd train behind ETA | 0.2113 | +0.0114 | |
| 1 | Red Sox (minutes since the final out) | 0.2084 | +0.0086 | |
| 1 | Lateness at the end of the line | 0.2015 | +0.0017 | |
| 2 | **Rain** | 0.2405 | +0.0164 | ✓ |
| 3 | **Stops behind** | 0.2533 | +0.0128 | ✓ |
| 4 | Best of the rest (2nd train behind ETA) | 0.2465 | −0.0068 | stop |

- **Stops behind** is kept again: the ETA says *when* the next train arrives, the stop count adds how many stops it still has to serve on the way, where it can be held up.
- **Rain and temperature** are kept. On rainy hours fewer trains go express (0.38–0.61% vs 0.82% in dry hours, train + tune months).
- **Red Sox games, lateness at the end of the line and snow** were never the best extra at any step, so they were not considered further. Lateness looked promising on its own (trains with no time to spare go express 1.7–1.9% of the time vs 0.46% with 5–10 min to spare), but the gap features already carry the same information: a late train is usually the one with a long gap in front.
- **Temperature's big tune gain is partly the season.** February 2026 is both the coldest tune month and the one with the fewest express runs (0.40%), so temperature partly stands in for "it's February". On the test months it barely matters (see [Fig. 7](#fig-7)).

**Final features: the 5 November features + `old_feed` + stops behind + rain + temperature.**

## 5. Model training and evaluation

### Training and evaluation procedure

**Split by date, never shuffled.** Tuning and testing use only the second-level feed (see [Fig. 1b](#fig-1b)).

| Split | Months (8:00–22:00) | Rows | Express | Base rate |
|---|---|---|---|---|
| Old (training only, if it helps) | Feb–May + Sep–Nov, 2022 – Nov 2024 | 477,438 | 6,227 | 1.30% |
| Train | Apr–May + Sep–Nov 2025 | 116,895 | 974 | 0.83% |
| Tune (model settings) | Feb–May 2026 | 79,841 | 547 | 0.69% |
| Test (scored once, at the end) | Sep 1 – Nov 16, 2026 | 41,693 | 306 | 0.73% |

Tuning is done on spring months and the final test is in fall. That is a useful but narrow seasonal transfer check; settings may still behave differently in other semesters. The yes/no threshold is picked on rolling out-of-fold predictions from the train+tune development period ([section 5c](#stacking)).

<a id="old-years"></a>

### 5a. Do the old years help?

Same LightGBM setting, trained three ways, scored on the tune months (`old_data_test.csv`):

| Training data | Rows | Express | Tune AP |
|---|---|---|---|
| 2025 only (second-level feed) | 116,895 | 974 | 0.175 |
| 2025 + 2022–2024 | 594,333 | 7,201 | 0.189 |
| **2025 + 2022–2024, with the `old_feed` flag** | 594,333 | 7,201 | **0.200** |

The old years help even with their noisier labels: 5× more express runs to learn from. The flag helps more, because the model can learn "old rows have extra 3-stop runs" separately from the patterns both feeds share. **All models train on 2025 + 2022–2024 with the flag.**

### 5b. The models

| Model | How it learns | Settings tried → chosen (best tune AP) |
|---|---|---|
| **Logistic regression** | One weight per feature, straight-line effects | C ∈ {0.001 … 10} → **0.01** |
| **November boosting, retrained** | sklearn gradient boosting with November's exact settings and features | Shows what the new data alone changes |
| **LightGBM** | Gradient boosting, grows trees leaf by leaf | 40 random settings → lr **0.01**, **31** leaves, ≥ **100** rows per leaf, L2 **1**, 60% rows / 60% features per tree, express weight **3**, **658** trees |
| **XGBoost** | Gradient boosting, grows trees level by level | 40 random settings → lr **0.05**, depth **6**, min child weight **20**, L2 **5**, gamma **2**, 60% / 80%, **151** trees |
| **CatBoost** | Gradient boosting with symmetric trees; handles the stop as a category itself | 12 random settings → depth **8**, lr **0.06**, L2 **10**, square-root balanced class weights, **344** trees |
| **Extra Trees** | Random forest with random split points; trees grown independently, not boosted | 4 settings → ≥ **25** rows per leaf, half the features per split, 400 trees |
| **Neural network** (PyTorch) | **3 hidden layers (256, 128, 64)**; stop and hour each get a small learned vector (embedding) | 16 settings → dropout **0.3**, weight decay **1e-4**, express weight **1**, **11** epochs; final = average of 3 networks with different random starts |

LightGBM, XGBoost and CatBoost are all **gradient boosting**: each new tree fixes the mistakes of the trees before it. "November boosting" is the same idea in sklearn, the model we used in November. Every boosted model grows up to 3,000 trees and stops once tune AP hasn't improved for 150 trees; the network stops after 4 epochs without improvement. Full search results: `data_processed/final/*_search.csv`.

<a id="stacking"></a>

### 5c. Stacking: models judging other models (3 layers)

The idea (same as our Kaggle midterm): models that learn in different ways make different mistakes, and a second layer of models can learn whom to trust when.

1. **Layer 1, rolling out-of-fold.** Join train + tune (the "dev" set), sort whole calendar weeks, and use six expanding-window splits. Each validation block follows its training weeks; the first validation block is a warm-up for the meta layer. Each prediction comes from a model trained on earlier weeks (plus the old years, if selected). Then refit each base model on all dev data for the test months.
2. **Layer 2, meta models.** Three models learn from the 7 base predictions (as log-odds) **plus the raw features**, so they can trust different models in different situations:
   - Meta: logistic (C ∈ {0.01, 0.1, 1} → 0.01)
   - Meta: Extra Trees (≥ 50 or 200 rows per leaf × 30% or 60% of inputs → 50, 30%)
   - Meta: Random Forest (same grid → 200, 30%)

Scored on rolling weekly blocks after the warm-up. A meta model for a validation block only fits on earlier rows whose base features are themselves out-of-fold, so future validation labels do not enter its training features (`meta_search.csv`).

3. **Layer 3, blend.** Average the three meta models' log-odds.

We also kept the simpler combinations from round 2: the plain LightGBM + XGBoost average, the NN + XGBoost blend (weight picked on the folds: 35% network), and round 2's "logistic + stop" stack.

**How a stack's weights are chosen.** The logistic stack fits one weight per base model on the out-of-fold predictions. A big weight means "this model knows something the others don't". A weight near 0 or below means it adds nothing new. This run: CatBoost 0.60, Extra Trees 0.45, LightGBM 0.40, XGBoost 0.32, neural network 0.25, November boosting −0.04, logistic regression −0.19. The two older, simpler models add nothing the newer ones don't already know.

**Picking the final model:** the one with the best **rolling dev AP**, picked before looking at the test months. Hyperparameters and feature choice were selected using the tune months, so dev AP is a model-selection diagnostic rather than an independent estimate. The test set is the independent performance check.

**Metric: average precision (AP)**, the area under the precision–recall curve. It asks: if we rank all trains from "most likely express" to least, how many real express runs are near the top? Random guessing scores the base rate (0.73% on test), so we also show AP as "× random". We report accuracy because it was asked for, but it says little here: "never express" is 99.3% accurate. **Two different cut-offs:** 25 s decides the *label* (did the train roll through?). The yes/no *threshold* is on the model's probability (flag a train if P(express) ≥ t). t is the one with the best F1 on the out-of-fold dev predictions, never tuned on the test months.

**Memory and time:** the prior full notebook ran in 99 minutes with a peak of 3.8 GB. (The network runs single-threaded: on macOS, PyTorch's threading library deadlocks with LightGBM's when both use several threads in one process.)

<a id="failure-cases"></a>

### Failure cases and limits

7 very different models and 3 layers of stacking land close together, and adding Red Sox games, end-of-line lateness and weather moved precision by less than a point. When that happens the limit is the information in the features, not the model. An express run is a dispatcher's call, and it depends on things the data doesn't have: the dispatcher's judgment, how full the train is (the B line reports no occupancy), and crew constraints. Most bunched trains still don't go express, and those are the false alarms. And at the moment a train *arrives*, nobody knows yet how long it will stand at the platform. (Predicting at departure would score higher, but it's useless to a rider who has to decide before the train pulls in.)

So the honest number is: **about 28 in 100 trains the model flags actually run express, 39× better than guessing, and it catches about half of all express runs.**

## 6. Data visualization + results

<a id="visual-analysis"></a>

### Visual analysis: thresholds, feed timing, months, hours, and the three-stop rule

<a id="fig-1"></a>

### Fig 1: why 25 s means "rolled through"

![Dwell histogram](figures/final/fig1_dwell_histogram.png)

**What it shows.** Dwell at the 6 middle corridor stops (school months, 8:00–22:00), as a share of all stop events. Left: Jan 2022 – Nov 2024. Right: Apr 2025 – Nov 2026.

**What we found:**

- **Two clear groups in both periods:** under ~20 s (the doors never opened) and 30 s+ (a normal stop). The valley between them is 22–28 s. **25 s sits in the valley**, so we kept the October threshold.
- **The left panel is spiky** (bars at 18, 24, 30 s): the old feed recorded most dwells in 6 s steps. [Fig. 1b](#fig-1b) shows when that changed.

**Why this is significant:**

![Dwell comparison](figures/final/fig1c_bue_vs_amory.png)

- **Dwell times match express patterns:** express trains in the BU corridor typically operate from BU East to Harvard Ave. Dwell times at BU East follow approximately a normal distribution, while dwell times at Amory, a skipped stop, has a clear second peak < 25s. This greatly supports the correlation between < 25s dwell time and express trains.

<a id="fig-1b"></a>

### Fig 1b: the feed changed how it times dwells

![Feed timing](figures/final/fig1b_feed_timing.png)

**What it shows.** For each month, the share of corridor dwell times that are an exact multiple of 6 s. If dwells are timed to the second, 1 in 6 (16.7%) lands on a multiple of 6 by chance.

**What we found:**

- **2022 – Nov 2024: 60–70%.** Not every dwell, but about two-thirds were rounded to 6 s steps. In Mar–Apr 2023, for example, a 12 s dwell shows up 13,476 times and a 13 s dwell 909 times.
- **Dec 2024 – Mar 2025: switching over** (50% → 28%).
- **Apr 2025 – Nov 2026: 16.3–17.0% every month,** exactly what timing to the second gives.
- **Why it matters for labels:** a real 21–27 s stop was often recorded as 24 s, under our 25 s cut-off. So in school months the old feed shows more "rolled through" stops (7.3% of corridor dwells on average vs 4.9% now) and more express runs (1.30% of rows vs 0.69–0.83%). The labels from the two feeds don't mean quite the same thing. **So tuning and testing use only Apr 2025 onward**; the old years can only join as extra training data, and only if they help ([section 5a](#old-years)).

<a id="fig-2"></a>

### Fig 2: why February–May and September–November

![By month](figures/final/fig2_by_month.png)

**What it shows.** Left: share of middle corridor stops that trains roll through. Right: share of current stops that start an express run. By calendar month, one line per year, 8:00–22:00.

**What we found (second-level feed, Apr 2025 on):**

| Months | Middle stops rolled through | Express rate |
|---|---|---|
| Feb–May, Sep–Nov (BU in session) | 6.3% | 0.74% |
| Jun–Aug (summer) | 8.0% | 0.85% |
| Dec–Jan (winter break) | 11.1% | 1.02% |

With BU out, fewer riders are waiting, so trains skip empty stops, and those skips can look like express runs without a dispatcher calling one. December and January look even more like that than summer, so both are cut.

<a id="fig-3"></a>

### Fig 3: why 8:00–22:00

![By hour](figures/final/fig3_by_hour.png)

**What it shows.** Left: share of current stops that go express, by arrival hour (school months, all hours). Right: of those express runs, the share where the next train arrives within 4 minutes.

**What we found:**

- **A real dispatcher express has a train close behind**: the next train picks up the skipped riders. From **8:00 to 21:59 most** express runs fit (64–82%, highest at 17:00–19:00).
- **Before 8:00 they mostly don't:** 10% at 5:00, 19% at 6:00, 51% at 7:00. The express *rate* is highest then (7.4% at 5:00) because early trains roll past empty platforms. **After 22:00** it drops again (61%, then 41% and 14%).
- So 6:00 was too early, and we cut to 8:00–22:00.

<a id="three-stop-rule"></a>

### Why "3 stops in a row" (not 2, not 4)

After a train stops at a corridor stop, how many stops in a row does it roll through? Per 1,000 trains that stopped (`skips_after_stop.csv`):

| Stops rolled through in a row | 0 | 1 | 2 | **3** | **4** | 5+ |
|---|---|---|---|---|---|---|
| Second-level feed (Apr 2025 on) | 957.4 | 18.6 | 16.3 | **3.7** | **3.5** | 0.5 |
| Old 6 s feed (2022 – Nov 2024) | 936.4 | 32.7 | 17.9 | **7.4** | **4.8** | 0.8 |

- **1–2 skips are common** (35 per 1,000): nobody waiting at that stop, nobody asking to get off. The count falls by 4–5× from 2 to 3. That's where dispatcher expresses start.
- **3 vs 4 depends on where the run starts**, because most westbound runs end at Harvard Ave (`skips_by_stop.csv`). From **BU Central**, the train can only skip Amory, Babcock and Packard's before Harvard Ave, which is exactly 3: 16.1 per 1,000 trains there skip exactly 3, and 0.1 skip 4 or more. From **BU East** it's mostly 4+ (25.6 per 1,000). A 4-stop rule would erase the BU Central → Harvard Ave express, which is the exact case this project is about.
- The old feed has **twice as many 3-stop runs** (7.4 vs 3.7) but similar 4+ runs. That's the 6 s timing noise again.

<a id="fig-4"></a>

### Fig 4: where express runs start

![By stop](figures/final/fig4_by_stop.png)

**What we found (Apr 2025 – Nov 2026):** westbound runs start mostly at **BU East (2.7%)** and **BU Central (1.6%)**; eastbound ones at **Packard's Corner (1.2%)** and **Harvard Ave (1.1%)**. Westbound Amory and eastbound BU Central almost never start one (≤ 0.004%). Same pattern as November, so the current stop is an important feature.

<a id="test-results-and-visualizations"></a>

### Test results and visualizations

**Saved results are from before the rolling-fold implementation.** That change may affect development scores, selected thresholds, and the chosen stack. Regenerate the outputs before treating these numbers as current; this workspace lacked the local alert archive and 2024 ArcGIS cross-check files needed to rerun the pipeline.

| Model | **Dev AP (out-of-fold)** | Test AP | Precision | Recall |
|---|---|---|---|---|
| **Stack: 3-layer (best on dev)** | **0.279** | **0.285** | **27.8%** | **51.0%** |
| Meta: logistic | 0.279 | 0.282 | 28.4% | 48.4% |
| Ensemble (LightGBM + XGBoost) | 0.278 | 0.282 | 30.0% | 47.4% |
| XGBoost | 0.277 | 0.282 | 29.7% | 46.4% |
| LightGBM | 0.277 | 0.283 | 30.9% | 44.4% |
| CatBoost | 0.276 | 0.286 | 28.8% | 47.4% |
| Blend: NN + XGBoost | 0.276 | 0.278 | 29.6% | 44.4% |
| Stack: logistic + stop (round 2) | 0.276 | 0.280 | 28.8% | 46.7% |
| Meta: Extra Trees | 0.275 | 0.283 | 27.7% | 49.7% |
| Meta: Random Forest | 0.273 | 0.279 | 28.5% | 51.0% |
| Neural network | 0.262 | 0.257 | 29.0% | 47.1% |
| Extra Trees | 0.255 | 0.257 | 27.9% | 46.1% |
| November boosting (retrained) | 0.235 | 0.263 | 28.9% | 45.4% |
| Logistic regression | 0.194 | 0.220 | 26.6% | 42.8% |


**Did the new features help?** Only a little. The previous run of this notebook had the same pipeline without the new features. Its 3-layer stack flagged 528 trains and caught 149 (28.2% precision, 48.7% recall, test AP 0.273). With rain and temperature it catches **7 more express runs (156)** at about the same precision (27.8%). Recall went up, but precision did not.

**Best model by month and direction (test, `test_breakdown.csv`):**

| Group | Express | Base rate | AP |
|---|---|---|---|
| Sep 2026 | 137 | 0.80% | 0.261 |
| Oct 2026 | 150 | 0.75% | 0.339 |
| Nov 1–16, 2026 | 19 | 0.43% | 0.288 |
| Westbound | 191 | 0.88% | 0.312 |
| Eastbound | 115 | 0.58% | 0.250 |

November has only 16 days and 19 express runs, so its AP is noisy.

**Does it work in every month, or only some?** Express runs are rarer in some months, so AP alone moves with the base rate. Out-of-fold, month by month (`dev_breakdown_by_month.csv`):

| Month | Express | Base rate | AP | × random |
|---|---|---|---|---|
| Apr 2025 | 188 | 0.77% | 0.243 | 32× |
| May 2025 | 221 | 0.86% | 0.285 | 33× |
| Sep 2025 | 198 | 0.93% | 0.320 | 34× |
| Oct 2025 | 203 | 0.85% | 0.324 | 38× |
| Nov 2025 | 164 | 0.76% | 0.284 | 37× |
| **Feb 2026** | 78 | **0.40%** | **0.161** | 40× |
| Mar 2026 | 165 | 0.75% | 0.253 | 34× |
| Apr 2026 | 104 | 0.65% | 0.322 | 50× |
| May 2026 | 200 | 0.89% | 0.308 | 35× |

The model ranks trains 32–50× better than random in **every** month, spring and fall alike, so there's no month it fails on. What changes is how many express runs there are to find. **February 2026 has half the usual rate** (0.40%, on the clean feed), so its AP is low even though its × random (40×) is normal. Our data doesn't say why February has fewer express runs.

<a id="fig-5"></a>

### Fig 5: how well each model ranks the trains

![PR curves](figures/final/fig5_pr_curves.png)

**What we found:**

- **Every non-linear model and every stack lands close together** (test AP 0.257–0.286, dev 0.255–0.279). Boosting, the neural network, random forests and three layers of stacking learn in very different ways and still agree.
- **Stacking helps only a little.** The 3-layer stack is the best on dev (0.279), just ahead of the meta logistic (0.279), the LightGBM + XGBoost average (0.278) and the best single models (0.277). Stacking only helps when the base models make *different* mistakes. Here they mostly make the same ones, so there's little for a second layer to fix.
- **Logistic regression is far behind (0.220).** The train-behind effect is a cut-off, not a straight line (see [Fig. 8](#fig-8)), and a linear model can't bend that sharply.
- **Among its top-scored trains the stack is often right:** at 5% recall 52% of flagged trains went express, at 10% 45%, at 20% 38%, at 40% 32%.

<a id="fig-6"></a>

### Fig 6: the yes/no calls

![Confusion matrix](figures/final/fig6_confusion_matrix.png)

The stack flags 562 of 41,693 trains. **156 of them went express (27.8% precision, vs a 0.73% base rate)**, catching **51.0% of all 306 express runs**. Only 0.98% of normal trains (406) are flagged by mistake. It misses 49% of express runs (150).

<a id="fig-7"></a>

### Fig 7: what the model relies on

![Feature importance](figures/final/fig7_feature_importance.png)

Shuffling **current stop** costs 20.5 AP points, **train behind ETA** 18.4, **front gap** 13.7, **stops behind** 9.0. Everything else is small: hour 2.2, minutes behind schedule 1.5, rain 1.2, temperature 0.4, and the delay alert and weekend ~0. Same story as November: **an express run fixes bunching**. It happens when the gap ahead is long and a train is close behind, at a few stops. Rain adds a little. Temperature, the biggest gain on the tune months, adds almost nothing on the test months, which fits it partly standing in for the season ([section 4](#feature-extraction)). The delay alert covers the whole branch for an hour or more, while an express call reacts to one gap within minutes, which the gap features already see.

<a id="fig-8"></a>

### Fig 8: does the pattern hold on months the model never saw?

![Observed vs predicted](figures/final/fig8_observed_vs_predicted.png)

- **Observed (left):** with the next train under 2 min away and 20+ min since the last one, **19.6%** went express. With the next train 6+ min away, it's under 2% in every cell.
- **Predicted (right):** same shape and close levels: **17.8% predicted vs 19.6% observed** in the riskiest cell, and within 2.3 points in every other cell. So a "20% chance" from the model means roughly that.

### Compared with round 2

Round 2 had a 0.79% test base rate, 0.182 test AP (23× random), and 21.3% precision. It tuned on old-feed labels; the current saved run uses clean-feed tuning and testing, the `old_feed` flag, winter-break filtering, and the DST fix (see the [model comparison](#test-results-and-visualizations)).
