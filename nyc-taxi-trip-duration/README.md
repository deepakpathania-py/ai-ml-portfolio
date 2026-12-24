# How Predictable Is a New York Taxi Trip at the Moment It Starts?

**A white paper on 90.7 million trips, built on one machine with DuckDB and scikit-learn**

Author: Deepak | December 2026 | Full analysis: [`nyc_taxi_trip_duration.ipynb`](nyc_taxi_trip_duration.ipynb)

**[Try the live demo](https://ai-ml-portfolio-deepakpathania.streamlit.app/)**: predict a trip and explore congestion pricing. The first load can take a moment.

---

## Executive summary

This project predicts how long a New York Yellow Taxi trip will take, using only what is known when the passenger gets in. It covers every Yellow Taxi record from January 2023 to March 2025.

- **A simple lookup goes a long way.** The usual time for the same route and time of day is wrong by 4.63 minutes on average, half the error of a citywide median (9.54).
- **Machine learning adds a reliable but modest gain.** Boosted trees reach 4.33 minutes, or 4.20 when told how slow traffic has been over the past week.
- **Better data now matters more than better algorithms.** The best model closes about three quarters of the gap between the lookup and an approximate limit for zone-and-time information.
- **The obvious policy chart was misleading.** Errors fell sharply when congestion pricing began in January 2025, but most of that was seasonal. A same-route comparison found a smaller change, of about 3.6%, that season does not explain.

![Test error by model](figures/fig3_models.png)

## Contents

1. [The problem](#1-the-problem)
2. [Data](#2-data)
3. [Pipeline](#3-pipeline)
4. [Data quality findings](#4-data-quality-findings)
5. [Features](#5-features)
6. [Modelling and evaluation design](#6-modelling-and-evaluation-design)
7. [Results](#7-results)
8. [Did congestion pricing speed up trips?](#8-did-congestion-pricing-speed-up-trips)
9. [Recommendations](#9-recommendations)
10. [Limitations](#10-limitations)
11. [Run it yourself](#11-run-it-yourself)
12. [Try the demo](#12-try-the-demo)
13. [References](#13-references)

## 1. The problem

Passengers, drivers and dispatchers all need a time estimate **before** the trip happens. Taxi records are completed **after** it ends, so several columns contain the answer in disguise. The metered fare depends partly on elapsed time, and the metered distance depends on the route actually driven.

This project excludes both from its models. Every prediction uses only pickup zone, stated destination zone, date and time, passenger count, and patterns from earlier trips. To show why this matters, one experiment adds the metered distance on purpose. It cuts validation error by 0.57 minutes, more than machine learning gains over the lookup, yet such a model could never be used at pickup.

## 2. Data

**Source:** [NYC Taxi and Limousine Commission (TLC) Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), 27 monthly PARQUET files (1.5 GB), plus the TLC taxi zone lookup.

| Period | Role | Trips after cleaning |
|---|---|---:|
| Jan to Dec 2023 | History: builds route and speed statistics only | 36,443,393 |
| Jan to Jun 2024 | Training | 19,391,305 |
| Jul to Aug 2024 | Validation: chooses settings | 5,745,346 |
| Sep to Dec 2024 | Test | 13,955,359 |
| Jan to Mar 2025 | Shift: stability after congestion pricing | 10,236,852 |

The split follows time because a real system always predicts the future. A random split would put trips from the same storm or parade in both training and test data.

## 3. Pipeline

```mermaid
flowchart LR
    A[27 PARQUET files<br/>90.7M trips] --> B[Schema and<br/>validity checks]
    B --> C[8 cleaning rules<br/>85.8M kept]
    C --> D[2023 route and<br/>speed history]
    C --> E[Pickup-time<br/>features]
    D --> E
    E --> F[1.5M training<br/>sample]
    F --> G[Ridge and<br/>boosted trees]
    G --> H[Score all test and<br/>2025 trips]
    H --> I[Error analysis<br/>in SQL]
```

**DuckDB does the data work on all rows.** It reads PARQUET directly, loads only the columns needed and spills to disk when memory runs short. Python receives a training sample, then one month at a time for scoring. Predictions go back into DuckDB, so the error analysis is SQL over 24 million scored trips.

The complete notebook ran in under 20 minutes on a machine with 2 cores and 8 GB of memory.

## 4. Data quality findings

Cleaning removed 5.4% of records. The more useful finding is that **quality problems were neither random nor stable**.

![Where and when data is lost](figures/fig1_attrition.png)

- **Missing values were structural.** Every trip with a missing passenger count also had payment type 0 and no rate code. Their share rose from 2.3% of records in January 2023 to over 22% in early 2025. Deleting them would have removed a growing and different group of trips, so they were kept and flagged.
- **One rule changed its effect over time.** Removing non-positive fares was minor in 2023, but it pushed losses to 9% in early 2025. The models predicted those rejected trips about as well as normal ones, which suggests many were real journeys with a billing problem.
- **File formats drifted.** Eight columns changed type, spelling or availability between months, without raising an error.

## 5. Features

| Group | What it captures |
|---|---|
| Time | Hour, weekday, holidays |
| Place | Zones, boroughs, airports, same-zone trips |
| History (2023) | Usual duration, distance and popularity of the route, and usual pace by zone and hour |
| Recent traffic | How much slower than usual the city was yesterday and over the past seven days |
| Passenger | Passenger count, and whether it was missing |

History features use 2023 only, so no trip influences its own prediction. Rare routes fall back to broader averages.

**Congestion does not follow a two-peak rush hour.** Weekday traffic is slowest from about 11:00 to 16:00. Wednesday at noon runs at about 7 mph, against about 20 mph on Tuesday at 4 am.

![Median pace by hour of week](figures/fig2_pace.png)

## 6. Modelling and evaluation design

- **Models:** a citywide median, a route lookup, ridge regression and histogram gradient-boosted trees. The lookup is the baseline that matters, because it is what a sensible person would build first.
- **Loss function:** squared error, absolute error and squared error on $\log(1+y)$ were compared on validation data. The log version won. Changing the loss gained 0.08 minutes, while more than quadrupling the size of the trees gained 0.01 to 0.02.
- **Metric:** mean absolute error (MAE), in minutes.
- **Uncertainty:** confidence intervals resample whole **days**, because trips on the same day share weather and events. They are computed on the *difference* between two models.

## 7. Results

| Model | Test MAE | Test RMSE | Test R² | Bias | 2025 MAE |
|---|---:|---:|---:|---:|---:|
| Citywide median | 9.54 | 15.20 | -0.13 | -5.10 | 7.64 |
| Route lookup | 4.63 | 7.69 | 0.71 | -2.50 | 3.55 |
| Ridge regression (with recent traffic) | 4.33 | 7.01 | 0.76 | -1.18 | 3.45 |
| Boosted trees, no recent traffic | 4.33 | 7.06 | 0.76 | -2.18 | 3.36 |
| **Boosted trees** | **4.20** | **6.70** | **0.78** | **-1.10** | **3.28** |

*Minutes, except R². Negative bias means predictions are too short on average.*

**The gain is reliable.** Boosted trees save 0.43 minutes per trip over the lookup (95% interval 0.36 to 0.49) and win on 93% of test days.

**How to read the 4.20.** The recent-traffic feature was added after an earlier version of this work showed autumn trips being underestimated, on the same test months. Its test gain is therefore somewhat optimistic, and it did not help on the validation months. **4.33 is the more cautious headline.** The feature still helped in early 2025, by about 0.07 minutes.

### Which features matter

![Effect of removing features](figures/fig4_ablation.png)

Raw zone numbers, hour and weekday alone are 0.70 minutes worse than the full feature set. Dropping any single group costs little, because the groups overlap. Dropping both sources of route knowledge costs 0.44 minutes.

### Where the model struggles

- **Rare routes** (under 20 past trips) are the worst served, but also gain most from learning: error falls from 17.0 to 12.7 minutes.
- **Trips of 40 minutes or more** are 7% of trips and 21% of all error.
- **Trips under 10 minutes** are predicted slightly better by the simple lookup.
- **Seven of the ten hardest days** were on New York's published Gridlock Alert list, including the UN General Assembly week. That makes the list a cheap feature for the next version.

## 8. Did congestion pricing speed up trips?

Since 5 January 2025, vehicles entering Manhattan at or below 60th Street pay a toll, and taxi trips carry a per-trip charge.

![Error and bias by month](figures/fig7_time.png)

**The tempting answer is wrong.** The lookup's error fell from 5.15 minutes in December 2024 to 3.50 in January 2025. In January 2024, with no charge, it was already 3.55.

**A fairer test compares each route with itself** between 6 January and 31 March of each year:

| Change in median trip duration | 2023 to 2024 (before) | 2024 to 2025 (after) |
|---|---:|---:|
| Routes inside the charging zone | +3.9% | -2.2% |
| Routes crossing its boundary | +3.5% | -2.1% |
| Routes that never touch it | +2.0% | +1.5% |
| **Inside zone, relative to untouched routes** | **+1.9%** | **-3.6%** |

Routes in the zone were getting slower relative to others, and that reversed after the charge began. This is **consistent with** congestion pricing speeding up traffic, but it is not proof. Other conditions changed between the winters, and diverted traffic may have slowed the comparison routes. For a rider, the effect is about half a minute on a 15-minute trip.

## 9. Recommendations

1. **Build the lookup table first.** It delivers about 92% of the total improvement over a citywide guess.
2. **Match the loss function to the goal** before making the model larger.
3. **Spend the next effort on new data**, such as event calendars, weather and live traffic.
4. **Compare like with like** before crediting a policy with a change.
5. **Monitor cleaning rules over time**, as you would a model.

## 10. Limitations

- The destination is assumed to be known at pickup, but the data records where the trip *ended*.
- Recent traffic needs a live feed of completed trips. The public files are released later.
- Taxi zones are coarse, and the models see no weather, roadworks or live traffic.
- Cleaning uses facts known only after the trip. With rejected trips put back, MAE rises from 4.20 to 4.87 minutes.
- Results describe Yellow Taxis, mostly in Manhattan, and should not be applied to app-based trips.
- The TLC publishes what vendors submit and does not guarantee its accuracy.

## 11. Run it yourself

You need Python 3.11 or later, and about 5 GB of free disk space.

```bash
pip install -r requirements.txt
python prepare_data.py
jupyter lab nyc_taxi_trip_duration.ipynb
```

Then run all cells. The working database is created in `tlc_work` in your home folder, and figures are saved to `results_v3/`.

### Get the data

The data is not stored in this repository because of its size. `prepare_data.py` downloads it from the TLC and checks that every file is complete and has the columns the notebook needs.

| Command | What it does |
|---|---|
| `python prepare_data.py` | Downloads missing files into `data/` (about 1.5 GB), then checks them |
| `python prepare_data.py --check` | Checks files you already have, without downloading |
| `python prepare_data.py --standardise` | Also writes copies to `data_standardised/` (about 1 GB) |

**To download by hand instead:**

1. Open the [TLC Trip Record Data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
2. For each month from January 2023 to March 2025, download **Yellow Taxi Trip Records**.
3. Further down the page, download the **Taxi Zone Lookup Table** (CSV).
4. Save everything in `data/` without renaming, for example `yellow_tripdata_2023-01.parquet` and `taxi_zone_lookup.csv`.
5. Run `python prepare_data.py --check`.

**No conversion is needed for the notebook.** It reads the original files and handles their differences itself, as part of the analysis. The standardised copies are for reuse elsewhere: they give every month the same 11 columns and types, and they keep every row, including bad records.

### Settings

| Environment variable | Default | Purpose |
|---|---|---|
| `TLC_MEMORY` | `8GB` | DuckDB memory limit. Use `4GB` on a small machine. |
| `TLC_SCORE_MEMORY` | `4GB` | DuckDB limit while models are scoring. Use `2GB` on a small machine. |
| `TLC_DATA_DIR` | `data` | Where the monthly files are stored |
| `TLC_WORK_DIR` | `~/tlc_work` | Where the working database is stored |

```text
.
├── README.md                       this white paper
├── nyc_taxi_trip_duration.ipynb    full analysis, with outputs
├── prepare_data.py                 downloads, checks and standardises the data
├── build_app_data.py               creates the demo app's files
├── app/                            interactive demo (Streamlit)
├── requirements.txt
├── .gitignore                      keeps data and databases out of Git
└── figures/                        charts used in this paper
```

Training samples are chosen by hash, so the same trips are selected on every run. Small differences in the last decimals are possible between machines.

## 12. Try the demo

**Live app:** https://ai-ml-portfolio-deepakpathania.streamlit.app/

The app has two tabs. The **trip predictor** compares the model with the simple lookup, shows a likely range and finds the best time to leave. The **congestion pricing explorer** compares any well-travelled route before and after the charge.

![The trip predictor](figures/demo.png)

To run it on your computer, from this folder:

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

It needs no data download: the model and summary tables are in `app/assets/` (about 3 MB).

**What to know about its estimates**

- It uses the boosted trees **without** recent traffic (4.33 minutes average test error), because a public demo has no live feed.
- The likely range was built from validation trips to hold 80% of actual times. It held 75% on the autumn 2024 test trips and 82% in early 2025.
- It declines to answer when neither the route nor the two boroughs have enough past trips.

`python build_app_data.py` recreates the app's files after the notebook has been run.

## 13. References

- NYC Taxi and Limousine Commission. [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
- NYC Taxi and Limousine Commission. [Data Dictionary: Yellow Taxi Trip Records](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf), 18 March 2025.
- NYC Department of Transportation. [Gridlock Alert Days 2024](https://www.nyc.gov/html/dot/html/pr2024/gridlock-alert-days.shtml), 17 September 2024.
- ABC7 New York. [NYC Gridlock Alert Days 2024](https://abc7ny.com/post/nyc-gridlock-alert-days-2024-united-nations-general-assembly-holiday-traffic/15325175).
- [DuckDB documentation](https://duckdb.org/docs/) and [scikit-learn HistGradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).

*This is an independent analysis of public data. It is not affiliated with or endorsed by the TLC or the City of New York.*
