# Taxi demand dataset: quick guide

## The goal

Predict how many taxi pickups will happen in each NYC neighborhood **in the next hour**, using only what we know up to now.

## What's in the files

NYC's Taxi & Limousine Commission (TLC) splits the city into **263 neighborhoods called taxi zones** (e.g. Midtown Center, JFK Airport). Every trip record says which zone it started and ended in.

The file has **one row per zone per hour**. Each row answers: "How many pickups happened in this zone during this hour, and what did we know right before it?"

There are two files, one per year, with identical columns:

| File | Rows | Use it for |
|---|---|---|
| `panel_2023-01_2023-12.parquet` | 2,303,880 (263 zones x 8,760 hours) | Training and the 5 cross-validation folds |
| `panel_2024-01_2024-12.parquet` | 2,310,192 (263 zones x 8,784 hours, leap year) | The final test, once, at the very end |

The 2024 file's lags reach back into December 2023, so its first hours are as complete as any other.

## How to open it

They're `.parquet` files (a compact table format), about 280 MB each. Don't open them in a text editor. Load them in Python:

```python
import pandas as pd
train = pd.read_parquet("panel_2023-01_2023-12.parquet")
test = pd.read_parquet("panel_2024-01_2024-12.parquet")
```

Each file takes about 4 GB of memory once loaded. On a smaller laptop, load only the columns you need: `pd.read_parquet(path, columns=["zone", "hour", "target_yellow", ...])`.

## What to predict

**`target_yellow`**: the number of yellow-taxi pickups in that zone and hour, put through `ln(1 + pickups)`. The log keeps busy zones (thousands of trips) from drowning out quiet ones.

`pickups_yellow` is the same number before the log. Use it to turn predictions back into trip counts or to group results by how busy a zone is.

**Never feed any `target_` or `pickups_` column into a model.** They are the answer for that row. Using them is like taking a test with the answer key.

## The four versions of most columns

The data covers three kinds of rides. Most columns come in four versions, marked by their ending:

| Ending | Rides counted |
|---|---|
| `_yellow` | Yellow taxis |
| `_green` | Green taxis (outer boroughs, upper Manhattan) |
| `_fhvhv` | Uber and Lyft |
| `_total` | All three added together |

This lets us answer the project's main question: **does knowing about Uber/Lyft help predict yellow taxis?**

- **Yellow-only model:** use only `_yellow` columns
- **Combined model:** use all of them

## Features (model inputs)

Every feature uses only hours **before** the row's hour. The 6pm row only knows what happened up to 5:59pm, just like a real forecast.

| Column | Plain meaning |
|---|---|
| `lag_1`, `lag_2`, `lag_3` | Pickups 1, 2 and 3 hours ago |
| `lag_24` | Pickups at the same hour yesterday |
| `lag_168` | Pickups at the same hour last week (168 hours = 1 week) |
| `roll_3`, `roll_24` | Average pickups per hour over the last 3 / 24 hours |
| `same_hour_4wk` | Average for this same hour over the last 4 weeks |
| `trend` | `roll_3 - roll_24`. Positive = getting busier than usual today |
| `nbr_lag_1`, `nbr_roll_3` | Same idea, averaged over the zones that border this one |
| `dropoffs_lag_1`, `dropoffs_roll_3` | Trips that ended here recently (more cars freed up nearby) |
| `minutes_roll_3`, `mph_roll_3` | Average trip length and speed lately (a traffic signal) |
| `temp_c_prev`, `precip_mm_prev`, `snow_cm_prev`, `wind_kmh_prev` | Last hour's temperature, rain, snow and wind |
| `hour_of_day`, `day_of_week`, `month`, `is_holiday` | Calendar. `day_of_week`: 1 = Monday, 7 = Sunday |
| `zone`, `borough`, `zone_name` | Which zone this is |

## Test

The lazy guess is "same as last week", which is `lag_168_yellow`. The project's **MASE** score compares our model's average error to that lazy guess. MASE = our model's average error ÷ the lazy guess's average error, so:

- **Below 1:** our model's error is smaller, so it beat the lazy guess. For example, 0.7 means 30% less error.
- **Exactly 1:** same error as the lazy guess, so the model added nothing.
- **Above 1:** more error than just copying last week. A model that does worse than a free, no-effort guess isn't worth using.

Both errors are measured on the same rows: on the validation months while tuning, and on the **2024 test data** for the final number we report.

## Training and testing

| Fold | Train on | Check on |
|---|---|---|
| 1 | Jan-Jun 2023 | Jul 2023 |
| 2 | Jan-Jul 2023 | Aug 2023 |
| 3 | Jan-Aug 2023 | Sep 2023 |
| 4 | Jan-Sep 2023 | Oct 2023 |
| 5 | Jan-Oct 2023 | Nov 2023 |

1. Pick each model's settings using the 5 folds above. Never shuffle rows randomly: that lets the future leak into training.
2. Refit the chosen model once on **all of 2023**.
3. Predict 2024 once and report that. Don't go back and change settings after seeing the 2024 score.

Random forest's built-in "out-of-bag" score is not a valid check here. It holds out random hours, and a held-out 6pm row sits right next to the 5pm and 7pm rows it trained on. Use the folds.

Optional extra: retrain month by month through 2024 (train through January to predict February, and so on). That's legitimate because it only uses the past, but report it separately from the main single-fit result.

## Good to know

- **Blank cells:** only `minutes_roll_3` and `mph_roll_3` have them, when a zone had no trips in the last 3 hours, so there was no trip to time. Every other column is complete.

  | Version | Rows blank (2023 / 2024) |
  |---|---|
  | `_yellow` | 51% / 40% |
  | `_green` | 85% / 88% |
  | `_fhvhv`, `_total` | 3% / 3% |

  **Don't fill them with 0.** Zero minutes or zero mph would tell the model traffic did something impossible. Instead:
  - **XGBoost:** leave them blank. It learns how to handle them.
  - **Linear, Lasso, random forest:** fill with the median and add a 0/1 "was blank" column. `SimpleImputer(strategy="median", add_indicator=True)` inside a scikit-learn `Pipeline` does both.
  - Work out the medians from the **training rows only**, then reuse those same numbers on validation and 2024 rows.
- **Cleaning:** broken trip records were removed: wrong dates, trips that end before they start or last over 3 hours, and 0 or 100+ miles. That kept 97% of yellow trips.
- **Daylight saving:** the 2am hour on the March switch is always 0, and 1am on the November switch holds two hours of trips. Leave those 2 hours a year out of error scoring.
- **Checks passed:** every zone has every hour, last hour's count always matches the real previous hour (including across months and years), weather is complete, and monthly totals match the scale TLC publishes (about 3M yellow and 19-21M Uber/Lyft trips a month).
- **Speed:** random forest is slow on millions of rows, so train it on a sample and keep its settings search small.

Questions about any column: ask Stephen.
