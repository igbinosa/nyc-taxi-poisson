# Taxi demand dataset: quick guide

## The goal

Predict how many taxi pickups will happen in each NYC neighborhood **in the next hour**, using only what we know up to now.

## What's in the file

NYC's Taxi & Limousine Commission (TLC) splits the city into **263 neighborhoods called taxi zones** (e.g. Midtown Center, JFK Airport). Every trip record says which zone it started and ended in.

The file has **one row per zone per hour**. Each row answers: "How many pickups happened in this zone during this hour, and what did we know right before it?"

- Right now: **January 2023** (263 zones x 744 hours = 195,672 rows)
- Coming soon: **all of 2023-2024**, same columns, so code written on January works unchanged

## How to open it

It's a `.parquet` file (a compact table format). Don't open it in a text editor. Load it in Python:

```python
import pandas as pd
df = pd.read_parquet("panel_2023-01_2023-01.parquet")
```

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
| `minutes_roll_3`, `mph_roll_3` | Average length and speed of trips that finished in the last 3 hours (a traffic signal) |
| `temp_c_prev`, `precip_mm_prev`, `snow_cm_prev`, `wind_kmh_prev` | Last hour's temperature, rain, snow and wind |
| `hour_of_day`, `day_of_week`, `month`, `is_holiday` | Calendar. `day_of_week`: 1 = Monday, 7 = Sunday |
| `zone`, `borough`, `zone_name` | Which zone this is |

## Test

The lazy guess is "same as last week", which is `lag_168_yellow`. The project's **MASE** score compares our model's average error to that lazy guess. MASE = our model's average error ÷ the lazy guess's average error, so:

- **Below 1:** our model's error is smaller, so it beat the lazy guess. For example, 0.7 means 30% less error.
- **Exactly 1:** same error as the lazy guess, so the model added nothing.
- **Above 1:** more error than just copying last week. A model that does worse than a free, no-effort guess isn't worth using.

Both errors are measured on the same rows: on the validation months while tuning, and on the **2024 test data** for the final number we report. Never look at the 2024 score while choosing settings.

## Good to know

- **Blank cells:** `minutes_roll_3` and `mph_roll_3` are blank when no trip from the zone finished in the last 3 hours (common for quiet zones). XGBoost handles blanks on its own. For linear regression and Lasso, fill them first, e.g. with the zone's typical value.
- **Cleaning:** broken trip records were removed: wrong dates, trips that end before they start or last over 3 hours, and 0 or 100+ miles. That kept 97% of yellow trips.
- **Speed:** random forest is slow on the full two years, so keep its settings search small.

Questions about any column: ask Stephen.
