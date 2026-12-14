# Data dictionary: zone-hour panel

One row = one taxi zone in one hour. 263 zones x every hour in the date range (January 2023 sample: 195,672 rows).

**Every feature uses only hours BEFORE the row's hour.** The row for 6pm sees data up to 5:59pm. That is what makes it a real next-hour forecast.

> **Never use `target_*` or `pickups_*` as model inputs.** They ARE the answer for that row. Using them leaks the answer into the model.

## Service suffixes

Most columns come in four versions:

| Suffix | Meaning |
|---|---|
| `_yellow` | Yellow taxis |
| `_green` | Green taxis (outer boroughs, upper Manhattan) |
| `_fhvhv` | High-volume for-hire: Uber, Lyft |
| `_total` | All three combined |

This is set up for the section 4 question. Restricted model: predict `target_yellow` from `*_yellow` features only. Combined model: predict `target_yellow` from all suffixes.

## Columns

### Identity and calendar
| Column | Meaning |
|---|---|
| `zone` | TLC LocationID, 1-263 |
| `borough`, `zone_name` | From the TLC zone lookup. EWR = Newark Airport |
| `hour` | Start of the hour, NYC local time |
| `hour_of_day` | 0-23 |
| `day_of_week` | 1 = Monday ... 7 = Sunday |
| `month` | 1-12 |
| `is_holiday` | 1 on US federal + New York State holidays, including observed days |

### Weather (previous hour)
| Column | Meaning |
|---|---|
| `temp_c_prev` | Temperature, degrees C |
| `precip_mm_prev` | Precipitation, mm |
| `snow_cm_prev` | Snowfall, cm |
| `wind_kmh_prev` | Wind speed, km/h |

From the Open-Meteo historical archive, one point over Manhattan. Uses the **previous** hour's observation because the assignment requires features known strictly before the prediction. If you'd rather treat the target hour's weather as a "forecast", that's a one-line change in `build_dataset.py`. Say so in the writeup if you do.

### Targets (do not use as features)
| Column | Meaning |
|---|---|
| `target_<s>` | `ln(1 + pickups)` this hour: what you predict |
| `pickups_<s>` | Raw pickup count this hour. For error-by-demand-level breakdowns |

### Demand history
| Column | Definition | Why this window |
|---|---|---|
| `lag_1_<s>`, `lag_2_<s>`, `lag_3_<s>` | Pickups 1, 2, 3 hours ago | Required. Short-term momentum |
| `lag_24_<s>` | Same hour yesterday | Required. Daily cycle |
| `lag_168_<s>` | Same hour last week | Required. Weekly cycle. **Also the seasonal baseline for MASE and the "historical mean" model** |
| `roll_3_<s>` | Mean pickups over the last 3 hours | Smooths the noisy 1-hour lag while still reacting within an evening rush |
| `roll_24_<s>` | Mean over the last 24 hours | Today's overall level, so a zone running hot or cold all day is visible |
| `same_hour_4wk_<s>` | Mean of the same hour over the last 4 weeks | A more stable weekly baseline than one week, which a single holiday or storm can distort. 4 weeks keeps it recent enough to track seasonal change |
| `trend_<s>` | `roll_3 - roll_24` | Positive = demand rising above today's level right now |

### Neighbors
| Column | Meaning |
|---|---|
| `nbr_lag_1_<s>` | Mean last-hour pickups across bordering zones |
| `nbr_roll_3_<s>` | Mean 3-hour rolling pickups across bordering zones |

Neighbors = zones whose borders touch (from the TLC zone shapefile). Zones that touch nothing (islands, airports) use their 3 nearest zones by center point instead.

### Supply and congestion
| Column | Meaning | Why |
|---|---|---|
| `dropoffs_lag_1_<s>` | Trips that ended in this zone last hour | Dropping-off cars become available supply, and drop-offs signal activity |
| `dropoffs_roll_3_<s>` | Mean drop-offs over the last 3 hours | Same, smoothed |
| `minutes_roll_3_<s>` | Mean trip duration (minutes) of trips from this zone that finished in the last 3 hours | Congestion proxy |
| `mph_roll_3_<s>` | Mean trip speed (mph) of trips from this zone that finished in the last 3 hours | Congestion proxy, less tied to trip length than duration |

**Blank values:** `minutes_roll_3` and `mph_roll_3` are blank when no trip from the zone finished in the last 3 hours (common for yellow and green outside Manhattan). XGBoost handles blanks natively. For linear models, fill them first (e.g. with the zone's median) and add a "was blank" flag.

## Cleaning rules

A trip is dropped if:

1. Its pickup date doesn't match the month of the file it came from (files carry a few trips dated 2008, 2099, etc.)
2. Dropoff is at or before pickup
3. It lasted more than 3 hours
4. Distance is 0 or 100+ miles

Zones 264 and 265 (Unknown / outside NYC) are excluded. An hour with no trips is a row with 0 pickups, not a missing row, so the lags always point at the right hour.

January 2023 result: kept 97.1% of yellow, 94.6% of green, 99.96% of FHVHV trips.

## Known limitations
- **Daylight saving:** times are NYC local with no timezone. The spring-forward hour (2am in March) is a row of zeros, and the fall-back hour (1am in November) holds two hours of trips. That's 2 hours a year. Worth excluding from evaluation.
- **One weather point:** the Open-Meteo grid cell it uses sits near the Hudson. NYC weather is near-uniform hour to hour, but a summer storm can hit one borough and miss another.
