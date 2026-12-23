# NYC taxi demand: data pipeline and Poisson baseline

Next-hour yellow taxi pickups for each of NYC's 263 taxi zones. This repo is my part of a five-person Columbia IEOR 4525 (Machine Learning for Financial Engineering and OR) project: the leak-free data pipeline and the Poisson regression.

- Live results: https://taxi-poisson-dashboard.vercel.app
- Full team project (11 models, fleet simulator): https://nyc-taxi-jet.vercel.app and [the team repo](https://github.com/Yassinekraiem08/nyc-taxi-demand-forecasting)

## Result

On the 2024 test year (2.31M zone-hours), the yellow-only Poisson model scores MASE 0.768 (log scale), so it beats the same-hour-last-week guess by about 23%. Adding green taxi and Uber/Lyft history improves log MAE by 0.87% and takes 10.7x longer to train. Forecasting the Poisson median beat forecasting the mean on every 2023 validation month.

## The leak we caught

The first version filed each trip's duration and speed under its pickup hour. A trip that ran 12:50 to 2:30 was then visible to the 2:00 forecast, before it had finished. Duration and speed are now filed by drop-off hour, and `test_trip_time_and_speed_count_only_finished_trips` fails if the bug comes back.

## Just want the data?

Load the panel and start modeling:

```python
import pandas as pd
train = pd.read_parquet("data/output/panel_2023-01_2023-12.parquet")  # training + CV folds
test = pd.read_parquet("data/output/panel_2024-01_2024-12.parquet")   # final test only
```

Every column is explained in [DATA_DICTIONARY.md](DATA_DICTIONARY.md). Read the warning at the top about `target_*` and `pickups_*` before training anything.

## Rebuild it yourself

```bash
pip install -r requirements.txt
python download.py 2022-12 2023-01        # month range, inclusive; ~1 GB
python build_dataset.py 2023-01 2023-01   # panel months; needs the month before downloaded too
pytest                                    # 8 tests on the pipeline logic
python poisson.py                         # needs the full panels below; writes data/output/poisson_*.csv
python dashboard/build.py                 # regenerates the dashboard page from the results
```

Full project range (2023 for training and CV, 2024 for the final test):

```bash
python download.py 2022-12 2024-12        # ~13 GB, takes a while
python build_dataset.py 2023-01 2023-12   # 2,303,880 rows; built per year to fit 16 GB RAM
python build_dataset.py 2024-01 2024-12   # 2,310,192 rows; lags still reach back into Dec 2023
```

## Files

| File | What it does |
|---|---|
| `download.py` | Fetches TLC trip files (yellow, green, Uber/Lyft), zone lookup and shapes, hourly weather |
| `build_dataset.py` | Cleans trips, counts them per zone and hour, fills empty hours with 0, builds all features |
| `test_pipeline.py` | Checks zero-fill, no future data in features, cleaning rules, neighbors, drop-offs, weather timing, holidays |
| `poisson.py` | Poisson regression with L2 penalty chosen on five expanding 2023 folds, scored once on 2024 |
| `dashboard/` | Source for the results page (`build.py` inlines the CSVs into `template.html`) |
| `DATA_DICTIONARY.md` | Every column, every cleaning rule, and why each window was chosen |

Raw data and the panel parquet files are not in git (too large). Rebuild with the scripts. The Poisson score files are in `data/output/`.
