# IEOR 4525: Taxi-demand forecasting

Predict next-hour pickups (`ln(1 + pickups)`) in each of NYC's 263 taxi zones, then use the predictions to reposition vehicles.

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
pip install duckdb pandas pyarrow geopandas holidays requests pytest scikit-learn xgboost
brew install libomp                       # Mac only: XGBoost needs it
python download.py 2022-12 2023-01        # month range, inclusive; ~1 GB
python build_dataset.py 2023-01 2023-01   # panel months; needs the month before downloaded too
pytest                                    # 8 tests on the pipeline logic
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
| `DATA_DICTIONARY.md` | Every column, every cleaning rule, and why each window was chosen |

Raw and output data live in `data/` and are not in git (too large). Rebuild with the scripts.
