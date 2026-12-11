"""Download TLC trip files, zone lookup/shapes, and hourly weather into data/raw/.

Usage:  python download.py 2022-12 2023-01      (inclusive month range)
The month BEFORE your panel's first month is needed for lag/rolling features.
"""
import sys
from pathlib import Path

import pandas as pd
import requests

TLC = "https://d37ci6vzurychx.cloudfront.net"
SERVICES = ["yellow", "green", "fhvhv"]
RAW = Path("data/raw")


def fetch(url, dest):
    if dest.exists():
        return
    print("downloading", dest.name)
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(dest)  # only a complete file gets the real name


def weather(start, end, dest):
    # Single point over Manhattan; NYC weather is near-uniform at hourly resolution.
    r = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params=dict(latitude=40.78, longitude=-73.97, start_date=start, end_date=end,
                    hourly="temperature_2m,precipitation,snowfall,wind_speed_10m",
                    timezone="America/New_York"),
        timeout=60,
    )
    r.raise_for_status()
    pd.DataFrame(r.json()["hourly"]).to_csv(dest, index=False)


def main(first, last):
    RAW.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(first, last, freq="M").strftime("%Y-%m")
    for m in months:
        for s in SERVICES:
            fetch(f"{TLC}/trip-data/{s}_tripdata_{m}.parquet", RAW / f"{s}_tripdata_{m}.parquet")
    fetch(f"{TLC}/misc/taxi_zone_lookup.csv", RAW / "taxi_zone_lookup.csv")
    fetch(f"{TLC}/misc/taxi_zones.zip", RAW / "taxi_zones.zip")
    end = pd.Period(last, "M").end_time.strftime("%Y-%m-%d")
    weather(f"{first}-01", end, RAW / f"weather_{first}_{last}.csv")


if __name__ == "__main__":
    main(*sys.argv[1:3])
