"""Build the zone x hour panel from data/raw/ into data/output/.

Usage:  python build_dataset.py 2023-01 2023-01   (panel months, inclusive)
The month before the first panel month must also be downloaded: lags reach back 4 weeks.
See DATA_DICTIONARY.md for every column and cleaning rule.
"""
import sys
from pathlib import Path

import duckdb
import geopandas as gpd
import holidays
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/output")
SERVICES = ["yellow", "green", "fhvhv", "total"]
COLS = {  # service -> (pickup time, dropoff time, distance) column names in the TLC files
    "yellow": ("tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance"),
    "green": ("lpep_pickup_datetime", "lpep_dropoff_datetime", "trip_distance"),
    "fhvhv": ("pickup_datetime", "dropoff_datetime", "trip_miles"),
}
FEATURES = ["lag_1", "lag_2", "lag_3", "lag_24", "lag_168", "roll_3", "roll_24", "same_hour_4wk",
            "trend", "dropoffs_lag_1", "dropoffs_roll_3", "minutes_roll_3", "mph_roll_3",
            "nbr_lag_1", "nbr_roll_3"]


def load_raw(con, months):
    """View `raw_trips`: every trip from every service in one schema, unfiltered."""
    parts = []
    for s, (pu, do, miles) in COLS.items():
        files = [str(RAW / f"{s}_tripdata_{m}.parquet") for m in months]
        parts.append(f"""
            SELECT '{s}' AS service, regexp_extract(filename, '(\\d{{4}}-\\d{{2}})\\.parquet', 1) AS src_month,
                   {pu} AS pickup, {do} AS dropoff, PULocationID AS pu_zone, DOLocationID AS do_zone,
                   {miles} AS miles
            FROM read_parquet({files}, filename = true)""")
    con.execute("CREATE OR REPLACE VIEW raw_trips AS " + " UNION ALL ".join(parts))


def clean_trips(con):
    """View `trips`: drops stray-dated, impossible, and implausible trips. Zones 264/265 drop out at the grid join."""
    con.execute("""
        CREATE OR REPLACE VIEW trips AS
        SELECT service, pickup, dropoff, pu_zone, do_zone, miles,
               date_diff('second', pickup, dropoff) / 60.0 AS minutes
        FROM raw_trips
        WHERE strftime(pickup, '%Y-%m') = src_month           -- files carry a few trips dated 2008, 2099, ...
          AND dropoff > pickup AND dropoff <= pickup + INTERVAL 3 HOUR
          AND miles > 0 AND miles < 100
    """)


def build_panel(con, zones, nbrs, weather, hist_start, start, end):
    """Table `panel`: one row per zone and hour in [start, end). Features use only hours before the row's hour."""
    con.register("zones", zones)
    con.register("nbrs", nbrs)
    con.register("weather", weather)
    years = range(hist_start.year, end.year + 1)
    con.register("hols", pd.DataFrame({"day": pd.to_datetime(list(holidays.US(subdiv="NY", years=years)))}))

    # shortcut: timestamps are naive local time, so the DST spring-forward hour is a zero row and the
    # fall-back hour holds two hours of trips. Upgrade: convert to UTC if those two hours matter.
    con.execute(f"""
        CREATE OR REPLACE TABLE hourly AS
        WITH t AS (SELECT * FROM trips UNION ALL SELECT * REPLACE ('total' AS service) FROM trips),
        pu AS (SELECT service, pu_zone AS zone, date_trunc('hour', pickup) AS hour, count(*) AS pickups
               FROM t GROUP BY ALL),
        -- duration and speed are only known once a trip ends, so they go in the dropoff hour
        sp AS (SELECT service, pu_zone AS zone, date_trunc('hour', dropoff) AS hour,
                      avg(minutes) AS minutes, avg(miles / (minutes / 60)) AS mph
               FROM t GROUP BY ALL),
        dr AS (SELECT service, do_zone AS zone, date_trunc('hour', dropoff) AS hour, count(*) AS dropoffs
               FROM t GROUP BY ALL),
        grid AS (SELECT s.service, z.LocationID AS zone, h.hour
                 FROM zones z,
                      generate_series(TIMESTAMP '{hist_start}', TIMESTAMP '{end}' - INTERVAL 1 HOUR,
                                      INTERVAL 1 HOUR) h(hour),
                      (SELECT unnest({SERVICES}) AS service) s)
        SELECT g.*, coalesce(pu.pickups, 0) AS pickups, coalesce(dr.dropoffs, 0) AS dropoffs, sp.minutes, sp.mph
        FROM grid g LEFT JOIN pu USING (service, zone, hour) LEFT JOIN dr USING (service, zone, hour)
                    LEFT JOIN sp USING (service, zone, hour)
    """)

    # The grid has every hour, so "N rows back" means "N hours back". Every window ends 1 PRECEDING.
    past = lambda n: f"(w ROWS BETWEEN {n} PRECEDING AND 1 PRECEDING)"
    con.execute(f"""
        CREATE OR REPLACE TABLE feats AS
        SELECT *, roll_3 - roll_24 AS trend FROM (
            SELECT service, zone, hour, pickups,
                   lag(pickups, 1) OVER w AS lag_1, lag(pickups, 2) OVER w AS lag_2,
                   lag(pickups, 3) OVER w AS lag_3, lag(pickups, 24) OVER w AS lag_24,
                   lag(pickups, 168) OVER w AS lag_168,
                   avg(pickups) OVER {past(3)} AS roll_3, avg(pickups) OVER {past(24)} AS roll_24,
                   (lag(pickups, 168) OVER w + lag(pickups, 336) OVER w
                    + lag(pickups, 504) OVER w + lag(pickups, 672) OVER w) / 4.0 AS same_hour_4wk,
                   lag(dropoffs, 1) OVER w AS dropoffs_lag_1, avg(dropoffs) OVER {past(3)} AS dropoffs_roll_3,
                   avg(minutes) OVER {past(3)} AS minutes_roll_3, avg(mph) OVER {past(3)} AS mph_roll_3
            FROM hourly
            WINDOW w AS (PARTITION BY service, zone ORDER BY hour))
    """)

    wide = ",\n".join(
        [f"max(ln(1 + f.pickups)) FILTER (WHERE f.service = '{s}') AS target_{s}" for s in SERVICES]
        + [f"max(f.pickups) FILTER (WHERE f.service = '{s}') AS pickups_{s}" for s in SERVICES]
        + [f"max(f.{c}) FILTER (WHERE f.service = '{s}') AS {c}_{s}"
           for s in SERVICES for c in FEATURES if not c.startswith("nbr")]
        + [f"max(n.{c}) FILTER (WHERE f.service = '{s}') AS {c}_{s}"
           for s in SERVICES for c in ("nbr_lag_1", "nbr_roll_3")])
    con.execute(f"""
        CREATE OR REPLACE TABLE panel AS
        WITH nb AS (SELECT f.service, x.zone, f.hour, avg(f.lag_1) AS nbr_lag_1, avg(f.roll_3) AS nbr_roll_3
                    FROM nbrs x JOIN feats f ON f.zone = x.nbr GROUP BY ALL),
        w AS (SELECT time, any_value(temperature_2m) AS temp_c, any_value(precipitation) AS precip_mm,
                     any_value(snowfall) AS snow_cm, any_value(wind_speed_10m) AS wind_kmh
              FROM weather GROUP BY time),
        p AS (SELECT f.zone, f.hour, {wide}
              FROM feats f LEFT JOIN nb n USING (service, zone, hour)
              WHERE f.hour >= TIMESTAMP '{start}' AND f.hour < TIMESTAMP '{end}'
              GROUP BY f.zone, f.hour)
        SELECT p.zone, z.Borough AS borough, z.Zone AS zone_name, p.hour,
               hour(p.hour) AS hour_of_day, isodow(p.hour) AS day_of_week, month(p.hour) AS month,
               (CAST(p.hour AS DATE) IN (SELECT CAST(day AS DATE) FROM hols))::INT AS is_holiday,
               w.temp_c AS temp_c_prev, w.precip_mm AS precip_mm_prev,
               w.snow_cm AS snow_cm_prev, w.wind_kmh AS wind_kmh_prev,
               p.* EXCLUDE (zone, hour)
        FROM p JOIN zones z ON z.LocationID = p.zone
        LEFT JOIN w ON w.time = p.hour - INTERVAL 1 HOUR      -- last observed hour, not the target hour
        ORDER BY p.hour, p.zone
    """)


def zones():
    z = pd.read_csv(RAW / "taxi_zone_lookup.csv")
    return z[z.LocationID <= 263][["LocationID", "Borough", "Zone"]]  # 264/265 = Unknown / outside NYC


def neighbors():
    g = gpd.read_file(f"zip://{RAW / 'taxi_zones.zip'}!taxi_zones/taxi_zones.shp")
    g = g[["LocationID", "geometry"]].dissolve("LocationID").reset_index()
    # intersects, not touches: shared borders in this file overlap by tiny slivers
    pairs = gpd.sjoin(g, g, predicate="intersects")[["LocationID_left", "LocationID_right"]]
    pairs.columns = ["zone", "nbr"]
    pairs = pairs[pairs.zone != pairs.nbr]
    cent = g.set_index("LocationID").centroid
    lonely = set(g.LocationID) - set(pairs.zone)  # islands, airports: use the 3 nearest zones instead
    extra = [(z, n) for z in lonely for n in cent.drop(z).distance(cent[z]).nsmallest(3).index]
    return pd.concat([pairs, pd.DataFrame(extra, columns=["zone", "nbr"])], ignore_index=True)


def weather():
    w = pd.concat([pd.read_csv(f) for f in RAW.glob("weather_*.csv")])
    w["time"] = pd.to_datetime(w["time"])
    return w.drop_duplicates("time")  # fall-back hour appears twice in local time; keep the first


def main(first, last):
    months = pd.period_range(pd.Period(first, "M") - 1, last, freq="M")
    con = duckdb.connect()
    load_raw(con, months.strftime("%Y-%m"))
    clean_trips(con)
    build_panel(con, zones(), neighbors(), weather(), hist_start=months[0].start_time,
                start=pd.Period(first, "M").start_time, end=(pd.Period(last, "M") + 1).start_time)
    no_wx = con.execute("SELECT count(*) FROM panel WHERE temp_c_prev IS NULL").fetchone()[0]
    if no_wx:  # weather is fetched last by download.py, so an interrupted download leaves it short
        sys.exit(f"{no_wx} rows have no weather: rerun download.py over the full month range")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"panel_{first}_{last}.parquet"
    con.execute(f"COPY panel TO '{out}' (FORMAT parquet)")
    print("wrote", out, con.execute("SELECT count(*) FROM panel").fetchone()[0], "rows")


if __name__ == "__main__":
    main(*sys.argv[1:3])
