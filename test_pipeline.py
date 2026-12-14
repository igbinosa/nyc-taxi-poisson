"""Tiny hand-built trips where the right answer is known. Run: pytest"""
import duckdb
import pandas as pd

from build_dataset import build_panel, clean_trips

T0 = pd.Timestamp("2023-01-03")  # a plain Tuesday
HIST = T0 - pd.Timedelta(days=30)


def trip(zone, minute, service="yellow", minutes=10, miles=2.0, src_month="2023-01", do_zone=None, day=T0):
    pickup = day + pd.Timedelta(minutes=minute)
    return dict(service=service, src_month=src_month, pickup=pickup,
                dropoff=pickup + pd.Timedelta(minutes=minutes), pu_zone=zone,
                do_zone=do_zone or zone, miles=miles)


def run(trips, day=T0):
    hist = day - pd.Timedelta(days=30)
    con = duckdb.connect()
    con.register("df", pd.DataFrame(trips))
    con.execute("CREATE TABLE raw_trips AS SELECT * FROM df")
    clean_trips(con)
    hours = pd.date_range(hist, day + pd.Timedelta(days=1), freq="h")
    weather = pd.DataFrame({"time": hours, "temperature_2m": range(len(hours)),
                            "precipitation": 0.0, "snowfall": 0.0, "wind_speed_10m": 0.0})
    build_panel(con,
                zones=pd.DataFrame({"LocationID": [1, 2], "Borough": ["Manhattan", "Queens"], "Zone": ["A", "B"]}),
                nbrs=pd.DataFrame({"zone": [1, 2], "nbr": [2, 1]}),
                weather=weather, hist_start=hist, start=day, end=day + pd.Timedelta(days=1))
    return con.execute("SELECT * FROM panel").df().set_index(["zone", "hour"])


def at(panel, zone, h):
    return panel.loc[(zone, T0 + pd.Timedelta(hours=h))]


def test_hours_without_trips_are_zero_rows():
    p = run([trip(1, 10), trip(1, 20, service="fhvhv")])
    assert len(p) == 2 * 24
    assert at(p, 2, 0)["pickups_yellow"] == 0
    assert at(p, 1, 5)["pickups_total"] == 0
    assert at(p, 1, 0)["pickups_total"] == 2  # total = yellow + fhvhv


def test_features_use_only_earlier_hours():
    p = run([trip(1, m) for m in (5, 10, 15)] + [trip(1, 70), trip(1, 80)])  # 3 trips at hour 0, 2 at hour 1
    r = at(p, 1, 1)
    assert r["pickups_yellow"] == 2
    assert r["lag_1_yellow"] == 3
    assert r["roll_3_yellow"] == 1.0  # (0 + 0 + 3) / 3: the current hour is excluded
    assert at(p, 1, 0)["lag_1_yellow"] == 0


def test_cleaning_drops_bad_trips():
    p = run([trip(1, 10),
             trip(1, 11, src_month="2023-02"),   # stray date: file month disagrees
             trip(1, 12, minutes=-5),            # dropoff before pickup
             trip(1, 13, minutes=200),           # over 3 hours
             trip(1, 14, miles=0)])              # zero distance
    assert at(p, 1, 0)["pickups_yellow"] == 1


def test_neighbor_demand_comes_from_neighbors():
    p = run([trip(2, m) for m in (1, 2, 3, 4)])  # 4 trips in zone 2 at hour 0
    assert at(p, 1, 1)["nbr_lag_1_yellow"] == 4
    assert at(p, 2, 1)["nbr_lag_1_yellow"] == 0


def test_dropoffs_count_in_the_destination_zone():
    p = run([trip(1, 10, do_zone=2)])
    assert at(p, 2, 1)["dropoffs_lag_1_yellow"] == 1
    assert at(p, 1, 1)["dropoffs_lag_1_yellow"] == 0


def test_weather_is_the_previous_hour():
    p = run([trip(1, 10)])
    hours_since_hist = int((T0 - HIST) / pd.Timedelta(hours=1))
    assert at(p, 1, 5)["temp_c_prev"] == hours_since_hist + 4  # weather value = its hour index


def test_holiday_flag():
    assert at(run([trip(1, 10)]), 1, 0)["is_holiday"] == 0  # Jan 3 2023 is an ordinary day
    mlk = pd.Timestamp("2023-01-16")
    p = run([trip(1, 10, day=mlk)], day=mlk)
    assert p.loc[(1, mlk), "is_holiday"] == 1


def test_trip_time_and_speed_count_only_finished_trips():
    p = run([trip(1, 50, minutes=100)])  # starts 0:50, ends 2:30
    assert pd.isna(at(p, 1, 2)["minutes_roll_3_yellow"])  # still on the road when hour 2 begins
    assert at(p, 1, 3)["minutes_roll_3_yellow"] == 100
    assert at(p, 1, 3)["mph_roll_3_yellow"] == 1.2  # 2 miles in 100 minutes
