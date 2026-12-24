"""Dates and time series for lesson 3.11. Run at full size on 23 December 2026; the lesson quotes no results.

Compares UTC days with London days, builds a rolling sum with two pointers, and
separates empty days from unknown ones. Run from the code folder: python dates_lab.py
"""
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from shop_data import make_shop

SHOP_ZONE = "Europe/London"


# ---------- 1. Parsing and zones ----------
def parse_dates(text):
    """Read ISO dates and day-first dates, each with its own strict pattern."""
    iso = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    day_first = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    parsed = iso.fillna(day_first)
    return parsed, text[parsed.isna() & text.notna()]


def hours_in_day(day, zone=SHOP_ZONE):
    """Real hours between one local midnight and the next."""
    tz = ZoneInfo(zone)
    after = day + timedelta(days=1)
    start = datetime(day.year, day.month, day.day, tzinfo=tz).astimezone(timezone.utc)
    end = datetime(after.year, after.month, after.day, tzinfo=tz).astimezone(timezone.utc)
    return (end - start).total_seconds() / 3600


def local_day(stamps, zone=SHOP_ZONE):
    """The calendar day on a local clock, for UTC stamps."""
    return stamps.dt.tz_convert(zone).dt.tz_localize(None).dt.normalize()


# ---------- 2. A rolling sum with two pointers ----------
def rolling_sum(times, values, window, include_now=False):
    """Sum over a stretch of time for every row. The times must be sorted.

    include_now=False sums start <= time < now, where start is now - window.
    include_now=True sums start < time <= now, with every row that shares the time.
    """
    totals, total, first, following = [], 0, 0, 0
    for now in times:
        start = now - window
        while following < len(times) and (
                times[following] < now or (include_now and times[following] == now)):
            total += values[following]
            following += 1
        while first < following and (
                times[first] < start or (include_now and times[first] == start)):
            total -= values[first]
            first += 1
        totals.append(total)
    return totals


def slow_rolling_sum(times, values, window):
    """The same as include_now=False, by looking at every row every time."""
    return [sum(v for t, v in zip(times, values, strict=True) if now - window <= t < now)
            for now in times]


# ---------- 3. A calendar with every day in it ----------
def daily_totals(days, values, start, end, loaded=None):
    """One row per day from start to end. No orders is 0, a day that was not loaded is missing."""
    calendar = pd.date_range(start, end, freq="D")
    daily = values.groupby(days).sum().reindex(calendar, fill_value=0)
    if loaded is not None:
        daily = daily.where(daily.index.isin(loaded))
    return daily


# ---------- 4. The lab ----------
def load_paid(shop):
    items = pd.DataFrame(shop["order_items"])
    totals = (items["qty"] * items["unit_price_pence"]).groupby(items["order_id"]).sum()
    orders = pd.DataFrame(shop["orders"])
    orders["at"] = pd.to_datetime(orders["ordered_at"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)
    orders["value_pence"] = orders["order_id"].map(totals)
    return orders[orders["status"] == "paid"].sort_values(["at", "order_id"])


def zone_report(paid):
    utc_day = local_day(paid["at"], "UTC")
    shop_day = local_day(paid["at"])
    moved = utc_day != shop_day
    new_month = utc_day.dt.month != shop_day.dt.month
    print("orders on another day:", int(moved.sum()), "in another month:", int(new_month.sum()))
    months = pd.DataFrame({
        "utc": paid["value_pence"].groupby(utc_day.dt.month).sum(),
        "london": paid["value_pence"].groupby(shop_day.dt.month).sum(),
    })
    print(months.assign(difference=months["london"] - months["utc"]))
    print("same yearly total:", months["utc"].sum() == months["london"].sum())
    return shop_day


def average_report(daily):
    """Three readings of 'the average of the last 7 days'."""
    selling = daily[daily > 0]
    readings = pd.DataFrame({
        "7 calendar days": daily.rolling(7).mean(),
        "7 days with orders": selling.rolling(7).mean(),
        "rows inside 7 days": selling.rolling("7D").mean(),
    })
    print(readings.dropna().tail(10).round(0))


def outage_report(shop_day, paid):
    days = pd.date_range("2026-01-01", "2026-12-31", freq="D")
    lost = pd.date_range("2026-06-10", "2026-06-12", freq="D")
    arrived = ~shop_day.isin(lost)
    args = (shop_day[arrived], paid["value_pence"][arrived], days[0], days[-1])
    as_zero = daily_totals(*args)
    as_unknown = daily_totals(*args, loaded=days.difference(lost))
    print("June average, lost days as zero:", as_zero.loc["2026-06"].mean())
    print("June average, lost days unknown:", as_unknown.loc["2026-06"].mean())


def spend_before(paid, window="30D"):
    """What each known customer spent in the window before each order."""
    known = paid.dropna(subset=["customer_id"]).sort_values(["customer_id", "at"])
    rolled = known.groupby("customer_id").rolling(window, on="at", closed="left")
    before = rolled["value_pence"].sum().fillna(0).to_numpy()
    ours = []
    for _, rows in known.groupby("customer_id"):
        ours += rolling_sum(list(rows["at"]), list(rows["value_pence"]), pd.Timedelta(window))
    return known.assign(before=before, ours=ours)


def main():
    paid = load_paid(make_shop())

    print("Days in 2026 that do not have 24 hours")
    year = [date(2026, 1, 1) + timedelta(days=n) for n in range(365)]
    print([(day.isoformat(), hours_in_day(day)) for day in year if hours_in_day(day) != 24])

    print("\nUTC days against London days")
    shop_day = zone_report(paid)

    print("\nThree averages")
    # A shop with one product group sells on fewer days, so take every twentieth order.
    thin = paid.iloc[::20]
    average_report(daily_totals(shop_day[thin.index], thin["value_pence"],
                                "2026-01-01", "2026-12-31"))

    print("\nThree days that never arrived")
    outage_report(shop_day, paid)

    print("\nRolling sums")
    times = list(paid["at"])[:500]
    values = [int(v) for v in paid["value_pence"]][:500]
    week = pd.Timedelta("7D")
    print("fast equals slow:",
          rolling_sum(times, values, week) == slow_rolling_sum(times, values, week))
    features = spend_before(paid)
    print("equals pandas:", np.array_equal(features["before"], features["ours"]))
    first = features["before"] == 0
    print("orders with nothing in the 30 days before:", int(first.sum()), "of", len(features))
    leaked = features["before"] + features["value_pence"]
    print("average spend before, honest and with this order:",
          features["before"].mean(), leaked.mean())


if __name__ == "__main__":
    main()
