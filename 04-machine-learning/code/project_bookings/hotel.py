"""The data of lesson 4.31: real bookings of two hotels in Portugal.

Source: Antonio, de Almeida and Nunes, "Hotel booking demand datasets", Data in Brief 22 (2019),
https://doi.org/10.1016/j.dib.2018.11.126, licence CC BY 4.0.

The counts of rows_at() were checked against the file on 24 December 2026.
"""
import pandas as pd

import choices as c

# When is each column known? Three answers are possible:
#   "at booking"      it has its value when the booking is made, and keeps it
#   "may change"      it can get another value later, so the file may not show what you would have seen
#   "after the end"   it is written when the booking is over
# Replace each "?" by one of them. The paper behind the link above helps with all six.
KNOWN = {
    "hotel": "at booking", "lead_time": "at booking",
    "arrival_date_year": "at booking", "arrival_date_month": "at booking",
    "arrival_date_week_number": "at booking", "arrival_date_day_of_month": "at booking",
    "stays_in_weekend_nights": "may change", "stays_in_week_nights": "may change",
    "adults": "may change", "children": "may change", "babies": "may change", "meal": "may change",
    "country": "?",
    "market_segment": "at booking", "distribution_channel": "at booking",
    "is_repeated_guest": "at booking", "previous_cancellations": "at booking",
    "previous_bookings_not_canceled": "at booking", "reserved_room_type": "at booking",
    "assigned_room_type": "?",
    "booking_changes": "?",
    "deposit_type": "?",
    "agent": "at booking", "company": "at booking",
    "days_in_waiting_list": "may change", "customer_type": "at booking", "adr": "may change",
    "required_car_parking_spaces": "?",
    "total_of_special_requests": "?",
    "reservation_status": "after the end", "reservation_status_date": "after the end",
    "is_canceled": "after the end",
}
ANSWERS = {"at booking", "may change", "after the end"}


def open_places():
    return [column for column, when in KNOWN.items() if when not in ANSWERS]


def load(path):
    """The file, one line per booking, with three dates added: made, arrival and ended."""
    # "NULL" is a value here: a booking without a travel agent has the agent NULL. So pandas must not read it as empty.
    table = pd.read_csv(path, keep_default_na=False, dtype={"children": str, "agent": str, "company": str})
    table["children"] = pd.to_numeric(table["children"], errors="coerce")
    text = (table["arrival_date_year"].astype(str) + " " + table["arrival_date_month"] + " "
            + table["arrival_date_day_of_month"].astype(str))
    table["arrival"] = pd.to_datetime(text, format="%Y %B %d")
    table["made"] = table["arrival"] - pd.to_timedelta(table["lead_time"], unit="D")
    table["ended"] = pd.to_datetime(table["reservation_status_date"])
    return table


def rows_at(table, days_before):
    """(rows, funnel). The list is made in the evening, `days_before` days before arrival.

    The file has dates without a clock. In the evening, everything with the date of that day has happened:
    a booking made on that day is on the list, and a booking cancelled on that day is not.
    """
    evening = table["arrival"] - pd.Timedelta(days=days_before)
    later = table["made"] > evening
    cancelled = (table["reservation_status"] == "Canceled") & ~later
    before, same_day = cancelled & (table["ended"] < evening), cancelled & (table["ended"] == evening)
    alive = ~(later | before | same_day)
    funnel = {"in the file": len(table), "made after the moment": -int(later.sum()),
              "cancelled before that day": -int(before.sum()), "cancelled on that day": -int(same_day.sum()),
              "rows": int(alive.sum())}
    return table[alive].sort_values("arrival", kind="stable").reset_index(drop=True), funnel


def fell_through(rows):
    """1 if the guest was expected at the moment and did not come: cancelled later, or no-show."""
    return rows["reservation_status"].isin(["Canceled", "No-Show"]).astype(int)


def label(rows, kind=None):
    kind = kind or c.LABEL
    if kind == "fell_through":
        return fell_through(rows).to_numpy()
    if kind == "no_show":
        return (rows["reservation_status"] == "No-Show").astype(int).to_numpy()
    if kind == "is_canceled":
        return rows["is_canceled"].to_numpy()
    raise SystemExit("LABEL must be is_canceled, no_show or fell_through")
