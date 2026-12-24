"""Your own checks for the final project, section 11. Tried on 24 December 2026.

incident.py calls check(day, work) after each night's run. It returns a list of
short alarm texts. An empty list means that nobody is called.

Rules of the game:
- At most five rules, and at most two alarms in all on the calm days.
- Read only what the pipeline wrote, in work/derived/. Not the source.
- Write them before you plant a fault, and do not change them while you search.

What the pipeline writes (the names of the columns are in shop_pipeline.py):
- warehouse.db        tables dim_customer, fct_orders, fct_scans
- board.json          [kind, hour, count], as the live board showed it
- comparison.json     the hours in which board and warehouse differ
- order_rows.json     one row per order, for a model
- rejected/<day>.json the scans that were set aside on that day
"""
import sqlite3
from contextlib import closing
from statistics import median


def delivered_as_usual(day, db):
    """Example rule: delivered scans that arrived today, against the days before."""
    counts = dict(db.execute(
        "SELECT substr(arrival_time, 1, 10), COUNT(*) FROM fct_scans "
        "WHERE kind = 'delivered' GROUP BY 1"))
    before = [n for d, n in sorted(counts.items()) if d < day][-14:]
    if len(before) < 7:
        return []                     # too few days to know what is usual
    usual, today = median(before), counts.get(day, 0)
    if 0.5 * usual <= today <= 1.5 * usual:
        return []
    return [f"fct_scans: {today} delivered scans arrived, usually {usual:g}"]


def check(day, work):
    """All alarms for one day. This example alone is not enough: add your own rules."""
    with closing(sqlite3.connect(work / "derived" / "warehouse.db")) as db:
        return delivered_as_usual(day, db)
