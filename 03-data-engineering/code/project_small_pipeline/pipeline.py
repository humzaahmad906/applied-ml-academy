"""Project 2 (lesson 3.17): your small daily pipeline. This is the START, not a finished program.

Seven steps are missing. Each one stops with NotImplementedError until you write it.
Work from top to bottom, and after each step run, from the folder 03-data-engineering/:

    python code/project_small_pipeline/check.py

It tells you which step is next, and what is not right yet. "home" is the folder for
all your results, and "drop" is the folder where the payments files arrive.
"""
import csv
import io
import logging
import sqlite3
import sys
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the lesson files live one folder up

# Parts that you know. You may use all of them. Some you will need only in a later step.
from daily_run import AlreadyRunning, day_before, days_to_run, one_at_a_time, read_status, write_status  # noqa: E402, F401
from fetch_lab import Incomplete, fetch_orders, read_drop, read_orders, split_order, write_safely  # noqa: E402, F401
from first_pipeline import raw_folder, transaction  # noqa: E402, F401
from shop_data import CITIES  # noqa: E402, F401

log = logging.getLogger("pipeline")
FIRST_DAY = "2026-06-01"
GOOD, FAILED, BUSY = 0, 1, 3

# The table clean_payments is missing. You add it in step 3.
SCHEMA = """
CREATE TABLE IF NOT EXISTS clean_orders (
    order_id      INTEGER PRIMARY KEY,
    day           TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('paid', 'unpaid', 'cancelled')),
    city          TEXT,                                   -- one of CITIES, or NULL
    city_as_sent  TEXT);                                  -- exactly what the API said
CREATE TABLE IF NOT EXISTS clean_items (
    order_id         INTEGER NOT NULL,
    line_no          INTEGER NOT NULL,
    day              TEXT NOT NULL,
    qty              INTEGER NOT NULL CHECK (typeof(qty) = 'integer' AND qty > 0),
    unit_price_pence INTEGER NOT NULL
        CHECK (typeof(unit_price_pence) = 'integer' AND unit_price_pence >= 0),
    PRIMARY KEY (order_id, line_no));
CREATE TABLE IF NOT EXISTS daily_sales (
    day         TEXT NOT NULL,
    city        TEXT NOT NULL,
    orders      INTEGER NOT NULL,
    sales_pence INTEGER NOT NULL,
    PRIMARY KEY (day, city));
CREATE TABLE IF NOT EXISTS unpaid (
    order_id  INTEGER PRIMARY KEY,
    owed_pence INTEGER NOT NULL CHECK (owed_pence > 0));
"""


@contextmanager
def connect(home):
    """The database report.db with its tables. Finished for you. Use: with connect(home) as db:"""
    Path(home).mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(Path(home) / "report.db", isolation_level=None)
    try:
        db.executescript(SCHEMA)
        yield db
    finally:
        db.close()


# ---------- Step 1 ----------
def land_orders(day, base_url, home):
    """Save all pages of this day's orders in home/raw/orders/<day>/, with a manifest."""
    raise NotImplementedError("step 1")


# ---------- Step 2 ----------
def land_payments(day, drop, home):
    """Copy every file drop/payments-<day>*.csv, and its manifest, to home/raw/payments/<day>/.

    Raise Incomplete if there is no file, or if one is not what its manifest says.
    """
    raise NotImplementedError("step 2")


# ---------- Step 3 ----------
def tidy_city(text):
    """The city as it stands in CITIES, or None if we do not know it."""
    raise NotImplementedError("step 3")


def clean(day, home):
    """Raw files of one day -> clean_orders, clean_items and clean_payments."""
    raise NotImplementedError("step 3")


# ---------- Step 4 ----------
def publish(day, home):
    """Clean tables -> daily_sales (this day), unpaid (all of it) and home/review.csv (all of it)."""
    raise NotImplementedError("step 4")


# ---------- Step 5 ----------
def load_day(day, base_url, drop, home):
    """The steps 1 to 4 for one day, in the right order. It may run twice."""
    raise NotImplementedError("step 5")


# ---------- Step 6 ----------
def run_morning(today, base_url, drop, home):
    """Load every day that is due, oldest first. Return GOOD, FAILED or BUSY."""
    raise NotImplementedError("step 6")


# ---------- Step 7 ----------
def is_late(home, now):
    """True if a day is missing that should be there at this time. now is a datetime."""
    raise NotImplementedError("step 7")


def write_page(home, last_good):
    """home/page.txt for the owner. Call it in run_morning, before the status is written."""
    raise NotImplementedError("step 7")


# ---------- The command line. Finished for you: use it in your runbook ----------
def main(arguments):
    """run <today> <address of the API> <drop> <home>     or:  late <home> <now>"""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(arguments) == 5 and arguments[0] == "run":
        today, base_url, drop, home = arguments[1:]
        return run_morning(today, base_url, Path(drop), Path(home))
    if len(arguments) == 3 and arguments[0] == "late":
        late = is_late(Path(arguments[1]), datetime.fromisoformat(arguments[2]))
        print("LATE" if late else "on time")
        return 1 if late else 0
    print(main.__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
