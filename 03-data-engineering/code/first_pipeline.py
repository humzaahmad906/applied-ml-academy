"""Lesson 3.15: a pipeline in three steps that may run twice. Run on 24 December 2026; the lesson quotes no results.

    land      the API      ->  home/raw/orders/<day>/   files, as they came
    clean     raw files    ->  clean_orders, clean_items in home/shop.db
    publish   clean tables ->  daily_sales in home/shop.db

Lesson 3.16 imports land, clean, publish, report_rows, connect and raw_folder.
Needs only Python, shop_api.py, fetch_lab.py and shop_data.py.

    python code/first_pipeline.py             the lab, in a temporary folder
    python code/first_pipeline.py --append    the fault: INSERT without DELETE

One day, by hand. Start "python code/shop_api.py --port 8103" in another terminal first:

    python code/first_pipeline.py --day 2026-01-12 --url http://127.0.0.1:8103 --home data/shop
    (add --stop-after land, or clean, to look at the places between the steps)
"""
import argparse
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from fetch_lab import fetch_orders, read_orders, split_order
from shop_api import order_documents, serve
from shop_data import TINY

SCHEMA = """
CREATE TABLE IF NOT EXISTS clean_orders (
    order_id    INTEGER PRIMARY KEY,
    day         TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('paid', 'unpaid', 'cancelled')),
    customer_id INTEGER,                                  -- NULL: a guest
    city        TEXT);                                    -- NULL: we do not know
CREATE TABLE IF NOT EXISTS clean_items (
    order_id         INTEGER NOT NULL,
    line_no          INTEGER NOT NULL,
    day              TEXT NOT NULL,
    product          TEXT NOT NULL,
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
"""

REPORT = """
SELECT o.day, coalesce(o.city, 'unknown') AS city,
       count(DISTINCT o.order_id) AS orders,
       sum(i.qty * i.unit_price_pence) AS sales_pence
FROM clean_orders AS o JOIN clean_items AS i ON i.order_id = o.order_id
WHERE o.day = ? AND o.status = 'paid'
GROUP BY o.day, coalesce(o.city, 'unknown')
ORDER BY city
"""

STOPS = ["land", "clean: delete", "clean", "publish: delete", "publish"]


class Stopped(Exception):
    """The lab stopped the program here on purpose."""


def keep_going(place):
    """The normal hook: do nothing."""


# ---------- 1. The places ----------
def raw_folder(day, home):
    date.fromisoformat(day)                               # an error if this is not a day
    return Path(home) / "raw" / "orders" / day


@contextmanager
def connect(home):
    """The database of the pipeline, with its tables. Closed at the end of the block."""
    Path(home).mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(Path(home) / "shop.db", isolation_level=None)
    try:
        db.executescript(SCHEMA)
        yield db
    finally:
        db.close()


@contextmanager
def transaction(db):
    """Everything in the block counts, or nothing does (lesson 3.6)."""
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise


# ---------- 2. The three steps ----------
def land(day, base_url, home):
    """Save the answers of the API for this day, as they came. Return the manifest."""
    return fetch_orders(base_url, raw_folder(day, home), day)


def clean(day, home, after=keep_going):
    """Raw files of one day become rows with types and rules."""
    orders, items = [], []
    for document in read_orders(raw_folder(day, home)):   # Incomplete, if a file is missing
        order, lines = split_order(document)
        if order["ordered_on"] != day:
            raise ValueError(f"order {order['order_id']} is of {order['ordered_on']}, not {day}")
        if not lines:
            raise ValueError(f"order {order['order_id']} has no items")
        order["city"] = (order["city"] or "").strip() or None
        orders.append(order)
        items += [{**line, "day": day} for line in lines]
    with connect(home) as db, transaction(db):
        db.execute("DELETE FROM clean_items WHERE day = ?", (day,))
        db.execute("DELETE FROM clean_orders WHERE day = ?", (day,))
        after("clean: delete")
        db.executemany("INSERT INTO clean_orders (order_id, day, status, customer_id, city) "
                       "VALUES (:order_id, :ordered_on, :status, :customer_id, :city)", orders)
        db.executemany("INSERT INTO clean_items "
                       "(order_id, line_no, day, product, qty, unit_price_pence) VALUES "
                       "(:order_id, :line_no, :day, :product, :qty, :unit_price_pence)", items)


def report_rows(day, home):
    """What the report should say about this day: (day, city, orders, sales_pence)."""
    with connect(home) as db:
        return db.execute(REPORT, (day,)).fetchall()


def publish(day, home, after=keep_going):
    """Replace the rows of this day in the report."""
    rows = report_rows(day, home)
    with connect(home) as db, transaction(db):
        db.execute("DELETE FROM daily_sales WHERE day = ?", (day,))
        after("publish: delete")
        db.executemany("INSERT INTO daily_sales (day, city, orders, sales_pence) "
                       "VALUES (?, ?, ?, ?)", rows)


def run_day(day, base_url, home, stop_after=None):
    """All three steps for one day. stop_after is for the lab: one of STOPS."""
    if stop_after is not None and stop_after not in STOPS:
        raise ValueError(f"stop_after must be one of {STOPS}")

    def after(place):
        if place == stop_after:
            raise Stopped(place)

    land(day, base_url, home)
    after("land")
    clean(day, home, after)
    after("clean")
    publish(day, home, after)
    after("publish")


def sales(home):
    """The report as {(day, city): pence}."""
    with connect(home) as db:
        return {(day, city): pence for day, city, pence in
                db.execute("SELECT day, city, sales_pence FROM daily_sales ORDER BY day, city")}


# ---------- 3. The fault ----------
def publish_by_append(day, home):
    """INSERT alone, into a table without a key. Do not copy this."""
    rows = report_rows(day, home)
    with connect(home) as db:
        db.execute("CREATE TABLE IF NOT EXISTS sales_append "
                   "(day TEXT, city TEXT, orders INTEGER, sales_pence INTEGER)")
        with transaction(db):
            db.executemany("INSERT INTO sales_append VALUES (?, ?, ?, ?)", rows)


def appended_total(home, day=None):
    with connect(home) as db:
        return db.execute("SELECT coalesce(sum(sales_pence), 0) FROM sales_append "
                          "WHERE ? IS NULL OR day = ?", (day, day)).fetchone()[0]


# ---------- 4. Checks and lab ----------
DAYS = ["2026-01-05", "2026-01-07", "2026-01-09", "2026-01-12"]
BY_HAND = {("2026-01-05", "London"): 2900, ("2026-01-07", "Leeds"): 2500,
           ("2026-01-07", "London"): 800, ("2026-01-12", "London"): 3000,
           ("2026-01-12", "unknown"): 2400}


def check_by_hand():
    assert 3000 + 2400 == 5400 and 2 * 5400 == 10800
    assert sum(BY_HAND.values()) == 11600 and 2 * 11600 == 23200
    assert 11600 + 5400 == 17000


def places(day, home):
    """How much of this day is in each place: raw files, clean orders, pence in the report."""
    files = len(list(raw_folder(day, home).glob("*.json")))
    with connect(home) as db:
        orders = db.execute("SELECT count(*) FROM clean_orders WHERE day = ?", (day,)).fetchone()[0]
    return files, orders, sum(p for (d, _), p in sales(home).items() if d == day)


def lab(home):
    with serve(order_documents(TINY)) as base_url:
        print("1. Four days, once and then again")
        for name in ["first run", "second run"]:
            for day in DAYS:
                run_day(day, base_url, home / "a")
            report = sales(home / "a")
            print(f"   {name}: {sum(report.values())} pence, "
                  f"equal to the table by hand: {report == BY_HAND}")
            assert report == BY_HAND

        print("2. Stop 12 January at each place, on an empty home, then run it again")
        for number, stop in enumerate(STOPS):
            here = home / f"b{number}"
            try:
                run_day("2026-01-12", base_url, here, stop_after=stop)
            except Stopped:
                pass
            files, orders, pence = places("2026-01-12", here)
            run_day("2026-01-12", base_url, here)
            again = sum(sales(here).values())
            print(f"   {stop:16} raw files {files}, clean orders {orders}, "
                  f"report {pence:4}; after a new run {again}")
            assert again == 5400

        print("3. The same stops, when the report of the day is already there")
        for stop in STOPS:
            try:
                run_day("2026-01-12", base_url, home / "a", stop_after=stop)
            except Stopped:
                pass
            print(f"   {stop:16} the reader sees {sum(sales(home / 'a').values())} pence")
            assert sales(home / "a") == BY_HAND


def lab_append(home):
    with serve(order_documents(TINY)) as base_url:
        for day in DAYS:
            land(day, base_url, home)
            clean(day, home)
            publish_by_append(day, home)
        print(f"every day once:      {appended_total(home)} pence")
        assert appended_total(home) == 11600
        publish_by_append("2026-01-12", home)
        print(f"12 January again:    {appended_total(home)} pence, "
              f"of which 12 January {appended_total(home, '2026-01-12')}")
        assert appended_total(home) == 17000
        assert appended_total(home, "2026-01-12") == 10800


def one_day(day, base_url, home, stop_after):
    """Run one day against a server that is already running, and show the three places."""
    try:
        run_day(day, base_url, home, stop_after)
        print(f"{day}: finished")
    except Stopped as place:
        print(f"{day}: stopped after {place}")
    files, orders, _ = places(day, home)
    print(f"raw:    {files} files in {raw_folder(day, home)}")
    print(f"clean:  {orders} orders in {Path(home) / 'shop.db'}")
    print("report:", {city: pence for (d, city), pence in sales(home).items() if d == day})


def main():
    parser = argparse.ArgumentParser(description="The first pipeline of lesson 3.15.")
    parser.add_argument("--append", action="store_true", help="show the fault of INSERT alone")
    parser.add_argument("--day", help="run one day, for example 2026-01-12")
    parser.add_argument("--url", default="http://127.0.0.1:8103", help="address of the API")
    parser.add_argument("--home", default="data/shop", help="folder for all results")
    parser.add_argument("--stop-after", choices=STOPS)
    options = parser.parse_args()
    check_by_hand()
    if options.day:
        one_day(options.day, options.url, options.home, options.stop_after)
        return
    with tempfile.TemporaryDirectory() as folder:
        (lab_append if options.append else lab)(Path(folder))


if __name__ == "__main__":
    main()
