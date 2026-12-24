"""A small feature store on SQLite, lesson 10.31. The full lab has not been run yet.

Tried on toy data only: the store, the checks, and the experiment on invented orders.
The Feast code in the lesson was never run: Feast was not installed.

Run from the course folder: python code/feature_store_lab.py
"""
import json
import sqlite3
import time

import numpy as np
import pandas as pd

from as_of_join_lab import mondays, row_loss
from shop_lab import (FEATURES, customer_range, load_orders, make_rows, predict, snapshot,
                      train_model)

TABLES = """
CREATE TABLE IF NOT EXISTS history (
    customer INTEGER, event_time TEXT, known_time TEXT, features TEXT,
    PRIMARY KEY (customer, event_time, known_time));
CREATE TABLE IF NOT EXISTS latest (
    customer INTEGER PRIMARY KEY, event_time TEXT, known_time TEXT, features TEXT);
"""

# Newest event first; for a corrected event, the newest correction first.
PUBLISH = """
INSERT INTO latest
SELECT customer, event_time, known_time, features FROM (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY customer
                                 ORDER BY event_time DESC, known_time DESC) AS place
    FROM history WHERE known_time < :now)
WHERE place = 1
ON CONFLICT (customer) DO UPDATE SET
    event_time = excluded.event_time, known_time = excluded.known_time,
    features = excluded.features
WHERE (excluded.event_time, excluded.known_time) > (latest.event_time, latest.known_time)
"""

AS_OF = """
SELECT features FROM history
WHERE customer = ? AND known_time < ?
ORDER BY event_time DESC, known_time DESC LIMIT 1
"""


def text(moment):
    """One fixed format, so that text order is time order."""
    return pd.Timestamp(moment).strftime("%Y-%m-%d %H:%M:%S")


class FeatureStore:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.executescript(TABLES)

    def write(self, rows, event_time, known_time):
        """Add one batch to the history. A batch that is already there stays as it is."""
        records = rows[FEATURES].astype(float).to_dict("records")
        with self.db:
            self.db.executemany(
                "INSERT INTO history VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                [(int(customer), text(event_time), text(known_time), json.dumps(record))
                 for customer, record in zip(rows["customer"], records)])

    def publish(self, now):
        """Copy the newest known value of each customer to the online table."""
        with self.db:
            self.db.execute(PUBLISH, {"now": text(now)})

    def online(self, customer, now, max_age):
        """Return (features, status). The status is "fresh", "too old" or "missing"."""
        row = self.db.execute("SELECT event_time, features FROM latest WHERE customer = ?",
                              (int(customer),)).fetchone()
        if row is None:
            return None, "missing"
        age = pd.Timestamp(now) - pd.Timestamp(row[0])
        return json.loads(row[1]), "fresh" if age <= max_age else "too old"

    def as_of(self, customer, moment):
        """What the store knew before this moment, for a training row."""
        row = self.db.execute(AS_OF, (int(customer), text(moment))).fetchone()
        return json.loads(row[0]) if row else None


# --- Checks -----------------------------------------------------------------------------

def toy_batch(customer, spend):
    return pd.DataFrame([{"customer": customer, **{name: 0.0 for name in FEATURES},
                          "spend_90d": spend}])


def check_store():
    """Late rows, repeated writes and old values, on one customer."""
    day = lambda d, hour=0: pd.Timestamp(2026, 5, d, hour)
    store = FeatureStore()
    store.write(toy_batch(7, 100), event_time=day(4), known_time=day(4, 2))
    store.write(toy_batch(7, 60), event_time=day(5), known_time=day(5, 2))
    store.publish(day(5, 9))
    # A backfill of an older day arrives last. It must not replace the newer value.
    store.write(toy_batch(7, 999), event_time=day(3), known_time=day(5, 12))
    # The same batch again, with another value: the history must not change.
    store.write(toy_batch(7, 61), event_time=day(5), known_time=day(5, 2))
    store.publish(day(5, 13))
    limit = pd.Timedelta(hours=30)
    results = {
        "newest event wins": store.online(7, day(5, 14), limit)[0]["spend_90d"] == 60,
        "fresh at 30 hours": store.online(7, day(6, 6), limit)[1] == "fresh",
        "too old after that": store.online(7, day(6, 7), limit)[1] == "too old",
        "unknown customer": store.online(8, day(5, 14), limit) == (None, "missing"),
        "training sees the old value": store.as_of(7, day(5, 1))["spend_90d"] == 100,
        "nothing before the first batch": store.as_of(7, day(4, 1)) is None,
    }
    failed = [name for name, ok in results.items() if not ok]
    if failed:
        raise AssertionError(failed)


# --- How long does one lookup take? -----------------------------------------------------

def seconds_per_call(func, rounds):
    start = time.perf_counter()
    for _ in range(rounds):
        func()
    return (time.perf_counter() - start) / rounds


def speed(orders):
    now = pd.Timestamp("2011-05-02")
    rows = snapshot(orders, now)
    store = FeatureStore()
    store.write(rows, now, now + pd.Timedelta(hours=2))
    store.publish(now + pd.Timedelta(hours=9))
    in_memory = rows.set_index("customer")[FEATURES].to_dict("index")
    customer = int(rows["customer"].iloc[0])
    limit = pd.Timedelta(hours=30)
    print("scan all orders:", seconds_per_call(lambda: snapshot(orders, now), 5))
    print("SQLite lookup:  ", seconds_per_call(lambda: store.online(customer, now, limit), 1000))
    print("dict lookup:    ", seconds_per_call(lambda: in_memory[customer], 1000))


# --- Does the model need fresh values? --------------------------------------------------

def aged_rows(orders, rows, split, age):
    """The same customers and labels, with the features of `age` earlier."""
    old = pd.concat([snapshot(orders, day - age).assign(as_of=day) for day in mondays(split)],
                    ignore_index=True)
    return rows[["customer", "as_of", "label"]].merge(
        old, on=["customer", "as_of"], how="inner", validate="one_to_one")


def freshness(orders, ages=(1, 7)):
    train, valid = make_rows(orders, "train"), make_rows(orders, "valid")
    fresh_model = train_model(train)
    for days in ages:
        age = pd.Timedelta(days=days)
        old = aged_rows(orders, valid, "valid", age)
        fresh = old[["customer", "as_of"]].merge(valid, on=["customer", "as_of"])
        clock = old.assign(days_since_order=old["days_since_order"] + days)
        old_model = train_model(aged_rows(orders, train, "train", age))
        reference = row_loss(fresh["label"], predict(fresh_model, fresh))
        print(f"\n{days} days old, {len(old)} of {len(valid)} rows can be scored, "
              f"fresh log loss {reference.mean():.4f}")
        for name, p in {"old values": predict(fresh_model, old),
                        "old values, clock corrected": predict(fresh_model, clock),
                        "model trained on old values": predict(old_model, old)}.items():
            harm = row_loss(old["label"], p) - reference
            low, high = customer_range(old["customer"], harm)
            print(f"  {name}: {np.mean(harm):+.4f} ({low:+.4f} to {high:+.4f})")


def main():
    check_store()
    orders = load_orders()
    speed(orders)
    freshness(orders)


if __name__ == "__main__":
    main()
