"""The as-of join of lesson 10.13. The full lab has not been run yet.

Tried on toy data only: the example, the plain Python, pandas and SQLite joins, and the
experiment on invented orders. DuckDB was not installed, so duckdb_join was never run.

Run from the course folder: python code/as_of_join_lab.py
"""
import sqlite3
from bisect import bisect_left
from collections import defaultdict

import numpy as np
import pandas as pd

from shop_lab import (SPLITS, customer_range, load_orders, log_loss, make_rows, predict,
                      snapshot, train_model)

DELAY = pd.Timedelta(days=3)               # invented: the data set has no known time
BUILD_DAY = pd.Timestamp("2011-07-04")     # the day we pretend to build the training table


# --- The example worked by hand in the lesson -------------------------------------------

def example():
    day = lambda d: pd.Timestamp(2026, 5, d)
    history = pd.DataFrame({
        "customer": [7, 7], "event_time": [day(1), day(6)],
        "known_time": [day(1), day(9)], "value": [100.0, 60.0]})
    snapshots = pd.DataFrame({"customer": [7, 7, 7], "as_of": [day(4), day(8), day(10)]})
    return snapshots, history


# --- The join, four times ---------------------------------------------------------------

def drop_overtaken(history):
    """Remove each row that was already out of date on the day it arrived."""
    history = history.sort_values(["known_time", "event_time"], ignore_index=True)
    newest_so_far = history.groupby("customer")["event_time"].cummax()
    return history[history["event_time"] >= newest_so_far].reset_index(drop=True)


def python_join(snapshots, history):
    """For each snapshot, the newest value among those known before it."""
    times, values = defaultdict(list), defaultdict(list)
    for row in drop_overtaken(history).itertuples():
        times[row.customer].append(row.known_time)
        values[row.customer].append(row.value)
    found = []
    for row in snapshots.itertuples():
        i = bisect_left(times[row.customer], row.as_of)      # how many arrived before as_of
        found.append(values[row.customer][i - 1] if i > 0 else None)
    return found


def pandas_join(snapshots, history, clock="known_time"):
    """The same with merge_asof. clock="event_time" gives the leaking version."""
    if clock == "known_time":
        history = drop_overtaken(history)
    # merge_asof refuses columns of different types, also dates in different units.
    types = {"customer": "int64", clock: "datetime64[us]"}
    right = history.sort_values([clock, "known_time"], kind="stable").astype(types)
    left = snapshots.reset_index(names="row").sort_values("as_of").astype(
        {"customer": "int64", "as_of": "datetime64[us]"})
    joined = pd.merge_asof(left, right, left_on="as_of", right_on=clock, by="customer",
                           allow_exact_matches=False)
    return joined.sort_values("row").drop(columns="row").reset_index(drop=True)


PLAIN_SQL = """
WITH ranked AS (
    SELECT s.row_id, h.value,
           ROW_NUMBER() OVER (PARTITION BY s.row_id
                              ORDER BY h.event_time DESC, h.known_time DESC) AS place
    FROM snapshots s
    LEFT JOIN history h
      ON h.customer = s.customer AND h.known_time < s.as_of
)
SELECT value FROM ranked WHERE place = 1 ORDER BY row_id
"""


def sqlite_join(snapshots, history):
    with sqlite3.connect(":memory:") as db:
        # ISO text sorts in time order, and SQLite has no date type.
        snapshots.assign(as_of=snapshots["as_of"].astype(str)).to_sql(
            "snapshots", db, index_label="row_id")
        history.assign(event_time=history["event_time"].astype(str),
                       known_time=history["known_time"].astype(str)).to_sql("history", db)
        return [value for (value,) in db.execute(PLAIN_SQL)]


def duckdb_join(snapshots, history):
    """Needs `uv pip install duckdb`. Never run by the author."""
    import duckdb
    db = duckdb.connect()
    db.register("snapshots", snapshots.reset_index(names="row_id"))
    db.register("clean_history", drop_overtaken(history))
    return [value for (value,) in db.execute("""
        SELECT h.value
        FROM snapshots s
        ASOF LEFT JOIN clean_history h
          ON h.customer = s.customer AND s.as_of > h.known_time
        ORDER BY s.row_id""").fetchall()]


def random_case(rng, customers=5, events=40, snapshots=60):
    """A messy history: long delays, so many rows arrive in the wrong order."""
    start = pd.Timestamp("2026-01-01")
    event = start + pd.to_timedelta(rng.permutation(events * 5)[:events], unit="h")
    delay = pd.to_timedelta(rng.permutation(events * 5)[:events], unit="h")
    history = pd.DataFrame({
        "customer": rng.integers(customers, size=events), "event_time": event,
        "known_time": event + delay, "value": np.arange(events, dtype=float)})
    asked = pd.DataFrame({
        "customer": rng.integers(customers, size=snapshots),
        "as_of": start + pd.to_timedelta(rng.integers(0, 400, size=snapshots), unit="h")})
    return asked, history


def check_joins(rounds=50, seed=0):
    """Stop if the versions disagree on random histories."""
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        asked, history = random_case(rng)
        plain = pd.Series(python_join(asked, history), dtype=float)
        in_pandas = pandas_join(asked, history)["value"].astype(float)
        in_sql = pd.Series(sqlite_join(asked, history), dtype=float)
        if not (plain.equals(in_pandas.rename(None)) and plain.equals(in_sql)):
            raise AssertionError("the joins disagree")


# --- The experiment on the shop ---------------------------------------------------------

def known_snapshot(orders, as_of, delay=DELAY):
    """The snapshot as a system would have made it that arrives `delay` late."""
    return snapshot(orders[orders["time"] + delay < as_of], as_of)


def mondays(split):
    first, last = SPLITS[split]
    return pd.date_range(first, last, freq="7D")


def known_rows(orders, split, delay=DELAY):
    """Rows of a split with features by known time, and labels from the full data."""
    rows = pd.concat([known_snapshot(orders, day, delay) for day in mondays(split)],
                     ignore_index=True)
    labels = make_rows(orders, split)[["customer", "as_of", "label"]]
    return rows.merge(labels, on=["customer", "as_of"], how="left", validate="one_to_one")


def order_history(orders, delay=DELAY):
    """One row per order: the value is the time of the order itself."""
    buys = orders[orders["customer"].notna() & ~orders["cancelled"]]
    times = buys.groupby(["customer", "invoice"], as_index=False)["time"].min()
    return pd.DataFrame({"customer": times["customer"], "event_time": times["time"],
                         "known_time": times["time"] + delay, "value": times["time"]})


def with_join(rows, history, how):
    """Replace days_since_order. how is "latest", "event_time" or "known_time"."""
    if how == "latest":
        last = history[history["known_time"] < BUILD_DAY].groupby("customer")["value"].max()
        found = rows["customer"].map(last)
    else:
        found = pandas_join(rows[["customer", "as_of"]], history, clock=how)["value"]
    days = (rows["as_of"].to_numpy() - found.to_numpy()) / np.timedelta64(1, "D")
    return rows.assign(days_since_order=np.floor(days.astype(float)))


def row_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.where(np.asarray(y) == 1, np.log(p), np.log(1 - p))


def experiment(orders):
    history = order_history(orders)
    train, valid = known_rows(orders, "train"), known_rows(orders, "valid")
    live = with_join(valid, history, "known_time")           # what the system really has
    table, losses = [], {}
    for how in ("latest", "event_time", "known_time"):
        model = train_model(with_join(train, history, how))
        p_live = predict(model, live)
        losses[how] = row_loss(valid["label"], p_live)
        table.append({
            "training join": how,
            "score in the notebook": log_loss(
                valid["label"], predict(model, with_join(valid, history, how))),
            "score in use": log_loss(valid["label"], p_live)})
    print(pd.DataFrame(table).to_string(index=False))
    for how in ("latest", "event_time"):
        low, high = customer_range(valid["customer"], losses[how] - losses["known_time"])
        print(f"{how} minus known_time, in use: {low:+.4f} to {high:+.4f}")


def main():
    snapshots, history = example()
    print("event time:", pandas_join(snapshots, history, "event_time")["value"].tolist())
    print("known time:", python_join(snapshots, history))
    check_joins()
    experiment(load_orders())


if __name__ == "__main__":
    main()
