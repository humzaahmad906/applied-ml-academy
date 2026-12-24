"""The skew check of lesson 10.14. The full lab has not been run yet.

Tried on toy data only: the hand examples, the checks, and the experiment on invented orders.

Run from the course folder: python code/skew_lab.py
"""
import math
import sqlite3

import numpy as np
import pandas as pd

from as_of_join_lab import known_snapshot, mondays, row_loss
from shop_lab import (FEATURES, customer_range, load_orders, make_rows, predict, snapshot,
                      train_model)

KEYS = ["customer", "as_of"]


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


# --- A second implementation, with an honest mistake ------------------------------------

SERVICE_SQL = """
SELECT customer, SUM(quantity * price) AS spend_90d
FROM lines
WHERE time >= :start AND time < :as_of
  AND customer IS NOT NULL
  AND quantity > 0
GROUP BY customer
"""


def sql_service(orders, as_of):
    """The service's features: spend comes from SQL, the rest from the shared function."""
    start = as_of - pd.Timedelta(days=90)
    near = orders[(orders["time"] >= start) & (orders["time"] < as_of)]
    lines = near[["customer", "time", "quantity", "price"]].copy()
    lines["time"] = lines["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(":memory:") as db:
        lines.to_sql("lines", db, index=False)
        found = pd.read_sql(SERVICE_SQL, db, params={
            "start": start.strftime("%Y-%m-%d %H:%M:%S"),
            "as_of": as_of.strftime("%Y-%m-%d %H:%M:%S")})
    spend = found.set_index("customer")["spend_90d"]
    rows = snapshot(orders, as_of)
    return rows.assign(spend_90d=rows["customer"].astype("int64").map(spend))


def stale_service(orders, as_of, age=pd.Timedelta(days=7)):
    """Features from an old table. A customer who is not in it gets zeros."""
    old = snapshot(orders, as_of - age).drop(columns="as_of")
    asked = snapshot(orders, as_of)[KEYS]
    return asked.merge(old, on="customer", how="left").fillna({name: 0 for name in FEATURES})


SERVICES = {
    "same function": snapshot,
    "SQL copy": sql_service,
    "last week's table, zeros if missing": stale_service,
    "orders arrive 3 days late": known_snapshot,
}


# --- The check --------------------------------------------------------------------------

def differs(served, again, rel_tol=1e-6, abs_tol=1e-6):
    """True where two numbers are not equal within the tolerance, or one is missing."""
    served, again = served.astype(float), again.astype(float)
    return ~np.isclose(served, again, rtol=rel_tol, atol=abs_tol, equal_nan=True)


def skew_report(served, again, features=FEATURES):
    """Compare logged features with recomputed ones, row by row."""
    both = served.merge(again, on=KEYS, how="outer", suffixes=("_served", "_again"),
                        indicator="found", validate="one_to_one")
    matched = both[both["found"] == "both"]
    lines = []
    for name in features:
        a, b = matched[name + "_served"], matched[name + "_again"]
        bad = differs(a, b)
        gap = (a.astype(float) - b.astype(float))[bad]
        lines.append({"feature": name, "rows": len(matched), "different": int(bad.sum()),
                      "share": bad.mean(), "median gap": gap.median()})
    counts = both["found"].value_counts()
    return pd.DataFrame(lines), {"only served": int(counts["left_only"]),
                                 "only recomputed": int(counts["right_only"])}


def list_change(customers, p_a, p_b, size=100):
    """How many of the `size` lowest customers leave the list if p_b replaces p_a."""
    customers = np.asarray(customers)
    # Equal chances are put in order of customer number, so the list is always the same.
    lowest = lambda p: set(customers[np.lexsort((customers, p))[:size]])
    return len(lowest(p_a) - lowest(p_b))


# --- One tiny shop with answers worked out by hand --------------------------------------

def golden_case():
    """Two purchases, the second one cancelled two days later."""
    line = lambda invoice, quantity, time: {
        "invoice": invoice, "stock_code": "A1", "quantity": quantity,
        "time": pd.Timestamp(time), "price": 10.0, "customer": 7,
        "country": "United Kingdom", "cancelled": invoice.startswith("C")}
    orders = pd.DataFrame([line("1", 12, "2011-04-01 12:00"), line("2", 8, "2011-04-10 12:00"),
                           line("C2", -8, "2011-04-12 12:00")]).astype({"customer": "Int64"})
    expected = {"days_since_order": 21, "orders_30d": 1, "orders_90d": 2, "spend_90d": 120,
                "returns_90d": 1, "items_per_order": 10, "is_uk": 1}
    return orders, pd.Timestamp("2011-05-02"), expected


def golden_failures(service):
    """The features that a service gets wrong on the golden case."""
    orders, as_of, expected = golden_case()
    row = service(orders, as_of).iloc[0]
    return [name for name in FEATURES if not math.isclose(row[name], expected[name])]


# --- The experiment ---------------------------------------------------------------------

def experiment(orders):
    model = train_model(make_rows(orders, "train"))
    valid = make_rows(orders, "valid")
    for name, service in SERVICES.items():
        served = pd.concat([service(orders, day) for day in mondays("valid")],
                           ignore_index=True)
        report, unmatched = skew_report(served, valid)
        print(f"\n{name}: {unmatched}")
        print(report.to_string(index=False))

        rows = valid[KEYS + ["label"]].merge(served, on=KEYS, validate="one_to_one")
        right = rows[KEYS].merge(valid, on=KEYS, validate="one_to_one")
        p_right, p_served = predict(model, right), predict(model, rows)
        harm = row_loss(rows["label"], p_served) - row_loss(rows["label"], p_right)
        low, high = customer_range(rows["customer"], harm)
        print(f"harm in log loss: {harm.mean():+.4f} ({low:+.4f} to {high:+.4f})")
        for day in mondays("valid"):
            week = (rows["as_of"] == day).to_numpy()
            moved = list_change(rows["customer"][week], p_right[week], p_served[week])
            print(f"  {day.date()}: {moved} of 100 names change")


def main():
    print("by hand:", sigmoid(0.004 * 120), sigmoid(0.004 * 200))
    for name in ("same function", "SQL copy"):
        print("golden case,", name, "gets wrong:", golden_failures(SERVICES[name]))
    experiment(load_orders())


if __name__ == "__main__":
    main()
