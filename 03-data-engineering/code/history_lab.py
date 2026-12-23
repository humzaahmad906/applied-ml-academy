"""Lab for lesson 3.19: keep the history of each customer and look up the past.

The full lab has not been run yet. The functions were tried on a few hand-made rows only.

Run from the code/ folder:  python history_lab.py
The pandas check needs pandas 3.
"""
import random
from collections import Counter, defaultdict
from datetime import date, timedelta

import pandas as pd

from shop_data import make_shop, load_sqlite

START = "0001-01-01"


# ---------- 1. Build and look up ----------
def build_history(customers, changes):
    """One row per customer and city, valid from valid_from up to, not including, valid_to."""
    moves = defaultdict(dict)
    for change in sorted(changes, key=lambda c: (c["changed_on"], c["change_id"])):
        # Two changes on one day: the later change_id replaces the earlier one.
        moves[change["customer_id"]][change["changed_on"]] = change["city"]

    history = []
    for customer in customers:
        customer_id = customer["customer_id"]
        current = {"customer_id": customer_id, "city": customer["city"],
                   "valid_from": START, "valid_to": None}
        for day, city in moves.pop(customer_id, {}).items():
            if city == current["city"]:
                continue                      # nothing changed, so no new row
            current["valid_to"] = day
            history.append(current)
            current = {"customer_id": customer_id, "city": city,
                       "valid_from": day, "valid_to": None}
        history.append(current)
    if moves:
        raise ValueError(f"changes for unknown customers: {sorted(moves)}")
    return history


def as_of(history, customer_id, day):
    """The row that was valid for this customer on this day, or None."""
    for row in history:
        if (row["customer_id"] == customer_id and row["valid_from"] <= day
                and (row["valid_to"] is None or day < row["valid_to"])):
            return row
    return None


def history_known_on(customers, changes, day):
    """The history as we would have written it on this day. Needs recorded_on."""
    return build_history(customers, [c for c in changes if c["recorded_on"] <= day])


def check_history(history):
    """Return a list of problems. An empty list means one row for every day."""
    problems = []
    versions = defaultdict(list)
    for row in history:
        versions[row["customer_id"]].append(row)
    for customer_id, rows in versions.items():
        rows.sort(key=lambda r: r["valid_from"])
        if rows[0]["valid_from"] != START:
            problems.append((customer_id, "starts late"))
        if sum(r["valid_to"] is None for r in rows) != 1:
            problems.append((customer_id, "not exactly one current row"))
        for old, new in zip(rows, rows[1:]):
            if old["valid_to"] is None or old["valid_to"] > new["valid_from"]:
                problems.append((customer_id, "overlap"))
            elif old["valid_to"] < new["valid_from"]:
                problems.append((customer_id, "gap"))
    return problems


# ---------- 2. The same lookup in SQL and pandas ----------
CITY_SQL = """
SELECT o.order_id, h.city
FROM orders o
LEFT JOIN customer_history h
  ON h.customer_id = o.customer_id AND {condition}
"""
HALF_OPEN = "h.valid_from <= o.ordered_on AND (h.valid_to IS NULL OR o.ordered_on < h.valid_to)"
WITH_BETWEEN = "o.ordered_on BETWEEN h.valid_from AND COALESCE(h.valid_to, '9999-12-31')"
CURRENT_ONLY = "h.valid_to IS NULL"
ID_ONLY = "1 = 1"


def cities_by_sql(db, condition):
    """[(order_id, city), ...]. A wrong condition can return an order twice."""
    return db.execute(CITY_SQL.format(condition=condition)).fetchall()


def cities_by_pandas(orders, history):
    left = pd.DataFrame(orders)[["order_id", "customer_id", "ordered_on"]]
    right = pd.DataFrame(history)[["customer_id", "city", "valid_from"]]
    left["ordered_on"] = pd.to_datetime(left["ordered_on"], format="%Y-%m-%d")
    right["valid_from"] = pd.to_datetime(right["valid_from"], format="%Y-%m-%d")
    # Guests make the column float. Both sides need the same type.
    left["customer_id"] = left["customer_id"].astype("Int64")
    right["customer_id"] = right["customer_id"].astype("Int64")
    found = pd.merge_asof(left.sort_values("ordered_on"), right.sort_values("valid_from"),
                          left_on="ordered_on", right_on="valid_from", by="customer_id")
    return [(order_id, None if pd.isna(city) else city)
            for order_id, city in zip(found["order_id"].tolist(), found["city"].tolist())]


# ---------- 3. The lab ----------
def revenue_by_city(pairs, value):
    """Add up paid orders. An order that appears twice in pairs is counted twice."""
    totals = Counter()
    for order_id, city in pairs:
        if order_id in value:
            totals[city or "unknown"] += value[order_id]
    return dict(sorted(totals.items()))


def main():
    shop = make_shop()
    customers, changes, orders = shop["customers"], shop["customer_changes"], shop["orders"]
    paid = {o["order_id"] for o in orders if o["status"] == "paid"}
    value = Counter()
    for item in shop["order_items"]:
        if item["order_id"] in paid:
            value[item["order_id"]] += item["qty"] * item["unit_price_pence"]

    history = build_history(customers, changes)
    print("1. Problems found in the history:", check_history(history))
    print("history rows", len(history), "daily full copies", len(customers) * 365)

    by_python = []
    for order in orders:
        row = as_of(history, order["customer_id"], order["ordered_on"])
        by_python.append((order["order_id"], row["city"] if row else None))
    db = load_sqlite({**shop, "customer_history": history})
    by_sql = cities_by_sql(db, HALF_OPEN)
    print("2. SQL agrees with Python:", sorted(by_sql) == sorted(by_python))
    print("   pandas agrees with Python:",
          sorted(cities_by_pandas(orders, history)) == sorted(by_python))

    print("3. Four ways to join, true paid total", sum(value.values()))
    for name, condition in [("half-open", HALF_OPEN), ("current city only", CURRENT_ONLY),
                            ("BETWEEN", WITH_BETWEEN), ("customer_id only", ID_ONLY)]:
        totals = revenue_by_city(cities_by_sql(db, condition), value)
        print(name, sum(totals.values()), totals)

    print("4. Changes that arrive late")
    rng = random.Random(7)
    late = []
    for change in changes:
        delay = rng.choice([0, 0, 0, 3, 10, 30])
        recorded = date.fromisoformat(change["changed_on"]) + timedelta(days=delay)
        late.append({**change, "recorded_on": recorded.isoformat()})
    month_end = "2026-06-30"
    then = history_known_on(customers, late, month_end)
    now = history_known_on(customers, late, "9999-12-31")
    june = [o for o in orders if "2026-06-01" <= o["ordered_on"] <= month_end
            and o["customer_id"] is not None and o["status"] == "paid"]
    moved = [o["order_id"] for o in june
             if as_of(then, o["customer_id"], o["ordered_on"])["city"]
             != as_of(now, o["customer_id"], o["ordered_on"])["city"]]
    print("paid June orders", len(june), "in another city after late changes", len(moved))


if __name__ == "__main__":
    main()
