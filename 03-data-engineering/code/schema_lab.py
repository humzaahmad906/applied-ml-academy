"""Lesson 3.9: dependencies, splitting a wide sheet, and strict tables against planted faults.

Checked for errors; no results are quoted. Run from the code folder: python schema_lab.py
"""
import sqlite3
from collections import Counter

from shop_data import TINY, make_dirty, make_shop

STRICT_TABLES = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    city        TEXT,
    email       TEXT UNIQUE,
    created_at  TEXT,
    updated_at  TEXT
) STRICT;

CREATE TABLE products (
    product_id  INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    category    TEXT NOT NULL CHECK (category IN ('indoor', 'outdoor', 'supplies')),
    price_pence INTEGER NOT NULL CHECK (price_pence > 0)
) STRICT;

CREATE TABLE orders (
    order_id    INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers (customer_id),
    ordered_on  TEXT NOT NULL CHECK (date(ordered_on) IS ordered_on),
    status      TEXT NOT NULL CHECK (status IN ('paid', 'unpaid', 'cancelled')),
    ordered_at  TEXT,
    updated_at  TEXT
) STRICT;

CREATE TABLE order_items (
    order_id         INTEGER NOT NULL REFERENCES orders (order_id) ON DELETE CASCADE,
    line_no          INTEGER NOT NULL CHECK (line_no > 0),
    product_id       INTEGER NOT NULL REFERENCES products (product_id),
    qty              INTEGER NOT NULL CHECK (qty > 0),
    unit_price_pence INTEGER NOT NULL CHECK (unit_price_pence > 0),
    PRIMARY KEY (order_id, line_no)
) STRICT;
"""


# ---------- 1. What determines what ----------
def depends_on(rows, left, right):
    """Rows that break the rule "left determines right". An empty list proves nothing."""
    seen, clashes = {}, []
    for row in rows:
        key = tuple(row[c] for c in left)
        value = tuple(row[c] for c in right)
        first = seen.setdefault(key, value)
        if first != value:
            clashes.append((key, first, value))
    return clashes


def wide_sheet(shop):
    """One row per order item, with everything we know written on it."""
    customers = {c["customer_id"]: c for c in shop["customers"]}
    products = {p["product_id"]: p for p in shop["products"]}
    orders = {o["order_id"]: o for o in shop["orders"]}
    sheet = []
    for item in shop["order_items"]:
        order, product = orders[item["order_id"]], products[item["product_id"]]
        customer = customers.get(order["customer_id"], {})
        sheet.append({
            "order_id": item["order_id"], "line_no": item["line_no"],
            "ordered_on": order["ordered_on"], "status": order["status"],
            "customer_id": order["customer_id"],
            "customer": customer.get("name"), "city": customer.get("city"),
            "product_id": item["product_id"],
            "product": product["name"], "category": product["category"],
            "qty": item["qty"], "unit_price_pence": item["unit_price_pence"],
        })
    return sheet


def pick(rows, columns):
    """Keep some columns and drop repeated rows: one table of a split."""
    return [dict(zip(columns, values)) for values in
            dict.fromkeys(tuple(row[c] for c in columns) for row in rows)]


def join(left, right, column):
    """An inner join on one column. NULL keys match here, so that guests survive the test."""
    return [{**a, **b} for a in left for b in right if a[column] == b[column]]


def same_rows(a, b):
    def count(rows):
        return Counter(tuple(sorted(r.items())) for r in rows)
    return count(a) == count(b)


def check_split(sheet):
    """Split the sheet into four tables, join them back, and compare."""
    items = pick(sheet, ["order_id", "line_no", "product_id", "qty", "unit_price_pence"])
    orders = pick(sheet, ["order_id", "ordered_on", "status", "customer_id"])
    customers = pick(sheet, ["customer_id", "customer", "city"])
    products = pick(sheet, ["product_id", "product", "category"])
    back = join(join(join(items, orders, "order_id"), customers, "customer_id"),
                products, "product_id")
    return same_rows(back, sheet)


# ---------- 2. Strict tables ----------
def open_strict():
    db = sqlite3.connect(":memory:")
    db.execute("PRAGMA foreign_keys = ON")       # needed on every connection
    db.executescript(STRICT_TABLES)
    return db


def insert_each(db, table, rows):
    """Insert rows one by one and return the refused ones with the reason."""
    refused = []
    for row in rows:
        slots = ", ".join(f":{c}" for c in row)
        try:
            db.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({slots})", row)
        except sqlite3.IntegrityError as error:
            refused.append((row, str(error)))
    db.commit()
    return refused


def fault_report(shop):
    """For each planted fault: how many were planted, and how many were refused."""
    dirty, answers = make_dirty(shop)
    db = open_strict()
    refused = {t: insert_each(db, t, dirty[t])
               for t in ("customers", "products", "orders", "order_items")}
    newest = {o["order_id"]: o["updated_at"] for o in shop["orders"]}
    price = {(i["order_id"], i["line_no"]): i["unit_price_pence"] for i in shop["order_items"]}

    bad_customers = {row["customer_id"] for row, _ in refused["customers"]}
    bad_orders = {row["order_id"] for row, _ in refused["orders"]}
    bad_items = {(row["order_id"], row["line_no"]): why for row, why in refused["order_items"]}
    bad_dates = set(answers["bad_date_ids"])
    stale = sum(1 for order_id, updated in db.execute("SELECT order_id, updated_at FROM orders")
                if updated != newest[order_id])
    wrong_price = sum(1 for order_id, line_no, stored in db.execute(
        "SELECT order_id, line_no, unit_price_pence FROM order_items")
        if stored != price[order_id, line_no])
    misspelt = [c["customer_id"] for c in dirty["customers"]
                if c["city"] in answers["city_spellings"]]
    faulty = set(answers["orphan_item_keys"]) | set(answers["bad_price_keys"])

    def line(name, refused_keys, planted):
        caught = sum(1 for key in planted if key in refused_keys)
        print(f"{name:20} planted {len(planted):4}  refused {caught:4}")

    line("repeated orders", bad_orders, answers["duplicate_order_ids"])
    line("day-first dates", bad_orders, answers["bad_date_ids"])
    line("items without order", bad_items, answers["orphan_item_keys"])
    line("prices in pounds", bad_items, answers["bad_price_keys"])
    line("city spellings", bad_customers, misspelt)
    line("missing cities", bad_customers, answers["missing_city_ids"])
    print("old versions of an order now stored:", stale)
    print("wrong prices now stored:", wrong_price)
    print("good items refused because their order was refused:",
          sum(1 for key in bad_items if key not in faulty and key[0] in bad_dates))
    return refused


def main():
    sheet = wide_sheet(TINY)
    assert check_split(sheet)
    rules = [(["order_id"], ["ordered_on", "status", "customer_id"]),
             (["customer_id"], ["customer", "city"]),
             (["customer"], ["customer_id"]),
             (["city"], ["customer"]),
             (["product_id"], ["product", "category"]),
             (["product_id"], ["unit_price_pence"])]
    shop = make_shop()
    for name, rows in [("tiny", sheet), ("full", wide_sheet(shop))]:
        for left, right in rules:
            clashes = depends_on(rows, left, right)
            print(f"{name}: {left} -> {right}: {len(clashes)} clashes", clashes[:1])

    db = open_strict()
    for table in ("customers", "products", "orders", "order_items"):
        assert insert_each(db, table, shop[table]) == [], "a correct shop must load in full"
    for why, count in Counter(why for rows in fault_report(shop).values()
                              for _, why in rows).most_common():
        print(count, why)


if __name__ == "__main__":
    main()
