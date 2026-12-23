"""Not run yet on the full shop, tested on small inputs only. Messy CSV export in, strict database and one-page report out.

python report.py exports/ shop.db report.md
"""
import json
import os
import sqlite3
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the lab files live one folder up

from cleaning_lab import clean_orders  # noqa: E402

TABLES = ["customers", "products", "orders", "order_items", "payments"]

SCHEMA = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT) STRICT;
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
    price_pence INTEGER NOT NULL CHECK (price_pence > 0)) STRICT;
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers,              -- NULL means a guest
    ordered_on TEXT NOT NULL CHECK (ordered_on IS date(ordered_on)),
    status TEXT NOT NULL CHECK (status IN ('paid', 'unpaid', 'cancelled')),
    updated_at TEXT NOT NULL) STRICT;
CREATE TABLE order_items (
    order_id INTEGER NOT NULL REFERENCES orders,
    line_no INTEGER NOT NULL,
    product_id INTEGER NOT NULL REFERENCES products,
    qty INTEGER NOT NULL CHECK (qty > 0),
    unit_price_pence INTEGER NOT NULL CHECK (unit_price_pence > 0),
    PRIMARY KEY (order_id, line_no)) STRICT;
CREATE TABLE payments (
    payment_id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL REFERENCES orders,
    amount_pence INTEGER NOT NULL CHECK (amount_pence > 0)) STRICT;
CREATE TABLE rejected (
    source TEXT NOT NULL, order_id TEXT, reason TEXT NOT NULL, value_pence INTEGER, raw TEXT NOT NULL) STRICT;
CREATE TABLE cleaning_log (change TEXT NOT NULL, before TEXT, after TEXT, n INTEGER NOT NULL) STRICT;
CREATE VIEW order_value AS
    SELECT o.*, COALESCE(i.value, 0) AS value_pence, COALESCE(p.paid, 0) AS paid_pence
    FROM orders o
    LEFT JOIN (SELECT order_id, SUM(qty * unit_price_pence) AS value FROM order_items GROUP BY order_id) i
        USING (order_id)
    LEFT JOIN (SELECT order_id, SUM(amount_pence) AS paid FROM payments GROUP BY order_id) p
        USING (order_id);
"""

REVENUE = """
SELECT substr(o.ordered_on, 1, 7) AS month,
       CASE WHEN o.customer_id IS NULL THEN 'guest' ELSE COALESCE(c.city, 'unknown') END AS city,
       COUNT(*) AS orders, SUM(o.value_pence) AS revenue_pence
FROM order_value o LEFT JOIN customers c USING (customer_id)
WHERE o.status = 'paid'
GROUP BY 1, 2 ORDER BY 1, 2"""

REPEAT = """
SELECT COUNT(*) AS buyers, COALESCE(SUM(n >= 2), 0) AS repeat_buyers
FROM (SELECT customer_id, COUNT(*) AS n FROM orders
      WHERE status = 'paid' AND customer_id IS NOT NULL GROUP BY customer_id)"""

UNPAID = """
SELECT order_id, ordered_on, value_pence, paid_pence
FROM order_value WHERE status <> 'cancelled' AND paid_pence < value_pence
ORDER BY ordered_on, order_id"""

FALLING = """
SELECT p.name, SUM(o.ordered_on < :middle) AS before, SUM(o.ordered_on >= :middle) AS after
FROM order_items i JOIN orders o USING (order_id) JOIN products p USING (product_id)
WHERE o.status = 'paid' AND o.ordered_on >= :start AND o.ordered_on < :end
GROUP BY p.product_id
HAVING before > after AND (before - after) * (before - after) > 4 * (before + after)
ORDER BY before - after DESC, p.product_id"""


def read_export(folder):
    """Every column as text, so nothing is changed before we have looked at it. Empty means missing."""
    return {t: pd.read_csv(Path(folder) / f"{t}.csv", dtype=str) for t in TABLES}


def price_in_pence(text, catalogue):
    """Read a price as pence or as pounds: the one reading within a factor 2 of the catalogue, else None."""
    try:
        number = Decimal(text)
    except (InvalidOperation, TypeError):
        return None
    if not number.is_finite():
        return None
    fits = [int(p) for p in (number, number * 100)
            if p == int(p) and catalogue / 2 <= p <= catalogue * 2]
    return fits[0] if len(fits) == 1 else None


def tidy_city(text):
    return None if pd.isna(text) or not text.strip() else " ".join(text.split()).title()


def none_if_missing(value):
    return None if pd.isna(value) else value


def clean(export):
    """Return the rows for each strict table, the rejected rows, and a log of every value we changed."""
    rejected, changes = [], []

    def reject(source, row, reason, value=None):
        raw = {k: none_if_missing(v) for k, v in row.items()}
        order_id = raw.get("order_id")
        rejected.append((source, None if order_id is None else str(order_id), reason, value, json.dumps(raw, default=str)))

    # orders: lesson 3.11 does the work
    orders, bad_orders = clean_orders(export["orders"])
    for row in bad_orders.to_dict("records"):
        reject("orders", row, row.pop("reason"))
    orders = [(int(r["order_id"]), None if pd.isna(r["customer_id"]) else int(r["customer_id"]),
               pd.Timestamp(r["ordered_on"]).strftime("%Y-%m-%d"), r["status"],
               pd.Timestamp(r["updated_at"]).strftime("%Y-%m-%dT%H:%M:%SZ"))
              for r in orders.to_dict("records")]
    exported = set(export["orders"]["order_id"].astype(int))
    kept = {o[0] for o in orders}

    # items: find the price first, then hold the whole order if one line is unclear
    products = [(int(r["product_id"]), r["name"], r["category"], int(r["price_pence"]))
                for r in export["products"].to_dict("records")]
    catalogue = {p[0]: p[3] for p in products}
    lines = []
    for row in export["order_items"].to_dict("records"):
        price = price_in_pence(row["unit_price_pence"], catalogue[int(row["product_id"])])
        lines.append((int(row["order_id"]), row, price))
        if price is not None and Decimal(row["unit_price_pence"]) != price:
            changes.append(("price in pounds", None, None))
    unclear = {order_id for order_id, _, price in lines if price is None}

    def problem(order_id):
        if order_id not in exported:
            return "order is not in the export"
        if order_id not in kept:
            return "order was rejected"
        return "an item of this order has no clear price" if order_id in unclear else None

    items = {}
    for order_id, row, price in lines:
        key, qty = (order_id, int(row["line_no"])), int(row["qty"])
        reason = problem(order_id) or ("line is repeated" if key in items else None)
        if reason:
            reject("order_items", row, reason, None if price is None else qty * price)
        else:
            items[key] = (*key, int(row["product_id"]), qty, price)

    payments = []
    for row in export["payments"].to_dict("records"):
        reason = problem(int(row["order_id"]))
        if reason:
            reject("payments", row, reason, int(row["amount_pence"]))
        else:
            payments.append((int(row["payment_id"]), int(row["order_id"]), int(row["amount_pence"])))
    for order in orders:
        if order[0] in unclear:
            reject("orders", dict(zip(["order_id", "customer_id", "ordered_on", "status"], order)),
                   problem(order[0]))

    customers = []
    for row in export["customers"].to_dict("records"):
        city = tidy_city(row["city"])
        if city != none_if_missing(row["city"]):
            changes.append(("city", row["city"], city))
        customers.append((int(row["customer_id"]), row["name"], city))

    log = pd.Series(changes, dtype=object).value_counts()
    return {
        "customers": customers, "products": products,
        "orders": [o for o in orders if o[0] not in unclear],
        "order_items": list(items.values()), "payments": payments,
        "rejected": rejected, "cleaning_log": [(*change, int(n)) for change, n in log.items()],
    }


def build_db(tables, path):
    """Build next to the old file, then swap. A crash leaves the old database whole."""
    new = Path(f"{path}.new")
    new.unlink(missing_ok=True)
    db = sqlite3.connect(new)
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA)
    with db:
        for table, rows in tables.items():
            if rows:
                slots = ", ".join("?" * len(rows[0]))
                db.executemany(f"INSERT INTO {table} VALUES ({slots})", sorted(rows, key=repr))
    db.close()
    os.replace(new, path)


def control_totals(export, db):
    """Money in the export against money in the database plus money set aside. All in pence."""
    def one(sql):
        return db.execute(sql).fetchone()[0] or 0
    catalogue = dict(zip(export["products"]["product_id"], export["products"]["price_pence"].astype(int)))
    items = export["order_items"]
    prices = [price_in_pence(t, catalogue[p]) for t, p in zip(items["unit_price_pence"], items["product_id"])]
    return {
        "items in export": sum(int(q) * p for q, p in zip(items["qty"], prices) if p is not None),
        "items in database": one("SELECT SUM(qty * unit_price_pence) FROM order_items"),
        "items set aside": one("SELECT SUM(value_pence) FROM rejected WHERE source = 'order_items'"),
        "item rows with no clear price": sum(p is None for p in prices),
        "payments in export": int(export["payments"]["amount_pence"].astype(int).sum()),
        "payments in database": one("SELECT SUM(amount_pence) FROM payments"),
        "payments set aside": one("SELECT SUM(value_pence) FROM rejected WHERE source = 'payments'"),
        "paid orders where payments differ from items": one(
            "SELECT COUNT(*) FROM order_value WHERE status = 'paid' AND paid_pence <> value_pence"),
        "other orders that have payments": one(
            "SELECT COUNT(*) FROM order_value WHERE status <> 'paid' AND paid_pence > 0"),
    }


def pounds(pence):
    return f"{pence // 100:,}.{pence % 100:02d}"


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def write_report(db, totals, path, start="2026-07-01", middle="2026-10-01", end="2027-01-01"):
    revenue = db.execute(REVENUE).fetchall()
    buyers, repeat = db.execute(REPEAT).fetchone()
    unpaid = db.execute(UNPAID).fetchall()
    falling = db.execute(FALLING, {"start": start, "middle": middle, "end": end}).fetchall()
    rejected = db.execute("SELECT source, reason, COUNT(*), COALESCE(SUM(value_pence), 0) "
                          "FROM rejected GROUP BY 1, 2 ORDER BY 1, 2").fetchall()
    cities = sorted({r[1] for r in revenue})
    cell = {(m, c): v for m, c, _, v in revenue}
    months = sorted({r[0] for r in revenue})
    grid = [[m, *(pounds(cell.get((m, c), 0)) for c in cities),
             pounds(sum(cell.get((m, c), 0) for c in cities))] for m in months]
    grid.append(["total", *(pounds(sum(cell.get((m, c), 0) for m in months)) for c in cities),
                 pounds(sum(cell.values()))])
    share = f"{repeat} of {buyers} ({100 * repeat / buyers:.1f}%)" if buyers else "no buyers"
    parts = [
        "# Mossgate Plants: sales report",
        "## Revenue by month and city (pounds)",
        "Value of items in orders with status paid, by order date (UTC) and the customer's city on file.",
        table(["month", *cities, "total"], grid),
        "## Repeat customers",
        f"Known customers with two or more paid orders, among those with at least one: {share}. Guests are left out.",
        "## Unpaid orders",
        f"Not cancelled, and payments are below the item value: {len(unpaid)} orders, "
        f"{pounds(sum(v - p for *_, v, p in unpaid))} pounds still open.",
        table(["order", "date", "value", "paid"], [[o, d, pounds(v), pounds(p)] for o, d, v, p in unpaid]),
        "## Falling products",
        f"Paid orders with the product, {start} up to {middle} against {middle} up to {end}. "
        "Listed when the fall is more than twice the square root of the two counts added.",
        table(["product", "before", "after"], falling),
        "## Can you trust this page?",
        table(["control total", "pence or rows"], list(totals.items())),
        "Set aside:",
        table(["source", "reason", "rows", "value"], [[s, r, n, pounds(v)] for s, r, n, v in rejected]),
    ]
    Path(path).write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def run(folder, db_path, report_path):
    export = read_export(folder)
    build_db(clean(export), db_path)
    db = sqlite3.connect(db_path)
    totals = control_totals(export, db)
    write_report(db, totals, report_path)
    db.close()
    return totals


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    for name, value in run(*sys.argv[1:]).items():
        print(f"{name:48}{value:>14,}")
