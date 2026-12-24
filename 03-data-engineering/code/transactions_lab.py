"""Lesson 3.6: changing data safely. Run at full size on 23 December 2026; the lesson quotes no results.

Stops an order after every statement, with and without a transaction, then
repeats writes and lets old data arrive late. Needs only Python and shop_data.py.

    python code/transactions_lab.py
"""
import sqlite3

SCHEMA = """
CREATE TABLE products (
    product_id  INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    price_pence INTEGER NOT NULL CHECK (price_pence >= 0),
    updated_at  TEXT NOT NULL
);
CREATE TABLE stock (
    product_id INTEGER PRIMARY KEY,
    opening    INTEGER NOT NULL,
    on_hand    INTEGER NOT NULL CHECK (on_hand >= 0)
);
CREATE TABLE orders (
    order_id    INTEGER PRIMARY KEY,
    customer_id INTEGER,
    ordered_on  TEXT NOT NULL
);
CREATE TABLE order_items (
    order_id         INTEGER NOT NULL,
    line_no          INTEGER NOT NULL,
    product_id       INTEGER NOT NULL,
    qty              INTEGER NOT NULL CHECK (qty > 0),
    unit_price_pence INTEGER NOT NULL,
    PRIMARY KEY (order_id, line_no)
);
"""


class Stop(Exception):
    """Our pretend crash."""


class OrderError(Exception):
    """The order cannot be placed."""


def open_db(products, opening=10):
    """A fresh database in memory. isolation_level=None: we write BEGIN ourselves."""
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.executescript(SCHEMA)
    for p in products:
        db.execute("INSERT INTO products VALUES (?, ?, ?, '2026-01-01T00:00:00Z')",
                   (p["product_id"], p["name"], p["price_pence"]))
        db.execute("INSERT INTO stock VALUES (?, ?, ?)",
                   (p["product_id"], opening, opening))
    return db


def keep_going(step):
    """The default hook: do nothing after a statement."""


def stop_after(n):
    """A hook that raises Stop once statement n has finished."""
    def hook(step):
        if step == n:
            raise Stop(f"stopped after statement {n}")
    return hook


def same_order(db, order):
    """Is the saved order the one we were asked to place?"""
    head = db.execute("SELECT customer_id, ordered_on FROM orders WHERE order_id = ?",
                      (order["order_id"],)).fetchone()
    lines = db.execute("SELECT product_id, qty FROM order_items "
                       "WHERE order_id = ? ORDER BY line_no", (order["order_id"],)).fetchall()
    return head == (order["customer_id"], order["ordered_on"]) and lines == order["lines"]


def write_order(db, order, after=keep_going):
    """The statements of one order. Returns False if the order was already there."""
    new = db.execute("INSERT INTO orders VALUES (?, ?, ?) ON CONFLICT (order_id) DO NOTHING",
                     (order["order_id"], order["customer_id"], order["ordered_on"]))
    if new.rowcount == 0:
        return False
    step = 1
    after(step)
    for line_no, (product_id, qty) in enumerate(order["lines"], start=1):
        item = db.execute(
            "INSERT INTO order_items "
            "SELECT ?, ?, product_id, ?, price_pence FROM products WHERE product_id = ?",
            (order["order_id"], line_no, qty, product_id))
        if item.rowcount != 1:
            raise OrderError(f"unknown product {product_id}")
        step += 1
        after(step)
        taken = db.execute("UPDATE stock SET on_hand = on_hand - ? "
                           "WHERE product_id = ? AND on_hand >= ?", (qty, product_id, qty))
        if taken.rowcount != 1:
            raise OrderError(f"not enough stock of product {product_id}")
        step += 1
        after(step)
    return True


def place_order_unsafe(db, order, after=keep_going):
    """Every statement is saved on its own."""
    return "placed" if write_order(db, order, after) else "already there"


def place_order(db, order, after=keep_going):
    """All of the order or none of it. Safe to call again with the same order."""
    if not order["lines"]:
        raise OrderError("an order needs at least one line")
    db.execute("BEGIN IMMEDIATE")
    try:
        placed = write_order(db, order, after)
        if not placed and not same_order(db, order):
            raise OrderError(f"order {order['order_id']} exists with other contents")
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    return "placed" if placed else "already there"


def problems(db):
    """Two rules that must hold whenever nobody is in the middle of a write."""
    stock = db.execute("""
        SELECT s.product_id
        FROM stock AS s
        LEFT JOIN (SELECT product_id, SUM(qty) AS sold
                   FROM order_items GROUP BY product_id) AS i
               ON i.product_id = s.product_id
        WHERE s.opening <> s.on_hand + COALESCE(i.sold, 0)""").fetchall()
    empty = db.execute("""
        SELECT order_id FROM orders AS o
        WHERE NOT EXISTS (SELECT 1 FROM order_items AS i
                          WHERE i.order_id = o.order_id)""").fetchall()
    return {"stock does not add up": len(stock), "orders without items": len(empty)}


def contents(db):
    """Everything an order touches, for comparing two databases."""
    return [db.execute(f"SELECT * FROM {table} ORDER BY 1, 2").fetchall()
            for table in ("orders", "order_items", "stock")]


def crash_test(products, orders, place, opening):
    """Stop each order after each statement, then retry it."""
    count = {"stops": 0, "a rule broken after the stop": 0, "wrong after a retry": 0}
    for order in orders:
        clean = open_db(products, opening)
        place(clean, order)
        for n in range(1, 2 + 2 * len(order["lines"])):
            db = open_db(products, opening)
            try:
                place(db, order, stop_after(n))
            except Stop:
                count["stops"] += 1
            count["a rule broken after the stop"] += any(problems(db).values())
            place(db, order)
            count["wrong after a retry"] += contents(db) != contents(clean)
            db.close()
        clean.close()
    return count


def set_price(db, product_id, price_pence, updated_at, newer_only):
    """Upsert a price. With newer_only, an older version is ignored."""
    sql = """
        INSERT INTO products (product_id, name, price_pence, updated_at)
        VALUES (?, 'new product', ?, ?)
        ON CONFLICT (product_id) DO UPDATE SET
            price_pence = excluded.price_pence,
            updated_at  = excluded.updated_at"""
    if newer_only:
        sql += " WHERE excluded.updated_at > products.updated_at"
    return db.execute(sql, (product_id, price_pence, updated_at)).rowcount


def orders_from_shop(shop, limit):
    """Turn the first shop orders into the input of place_order."""
    lines = {}
    for item in sorted(shop["order_items"], key=lambda r: (r["order_id"], r["line_no"])):
        lines.setdefault(item["order_id"], []).append((item["product_id"], item["qty"]))
    return [{"order_id": o["order_id"], "customer_id": o["customer_id"],
             "ordered_on": o["ordered_on"], "lines": lines[o["order_id"]]}
            for o in shop["orders"] if o["order_id"] in lines][:limit]


def main():
    from shop_data import TINY, make_shop

    shop = make_shop()
    orders = orders_from_shop(shop, limit=200)
    for place in (place_order_unsafe, place_order):
        print(place.__name__, crash_test(shop["products"], orders, place, opening=1000))

    db = open_db(TINY["products"])
    order = {"order_id": 106, "customer_id": 2, "ordered_on": "2026-01-13", "lines": [(10, 2)]}
    print("first call:", place_order(db, order), "| second call:", place_order(db, order))
    print("Fern on hand:", db.execute(
        "SELECT on_hand FROM stock WHERE product_id = 10").fetchone()[0])

    for newer_only in (False, True):
        db = open_db(TINY["products"])
        set_price(db, 10, 1300, "2026-03-10T09:00:00Z", newer_only)
        set_price(db, 10, 1250, "2026-03-03T09:00:00Z", newer_only)   # arrives late
        print("newer_only =", newer_only, "| final price:", db.execute(
            "SELECT price_pence FROM products WHERE product_id = 10").fetchone()[0])


if __name__ == "__main__":
    main()
