"""Lab for lesson 3.3. Run at full size on 23 December 2026; the lesson quotes no results.

It joins two tables by hand, predicts the number of rows before a join runs, and
compares row counts, keys and totals before and after five joins.
"""
from collections import Counter

from shop_data import TINY, load_sqlite, make_dirty, make_shop


# ---------- 1. A join from scratch ----------
def join(left, right, key, how="inner"):
    """Return pairs (left row, right row). The missing side of a pair is None."""
    pairs, matched_right = [], set()
    for l_row in left:
        found = False
        for i, r_row in enumerate(right):
            if l_row[key] is not None and l_row[key] == r_row[key]:
                pairs.append((l_row, r_row))
                matched_right.add(i)
                found = True
        if not found and how in ("left", "full"):
            pairs.append((l_row, None))
    if how == "full":
        pairs += [(None, r) for i, r in enumerate(right) if i not in matched_right]
    return pairs


def predict_rows(left_keys, right_keys):
    """Work out the size of each join from the keys alone. None never matches."""
    left_keys, right_keys = list(left_keys), list(right_keys)
    in_left = Counter(k for k in left_keys if k is not None)
    in_right = Counter(k for k in right_keys if k is not None)
    inner = sum(n * in_right[k] for k, n in in_left.items())
    left_only = len(left_keys) - sum(n for k, n in in_left.items() if k in in_right)
    right_only = len(right_keys) - sum(n for k, n in in_right.items() if k in in_left)
    return {"inner": inner, "left": inner + left_only, "full": inner + left_only + right_only}


def check_three_ways(shop):
    """The same three numbers from the prediction, our join and SQLite."""
    db = load_sqlite(shop)
    customers, orders = shop["customers"], shop["orders"]
    predicted = predict_rows([c["customer_id"] for c in customers],
                             [o["customer_id"] for o in orders])
    for how, rows in predicted.items():
        ours = len(join(customers, orders, "customer_id", how))
        theirs = db.execute(f"""SELECT COUNT(*) FROM customers AS c
            {how.upper()} JOIN orders AS o ON o.customer_id = c.customer_id""").fetchone()[0]
        assert rows == ours == theirs, (how, rows, ours, theirs)
    return predicted


# ---------- 2. Compare a table with itself after a join ----------
ITEM_VALUE = "i.qty * i.unit_price_pence"
ITEM_KEY = "i.order_id || '-' || i.line_no"


def measure(db, source, key, value):
    """Rows, different keys and total of a FROM clause."""
    return db.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT {key}), SUM({value}) FROM {source}").fetchone()


def check_join(db, before, after, key, value):
    """List what a join did to the rows and the money of the table before it."""
    rows_1, keys_1, total_1 = measure(db, before, key, value)
    rows_2, keys_2, total_2 = measure(db, after, key, value)
    problems = []
    if keys_2 < keys_1:
        problems.append(f"{keys_1 - keys_2} keys lost")
    if rows_2 - keys_2 > rows_1 - keys_1:
        problems.append(f"{(rows_2 - keys_2) - (rows_1 - keys_1)} extra rows")
    if abs(total_2 - total_1) > 0.005:       # prices in pounds make the dirty totals decimal
        problems.append(f"total changed from {total_1} to {total_2}")
    return problems


PER_ORDER = """(SELECT order_id, SUM(amount_pence) AS paid_pence
                FROM payments GROUP BY order_id)"""

JOINS = {
    "items to payments": (
        "order_items AS i",
        "order_items AS i JOIN payments AS p ON p.order_id = i.order_id"),
    "items to payments per order": (
        "order_items AS i",
        f"order_items AS i LEFT JOIN {PER_ORDER} AS p ON p.order_id = i.order_id"),
    "items to orders": (
        "order_items AS i",
        "order_items AS i JOIN orders AS o ON o.order_id = i.order_id"),
    "items to orders to customers, inner": (
        "order_items AS i",
        """order_items AS i JOIN orders AS o ON o.order_id = i.order_id
           JOIN customers AS c ON c.customer_id = o.customer_id"""),
    "items to orders to customers, left": (
        "order_items AS i",
        """order_items AS i LEFT JOIN orders AS o ON o.order_id = i.order_id
           LEFT JOIN customers AS c ON c.customer_id = o.customer_id"""),
}


# ---------- 3. Who never ordered? ----------
NEVER_ORDERED = {
    "NOT IN": """SELECT COUNT(*) FROM customers
        WHERE customer_id NOT IN (SELECT customer_id FROM orders)""",
    "NOT EXISTS": """SELECT COUNT(*) FROM customers AS c
        WHERE NOT EXISTS (SELECT 1 FROM orders AS o WHERE o.customer_id = c.customer_id)""",
    "LEFT JOIN, IS NULL": """SELECT COUNT(*) FROM customers AS c
        LEFT JOIN orders AS o ON o.customer_id = c.customer_id
        WHERE o.order_id IS NULL""",
}


def main(n_customers=500, n_orders=5000):
    clean = make_shop(n_customers, n_orders)
    dirty, _ = make_dirty(clean)
    small = make_shop(50, 300)      # our join compares every pair, so keep it small
    print("rows, TINY:", check_three_ways(TINY))
    print("rows, small shop:", check_three_ways(small))

    for label, shop in [("TINY", TINY), ("clean shop", clean), ("dirty shop", dirty)]:
        db = load_sqlite(shop)
        print(f"\n{label}")
        for name, (before, after) in JOINS.items():
            problems = check_join(db, before, after, ITEM_KEY, ITEM_VALUE)
            print(f"  {name}: {'; '.join(problems) or 'nothing lost, nothing repeated'}")
        for name, query in NEVER_ORDERED.items():
            print(f"  never ordered, {name}: {db.execute(query).fetchone()[0]}")


if __name__ == "__main__":
    main()
