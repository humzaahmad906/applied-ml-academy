"""Lab for lesson 3.3. It has not been run yet at full size, only on a toy shop.

It groups rows with a dictionary, builds a calendar with a recursive query, and
writes a monthly report whose parts are checked against a separate total.
"""
from shop_data import TINY, load_sqlite, make_dirty, make_shop


# ---------- 1. GROUP BY with a dictionary ----------
def group_sum(rows, key, value):
    """Return {key: (rows, values, total)}. None is a group; missing values are skipped."""
    groups = {}
    for row in rows:
        count, filled, total = groups.get(row[key], (0, 0, None))
        amount = row[value]
        if amount is not None:
            filled += 1
            total = amount if total is None else total + amount
        groups[row[key]] = (count + 1, filled, total)
    return groups


def check_group_sum(db, rows):
    """Compare with COUNT(*), COUNT(amount_pence) and SUM(amount_pence) in SQLite."""
    theirs = db.execute("""SELECT order_id, COUNT(*), COUNT(amount_pence), SUM(amount_pence)
                           FROM payments GROUP BY order_id""").fetchall()
    assert group_sum(rows, "order_id", "amount_pence") == {k: tuple(v) for k, *v in theirs}


# ---------- 2. A calendar, and sales on every day ----------
DAILY = """
WITH RECURSIVE days(day) AS (
    SELECT :first
    UNION ALL
    SELECT date(day, '+1 day') FROM days WHERE day < :last
),
order_values AS (
    SELECT order_id, SUM(qty * unit_price_pence) AS value_pence
    FROM order_items
    GROUP BY order_id
),
paid_orders AS (
    SELECT o.ordered_on, v.value_pence
    FROM orders AS o
    JOIN order_values AS v ON v.order_id = o.order_id
    WHERE o.status = 'paid'
)
SELECT d.day, COUNT(p.value_pence) AS orders, COALESCE(SUM(p.value_pence), 0) AS paid_pence
FROM days AS d
LEFT JOIN paid_orders AS p ON p.ordered_on = d.day
GROUP BY d.day
ORDER BY d.day
"""


# ---------- 3. The monthly report ----------
MONTHLY = """
WITH RECURSIVE months(month_start) AS (
    SELECT '2026-01-01'
    UNION ALL
    SELECT date(month_start, '+1 month') FROM months WHERE month_start < '2026-12-01'
),
order_values AS (
    SELECT order_id, SUM(qty * unit_price_pence) AS value_pence
    FROM order_items
    GROUP BY order_id
),
paid_orders AS (
    SELECT substr(o.ordered_on, 1, 7) || '-01' AS month_start,
           v.value_pence,
           CASE WHEN o.customer_id IS NULL THEN 'guest'
                WHEN c.city IS NULL        THEN 'no city'
                WHEN c.city = 'London'     THEN 'London'
                ELSE 'elsewhere' END AS place
    FROM orders AS o
    JOIN order_values AS v ON v.order_id = o.order_id
    LEFT JOIN customers AS c ON c.customer_id = o.customer_id
    WHERE o.status = 'paid'
)
SELECT m.month_start,
       COUNT(p.value_pence) AS orders,
       SUM(CASE WHEN p.place = 'London'    THEN p.value_pence ELSE 0 END) AS london,
       SUM(CASE WHEN p.place = 'elsewhere' THEN p.value_pence ELSE 0 END) AS elsewhere,
       SUM(CASE WHEN p.place = 'guest'     THEN p.value_pence ELSE 0 END) AS guest,
       SUM(CASE WHEN p.place = 'no city'   THEN p.value_pence ELSE 0 END) AS no_city,
       COALESCE(SUM(p.value_pence), 0) AS all_pence
FROM months AS m
LEFT JOIN paid_orders AS p ON p.month_start = m.month_start
GROUP BY m.month_start
ORDER BY m.month_start
"""

SIMPLE = """
SELECT SUM(i.qty * i.unit_price_pence)
FROM orders AS o
JOIN customers AS c ON c.customer_id = o.customer_id
JOIN order_items AS i ON i.order_id = o.order_id
WHERE o.status = 'paid' AND c.city IS NOT NULL
"""

# The control total takes another road: no customers, no calendar, no repeated orders.
CONTROL = """
SELECT SUM(i.qty * i.unit_price_pence)
FROM order_items AS i
WHERE EXISTS (SELECT 1 FROM orders AS o
              WHERE o.order_id = i.order_id AND o.status = 'paid')
"""


def same(a, b):
    return abs(a - b) < 0.005          # prices in pounds make the dirty totals decimal


def check_report(db):
    """Compare the report with itself (across) and with the control total (down)."""
    rows = db.execute(MONTHLY).fetchall()
    bad_months = [r[0] for r in rows if not same(sum(r[2:6]), r[6])]
    return {
        "months": len(rows),
        "months whose parts do not add up": bad_months,
        "report": sum(r[6] for r in rows),
        "control": db.execute(CONTROL).fetchone()[0] or 0,
        "simple query": db.execute(SIMPLE).fetchone()[0] or 0,
    }


def main(n_customers=500, n_orders=5000):
    tiny = load_sqlite(TINY)
    check_group_sum(tiny, TINY["payments"])
    print("sales per day, TINY")
    for row in tiny.execute(DAILY, {"first": "2026-01-05", "last": "2026-01-12"}):
        print("  ", *row)

    clean = make_shop(n_customers, n_orders)
    check_group_sum(load_sqlite(clean), clean["payments"])
    dirty, _ = make_dirty(clean)
    for label, shop in [("TINY", TINY), ("clean shop", clean), ("dirty shop", dirty)]:
        result = check_report(load_sqlite(shop))
        verdict = "agrees" if same(result["report"], result["control"]) else "DOES NOT AGREE"
        print(f"\n{label}: report {verdict} with the control total")
        for name, value in result.items():
            print(f"  {name}: {value}")


if __name__ == "__main__":
    main()
