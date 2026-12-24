"""Lesson 3.5: window functions, by hand and in SQL. Checked for errors; no results are quoted.

Run from the code folder: python window_functions_lab.py
"""
from collections import Counter
from datetime import date, timedelta

from shop_data import TINY, load_sqlite, make_dirty, make_events, make_shop

# One row per paid order, with its value. Used by several queries below.
PAID = """
paid AS (
    SELECT o.order_id, o.customer_id, o.ordered_on,
           SUM(i.qty * i.unit_price_pence) AS total
    FROM orders AS o
    JOIN order_items AS i ON i.order_id = o.order_id
    WHERE o.status = 'paid'
    GROUP BY o.order_id, o.customer_id, o.ordered_on
)
"""

FRAMES = f"""
WITH {PAID}
SELECT order_id, ordered_on, total,
       SUM(total) OVER (ORDER BY ordered_on) AS default_frame,
       SUM(total) OVER (ORDER BY ordered_on, order_id
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rows_frame
FROM paid
ORDER BY ordered_on, order_id
"""

PREVIOUS = f"""
WITH {PAID}
SELECT order_id, customer_id, total,
       LAG(total) OVER w AS previous,
       SUM(total) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running
FROM paid
WHERE customer_id IS NOT NULL
WINDOW w AS (PARTITION BY customer_id ORDER BY ordered_on, order_id)
ORDER BY customer_id, ordered_on, order_id
"""

# Three ways to keep one row per order. Only the last one is meant to be right.
DEDUPE = {
    "distinct": "SELECT DISTINCT * FROM orders",
    "max date": """
        SELECT o.* FROM orders AS o
        JOIN (SELECT order_id, MAX(updated_at) AS newest FROM orders GROUP BY order_id) AS m
          ON m.order_id = o.order_id AND m.newest = o.updated_at""",
    "row_number": """
        WITH ranked AS (
            SELECT *, ROW_NUMBER() OVER (
                PARTITION BY order_id ORDER BY updated_at DESC) AS rn
            FROM orders
        )
        SELECT * FROM ranked WHERE rn = 1""",
}

SEVEN_DAYS = f"""
WITH {PAID},
daily AS (
    SELECT customer_id, ordered_on, SUM(total) AS total
    FROM paid
    WHERE customer_id IS NOT NULL
    GROUP BY customer_id, ordered_on
)
SELECT customer_id, ordered_on,
       SUM(total) OVER (PARTITION BY customer_id ORDER BY julianday(ordered_on)
                        RANGE BETWEEN 6 PRECEDING AND CURRENT ROW) AS by_days,
       SUM(total) OVER (PARTITION BY customer_id ORDER BY ordered_on
                        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS by_rows,
       SUM(total) OVER (PARTITION BY customer_id ORDER BY ordered_on
                        RANGE BETWEEN 6 PRECEDING AND CURRENT ROW) AS by_text
FROM daily
"""

SESSIONS = """
WITH once AS (
    SELECT DISTINCT event_id, CAST(strftime('%s', event_time) AS INTEGER) AS second
    FROM scans
    WHERE kind = 'packed'
),
marked AS (
    SELECT event_id, second,
           LAG(second) OVER (ORDER BY second, event_id) AS previous
    FROM once
)
SELECT second,
       SUM(CASE WHEN previous IS NULL OR second - previous > :gap THEN 1 ELSE 0 END)
           OVER (ORDER BY second, event_id
                 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS session
FROM marked
ORDER BY second, event_id
"""


# ---------- 1. From scratch ----------
def previous_and_running(rows, key, order, value):
    """LAG and a running sum in one pass. `order` is a list of columns; keys are not None."""
    result = []
    current, previous, running = None, None, 0
    for row in sorted(rows, key=lambda r: [r[key]] + [r[c] for c in order]):
        if row[key] != current:                      # a new partition starts
            current, previous, running = row[key], None, 0
        running += row[value]
        result.append({**row, "previous": previous, "running": running})
        previous = row[value]
    return result


def running_with_ties(rows, order, value):
    """The default frame: rows with the same `order` value share one running sum."""
    result, waiting, running = [], [], 0
    for row in sorted(rows, key=lambda r: r[order]):
        if waiting and row[order] != waiting[0][order]:
            result += [{**w, "running": running} for w in waiting]
            waiting = []
        waiting.append(row)
        running += row[value]
    return result + [{**w, "running": running} for w in waiting]


def number_sessions(seconds, gap):
    """Give each time a session number. A silence longer than `gap` starts a new one."""
    result, previous, session = [], None, 0
    for second in sorted(seconds):
        if previous is None or second - previous > gap:
            session += 1
        result.append((second, session))
        previous = second
    return result


# ---------- 2. The lab ----------
def as_dicts(cursor):
    names = [c[0] for c in cursor.description]
    return [dict(zip(names, row)) for row in cursor]


def check_frames(db):
    rows = as_dicts(db.execute(FRAMES))
    slow = running_with_ties(rows, "ordered_on", "total")
    assert [r["running"] for r in slow] == [r["default_frame"] for r in rows]
    return rows


def check_previous(db):
    rows = as_dicts(db.execute(PREVIOUS))
    plain = [{k: r[k] for k in ("order_id", "customer_id", "total")} for r in rows]
    # Orders are numbered in time order in this shop, so order_id is enough here.
    mine = previous_and_running(plain, "customer_id", ["order_id"], "total")
    assert mine == rows
    return rows


def score_dedupe(shop):
    """Compare each method with the shop before the faults were planted."""
    dirty, answers = make_dirty(shop)
    db = load_sqlite(dirty)
    newest = {o["order_id"]: o["updated_at"] for o in shop["orders"]}
    print("orders planted twice:", len(answers["duplicate_order_ids"]))
    for name, query in DEDUPE.items():
        rows = as_dicts(db.execute(query))
        counts = Counter(r["order_id"] for r in rows)
        print(f"{name:12} missing {len(newest.keys() - counts.keys())}"
              f"  extra {sum(counts.values()) - len(counts)}"
              f"  old versions {sum(r['updated_at'] != newest[r['order_id']] for r in rows)}")


def score_seven_days(db):
    rows = as_dicts(db.execute(SEVEN_DAYS))
    paid = as_dicts(db.execute(f"WITH {PAID} SELECT * FROM paid"))
    by_customer = {}
    for p in paid:
        by_customer.setdefault(p["customer_id"], []).append(p)
    wrong = Counter()
    for r in rows:
        first = (date.fromisoformat(r["ordered_on"]) - timedelta(days=6)).isoformat()
        truth = sum(p["total"] for p in by_customer[r["customer_id"]]
                    if first <= p["ordered_on"] <= r["ordered_on"])
        for name in ("by_days", "by_rows", "by_text"):
            wrong[name] += r[name] != truth
    print("customer days:", len(rows), " wrong:", dict(wrong))


def check_sessions(shop, minutes=30):
    db = load_sqlite({"scans": make_events(shop)})
    rows = db.execute(SESSIONS, {"gap": minutes * 60}).fetchall()
    assert rows == number_sessions([second for second, _ in rows], minutes * 60)
    return rows[-1][1]


def main():
    tiny = load_sqlite(TINY)
    for row in check_frames(tiny) + check_previous(tiny):
        print(row)

    shop = make_shop()
    db = load_sqlite(shop)
    check_frames(db)
    check_previous(db)
    score_dedupe(shop)
    score_seven_days(db)
    for minutes in (15, 30, 60, 120):
        print(f"packing sessions with a gap of {minutes} minutes:", check_sessions(shop, minutes))


if __name__ == "__main__":
    main()
