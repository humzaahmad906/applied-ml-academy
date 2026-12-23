"""Lab for lesson 3.18: build a star schema and check it against the source.

The full lab has not been run yet. The functions were tried on the six-order shop only.

Run from the code/ folder:  python star_schema_lab.py
"""
from datetime import date, timedelta

from shop_data import make_shop, load_sqlite

DIMENSIONS_SQL = """
CREATE TABLE dim_customer (
    customer_key INTEGER PRIMARY KEY,
    customer_id  INTEGER UNIQUE,
    name TEXT NOT NULL,
    city TEXT NOT NULL
);
INSERT INTO dim_customer VALUES (0, NULL, 'Unknown customer', 'unknown');
INSERT INTO dim_customer
SELECT ROW_NUMBER() OVER (ORDER BY customer_id), customer_id, name,
       COALESCE(city, 'not recorded')
FROM customers;

CREATE TABLE dim_product (
    product_key INTEGER PRIMARY KEY,
    product_id  INTEGER UNIQUE,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    list_price_pence INTEGER
);
INSERT INTO dim_product VALUES (0, NULL, 'Unknown product', 'unknown', NULL);
INSERT INTO dim_product
SELECT ROW_NUMBER() OVER (ORDER BY product_id), product_id, name, category, price_pence
FROM products;

CREATE TABLE dim_date (
    date_key TEXT PRIMARY KEY,
    year INTEGER NOT NULL,
    month TEXT NOT NULL,
    weekday INTEGER NOT NULL          -- 1 is Monday, 7 is Sunday
);
"""

FACT_TABLE_SQL = """
CREATE TABLE fct_order_items (        -- grain: one row per line of an order
    order_id INTEGER NOT NULL,
    line_no  INTEGER NOT NULL,
    date_key TEXT NOT NULL REFERENCES dim_date,
    customer_key INTEGER NOT NULL REFERENCES dim_customer,
    product_key  INTEGER NOT NULL REFERENCES dim_product,
    status TEXT NOT NULL,
    qty INTEGER NOT NULL,
    unit_price_pence INTEGER NOT NULL,
    amount_pence INTEGER NOT NULL,
    PRIMARY KEY (order_id, line_no)
);
"""

FACT_ROWS_SQL = """
SELECT i.order_id, i.line_no, o.ordered_on,
       COALESCE(c.customer_key, 0), COALESCE(p.product_key, 0),
       o.status, i.qty, i.unit_price_pence, i.qty * i.unit_price_pence
FROM order_items i
JOIN orders o ON o.order_id = i.order_id
LEFT JOIN dim_customer c ON c.customer_id = o.customer_id
LEFT JOIN dim_product  p ON p.product_id  = i.product_id
"""

# Three mistakes a careful person can make. Each is one small edit of FACT_ROWS_SQL.
FAULTS = {
    "guests dropped": ("LEFT JOIN dim_customer", "JOIN dim_customer"),
    "list price used": ("i.qty * i.unit_price_pence", "i.qty * p.list_price_pence"),
    "customer lookup broken": ("c.customer_id = o.customer_id",
                               "c.customer_id = 'C' || o.customer_id"),
}

# One definition per metric. A ratio names two other metrics and is never stored.
METRICS = {
    "paid_revenue": {"sql": "SUM(CASE WHEN f.status = 'paid' THEN f.amount_pence ELSE 0 END)"},
    "paid_orders": {"sql": "COUNT(DISTINCT CASE WHEN f.status = 'paid' THEN f.order_id END)"},
    "average_order_value": {"ratio": ("paid_revenue", "paid_orders")},
}
GROUPS = {"city": "c.city", "category": "p.category", "month": "d.month"}


def date_rows(first, last):
    """One row for every day from first to last, both included, sold or not."""
    day, end = date.fromisoformat(first), date.fromisoformat(last)
    rows = []
    while day <= end:
        rows.append((day.isoformat(), day.year, day.strftime("%Y-%m"), day.isoweekday()))
        day += timedelta(days=1)
    return rows


def build_star(db, fault=None):
    """Create three dimensions and one fact table next to the source tables."""
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(DIMENSIONS_SQL + FACT_TABLE_SQL)
    first, last = db.execute("SELECT MIN(ordered_on), MAX(ordered_on) FROM orders").fetchone()
    db.executemany("INSERT INTO dim_date VALUES (?, ?, ?, ?)", date_rows(first, last))
    rows_sql = FACT_ROWS_SQL
    if fault:
        rows_sql = rows_sql.replace(*FAULTS[fault])
    db.execute("INSERT INTO fct_order_items " + rows_sql)
    db.commit()


def metric_sql(name):
    metric = METRICS[name]
    if "sql" in metric:
        return metric["sql"]
    top, bottom = metric["ratio"]
    return f"1.0 * {metric_sql(top)} / NULLIF({metric_sql(bottom)}, 0)"


def query_metric(db, name, by=None):
    """Return [(group, value), ...]. Names come from the two dictionaries above only."""
    group = GROUPS[by] if by else "'all'"
    return db.execute(f"""
        SELECT {group} AS grp, {metric_sql(name)}
        FROM fct_order_items f
        JOIN dim_customer c ON c.customer_key = f.customer_key
        JOIN dim_product  p ON p.product_key  = f.product_key
        JOIN dim_date     d ON d.date_key     = f.date_key
        GROUP BY grp ORDER BY grp""").fetchall()


def allocate(total, weights):
    """Split whole pence by weight. The parts always add up to the total."""
    if not weights:
        raise ValueError("nothing to split over")
    weight_sum = sum(weights)
    if weight_sum == 0:                       # a free order: split evenly
        weights, weight_sum = [1] * len(weights), len(weights)
    parts = [total * w // weight_sum for w in weights]
    by_remainder = sorted(range(len(weights)),
                          key=lambda i: (-(total * weights[i] % weight_sum), i))
    for i in by_remainder[: total - sum(parts)]:
        parts[i] += 1
    return parts


SOURCE_BY_CITY = """
SELECT CASE WHEN o.customer_id IS NULL THEN 'unknown'
            ELSE COALESCE(c.city, 'not recorded') END AS city,
       SUM(i.qty * i.unit_price_pence)
FROM order_items i
JOIN orders o ON o.order_id = i.order_id
LEFT JOIN customers c ON c.customer_id = o.customer_id
GROUP BY 1 ORDER BY 1
"""
STAR_BY_CITY = """
SELECT c.city, SUM(f.amount_pence)
FROM fct_order_items f JOIN dim_customer c ON c.customer_key = f.customer_key
GROUP BY 1 ORDER BY 1
"""


def reconcile(db):
    """Compare the star with the source. True means that the two agree."""
    def one(sql):
        return db.execute(sql).fetchone()[0]

    return {
        "row count": one("SELECT COUNT(*) FROM order_items")
        == one("SELECT COUNT(*) FROM fct_order_items"),
        "total value": one("SELECT SUM(qty * unit_price_pence) FROM order_items")
        == one("SELECT SUM(amount_pence) FROM fct_order_items"),
        "value by city": db.execute(SOURCE_BY_CITY).fetchall()
        == db.execute(STAR_BY_CITY).fetchall(),
    }


def fan_out(db):
    """Revenue from a direct join of two fact tables, and from adding up each side first."""
    return db.execute("""
        SELECT
          (SELECT SUM(f.amount_pence) FROM fct_order_items f
           JOIN payments p ON p.order_id = f.order_id),
          (SELECT SUM(s.sold) FROM
             (SELECT order_id, SUM(amount_pence) AS sold
              FROM fct_order_items GROUP BY order_id) s
           JOIN (SELECT order_id, SUM(amount_pence) AS paid
                 FROM payments GROUP BY order_id) q ON q.order_id = s.order_id)
        """).fetchone()


def main():
    shop = make_shop()

    print("1. Reconcile the star with the source")
    for fault in [None, *FAULTS]:
        db = load_sqlite(shop)
        build_star(db, fault)
        print(fault or "correct build", reconcile(db))

    db = load_sqlite(shop)
    build_star(db)
    print("2. One definition, several groupings")
    for by in [None, "city", "category", "month"]:
        for name in METRICS:
            print(name, by, query_metric(db, name, by))

    print("3. Two fact tables: joined directly, then added up first")
    print(fan_out(db))

    print("4. Shipping of 500 pence per order, split over its lines")
    lines = {}
    for order_id, amount in db.execute(
            "SELECT order_id, amount_pence FROM fct_order_items ORDER BY order_id, line_no"):
        lines.setdefault(order_id, []).append(amount)
    split = sum(sum(allocate(500, amounts)) for amounts in lines.values())
    naive = sum(round(500 * a / sum(amounts)) for amounts in lines.values() for a in amounts)
    print("charged", 500 * len(lines), "split", split, "rounded one by one", naive)


if __name__ == "__main__":
    main()
