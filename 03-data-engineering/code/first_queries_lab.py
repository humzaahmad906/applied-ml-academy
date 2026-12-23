"""Lab for lesson 3.1. Run at full size on 23 December 2026; the lesson quotes no results.

Part 1 builds WHERE with True, False and unknown, and checks it against SQLite.
Part 2 counts cities in a dirty export. Part 3 pages through orders with and
without a tie-breaker. Part 4 shows bound parameters and loose types.
"""
import random
import sqlite3

from shop_data import TINY, load_sqlite, make_dirty, make_shop


# ---------- 1. WHERE with three truth values ----------
def equal(a, b):
    return None if a is None or b is None else a == b


def negate(a):
    return None if a is None else not a


def both(a, b):
    if a is False or b is False:
        return False
    if a is None or b is None:
        return None
    return True


def either(a, b):
    return negate(both(negate(a), negate(b)))


def where(rows, test):
    """Keep a row only when the test is True. False and None are both dropped."""
    return [row for row in rows if test(row) is True]


CITY_TESTS = {
    "city = 'London'": lambda r: equal(r["city"], "London"),
    "city <> 'London'": lambda r: negate(equal(r["city"], "London")),
    "city = 'London' OR city <> 'London'": lambda r: either(
        equal(r["city"], "London"), negate(equal(r["city"], "London"))),
    "city IS NULL": lambda r: r["city"] is None,
    "city <> 'London' OR city IS NULL": lambda r: either(
        negate(equal(r["city"], "London")), r["city"] is None),
}


def check_truth_tables(db):
    """Compare our AND and OR with SQLite on all nine pairs."""
    for a in (True, False, None):
        for b in (True, False, None):
            theirs = db.execute("SELECT ? AND ?, ? OR ?", (a, b, a, b)).fetchone()
            ours = (both(a, b), either(a, b))
            assert ours == theirs, (a, b, ours, theirs)     # True == 1 and False == 0


def check_filters(db, customers):
    """Compare each filter with SQLite and return how many rows it keeps."""
    kept = {}
    for sql, test in CITY_TESTS.items():
        ours = [r["customer_id"] for r in where(customers, test)]
        query = f"SELECT customer_id FROM customers WHERE {sql} ORDER BY customer_id"
        theirs = [row[0] for row in db.execute(query)]
        assert sorted(ours) == theirs, sql
        kept[sql] = len(ours)
    return kept


# ---------- 2. How many cities? ----------
def count_cities(db):
    return db.execute("""
        SELECT COUNT(DISTINCT city),
               COUNT(DISTINCT LOWER(TRIM(city))),
               COUNT(*) - COUNT(city)
        FROM customers
    """).fetchone()


# ---------- 3. Paging ----------
def read_in_pages(orders, sort_by, page_size, seed=7):
    """Read every page, storing the rows in a new order before each page.

    The new order stands in for a database that changes its plan or its files
    between two requests. Returns how many orders were never seen, and how many
    were seen more than once.
    """
    rng = random.Random(seed)
    rows = list(orders)
    seen = []
    for offset in range(0, len(rows), page_size):
        rng.shuffle(rows)
        db = load_sqlite({"orders": rows})
        page = db.execute(
            f"SELECT order_id FROM orders ORDER BY {sort_by} LIMIT ? OFFSET ?",
            (page_size, offset))
        seen += [row[0] for row in page]
        db.close()
    return len(rows) - len(set(seen)), len(seen) - len(set(seen))


# ---------- 4. Parameters and loose types ----------
def find_customer(db, name):
    return db.execute(
        "SELECT customer_id, name FROM customers WHERE name = ?", (name,)).fetchall()


def loose_types():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE p (price_pence INTEGER)")
    db.executemany("INSERT INTO p VALUES (?)", [(1200,), ("1200",), ("12.50",), ("£12",)])
    return db.execute(
        "SELECT price_pence, typeof(price_pence), price_pence > 1000 FROM p").fetchall()


def main(n_customers=500, n_orders=5000):
    tiny = load_sqlite(TINY)
    check_truth_tables(tiny)
    print("TINY, rows kept:", check_filters(tiny, TINY["customers"]))

    dirty, _ = make_dirty(make_shop(n_customers, n_orders))
    db = load_sqlite(dirty)
    print("dirty shop, rows kept:", check_filters(db, dirty["customers"]))

    raw, cleaned, missing = count_cities(db)
    print(f"cities as typed: {raw}, after TRIM and LOWER: {cleaned}, without a city: {missing}")

    orders = make_shop(n_customers, min(n_orders, 1000))["orders"]
    for sort_by in ("ordered_on", "ordered_on, order_id"):
        never, repeated = read_in_pages(orders, sort_by, page_size=50)
        print(f"ORDER BY {sort_by}: never seen {never}, seen again {repeated}")

    print("odd name:", find_customer(tiny, "x' OR '1' = '1"))
    print("loose types:", loose_types())


if __name__ == "__main__":
    main()
