"""Lab for lesson 3.26: three joins with step counters, then real query plans.

Run at full size on 23 December 2026 without the DuckDB part, which has never been run.
"""
import importlib.util
import random
import sqlite3
from collections import defaultdict

from shop_data import TINY, load_sqlite, make_shop


# ---------- 1. Three inner joins ----------
# Each one returns (pairs, steps). A NULL key (None) never matches.
def nested_loop_join(left, right, key):
    pairs, steps = [], {"comparisons": 0}
    for a in left:
        for b in right:
            steps["comparisons"] += 1
            if a[key] is not None and a[key] == b[key]:
                pairs.append((a, b))
    return pairs, steps


def hash_join(build, probe, key):
    """Put the build side, which should be the smaller one, in a dictionary."""
    pairs, steps = [], {"inserts": 0, "lookups": 0}
    table = defaultdict(list)
    for a in build:
        if a[key] is not None:
            steps["inserts"] += 1
            table[a[key]].append(a)
    for b in probe:
        if b[key] is not None:
            steps["lookups"] += 1
            for a in table.get(b[key], ()):
                pairs.append((a, b))
    return pairs, steps


def merge_join(left, right, key):
    """Sort both sides, then walk down them together."""
    left = sorted((a for a in left if a[key] is not None), key=lambda a: a[key])
    right = sorted((b for b in right if b[key] is not None), key=lambda b: b[key])
    pairs, steps = [], {"sorted_rows": len(left) + len(right), "comparisons": 0}
    i = j = 0
    while i < len(left) and j < len(right):
        steps["comparisons"] += 1
        a, b = left[i][key], right[j][key]
        if a < b:
            i += 1
        elif a > b:
            j += 1
        else:                                   # equal: pair up the two whole groups
            i_end, j_end = i, j
            while i_end < len(left) and left[i_end][key] == a:
                i_end += 1
            while j_end < len(right) and right[j_end][key] == a:
                j_end += 1
            pairs += [(x, y) for x in left[i:i_end] for y in right[j:j_end]]
            i, j = i_end, j_end
    return pairs, steps


def partitioned_hash_join(build, probe, key, parts):
    """Hash join in pieces. The lists stand in for files on disk. Integer keys only."""
    build_parts = [[] for _ in range(parts)]
    probe_parts = [[] for _ in range(parts)]
    for rows, target in ((build, build_parts), (probe, probe_parts)):
        for row in rows:
            if row[key] is not None:
                target[row[key] % parts].append(row)
    pairs = []
    for b, p in zip(build_parts, probe_parts):
        pairs += hash_join(b, p, key)[0]
    return pairs, {"largest_build_part": max(len(b) for b in build_parts)}


# ---------- 2. Do they agree? ----------
def as_multiset(pairs):
    return sorted(repr((sorted(a.items()), sorted(b.items()))) for a, b in pairs)


def check_joins(rounds=200, seed=7):
    rng = random.Random(seed)
    for _ in range(rounds):
        # Few different keys, so both sides repeat them, plus some NULLs.
        left, right = [[{"k": rng.choice([None, 0, 1, 2, 3, 4]), side: i}
                        for i in range(rng.randrange(12))] for side in ("a", "b")]
        truth = as_multiset(nested_loop_join(left, right, "k")[0])
        assert as_multiset(hash_join(left, right, "k")[0]) == truth
        assert as_multiset(merge_join(left, right, "k")[0]) == truth
        assert as_multiset(partitioned_hash_join(left, right, "k", 3)[0]) == truth


def count_steps(shop, name):
    print(f"\n{name}")
    for join in (nested_loop_join, hash_join, merge_join):
        pairs, steps = join(shop["customers"], shop["orders"], "customer_id")
        print(f"  {join.__name__:<18} rows {len(pairs):,}  {steps}")


# ---------- 3. Plans in SQLite ----------
JOIN = ("SELECT c.name, o.order_id FROM orders AS o"
        " JOIN customers AS c ON c.customer_id = o.customer_id")


def show_plan(db, title, sql):
    print(f"\n{title}")
    for row in db.execute("EXPLAIN QUERY PLAN " + sql):
        print("  ->", row[3])


def sqlite_plans(shop):
    db = load_sqlite(shop)
    show_plan(db, "No index", JOIN)
    db.execute("PRAGMA automatic_index = OFF")
    show_plan(db, "No index, and no temporary one allowed", JOIN)
    db.execute("PRAGMA automatic_index = ON")
    db.execute("CREATE UNIQUE INDEX customers_id ON customers(customer_id)")
    db.execute("CREATE INDEX orders_customer ON orders(customer_id)")
    db.execute("ANALYZE")
    show_plan(db, "Both join columns indexed", JOIN)
    show_plan(db, "The same, for one customer", JOIN + " WHERE c.customer_id = 7")


# ---------- 4. Two filters that always go together ----------
def correlated_filters(n=100_000, seed=7):
    """Ten depots, each in its own region: knowing the depot gives the region."""
    rng = random.Random(seed)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE parcels (parcel_id INTEGER, depot INTEGER, region INTEGER)")
    depots = [rng.randrange(10) for _ in range(n)]
    db.executemany("INSERT INTO parcels VALUES (?, ?, ?)",
                   [(i, d, 100 + d) for i, d in enumerate(depots)])
    db.execute("CREATE INDEX by_depot ON parcels(depot)")
    db.execute("CREATE INDEX by_region ON parcels(region)")
    db.execute("CREATE INDEX by_both ON parcels(depot, region)")
    db.execute("ANALYZE")

    def share(sql):
        return db.execute(f"SELECT count(*) FROM parcels WHERE {sql}").fetchone()[0] / n

    depot, region = share("depot = 3"), share("region = 103")
    print(f"\ndepot {depot:.3f}  region {region:.3f}  multiplied {depot * region:.4f}"
          f"  true {share('depot = 3 AND region = 103'):.3f}")
    for name, stat in db.execute("SELECT idx, stat FROM sqlite_stat1 ORDER BY idx"):
        print(f"  {name:<10} {stat}")


# ---------- 5. Plans in DuckDB ----------
def duckdb_plans(shop):
    if importlib.util.find_spec("duckdb") is None:
        print("\nDuckDB is not installed, so this part is skipped: pip install duckdb")
        return
    import duckdb

    db = duckdb.connect()
    db.execute("CREATE TABLE customers (customer_id INTEGER, name VARCHAR, city VARCHAR)")
    db.execute("CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, status VARCHAR)")
    # Fine for a few thousand rows. For large data, let DuckDB read a file.
    db.executemany("INSERT INTO customers VALUES (?, ?, ?)",
                   [(c["customer_id"], c["name"], c["city"]) for c in shop["customers"]])
    db.executemany("INSERT INTO orders VALUES (?, ?, ?)",
                   [(o["order_id"], o["customer_id"], o["status"]) for o in shop["orders"]])
    query = JOIN + " WHERE c.city = 'Leeds' AND o.status = 'paid'"
    for command in ("EXPLAIN", "EXPLAIN ANALYZE"):
        print(f"\nDuckDB {command}")
        for row in db.execute(f"{command} {query}").fetchall():
            print(row[-1])


def main():
    check_joins()
    print("The four joins agree.")
    count_steps(TINY, "TINY")
    shop = make_shop()
    count_steps(shop, "500 customers, 5,000 orders")
    sqlite_plans(shop)
    correlated_filters()
    duckdb_plans(shop)


if __name__ == "__main__":
    main()
