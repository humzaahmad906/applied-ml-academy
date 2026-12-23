"""The full lab has not been run yet; only the small functions were checked on toy input.

Lesson 3.17. Three experiments on data for Mossgate Plants:
1. one folder per day, read with and without a filter on the day
2. a shuffle in one process that counts the records it moves
3. the rows moved by a broadcast join and by a shuffle join

    python code/shuffle_lab.py            # standard library only
    python code/shuffle_lab.py --duckdb   # adds the DuckDB part, needs duckdb
"""
import argparse
import csv
import random
import tempfile
import zlib
from collections import defaultdict
from pathlib import Path

from shop_data import make_shop


# ---------- 1. Partition pruning ----------

def write_days(rows, folder, day="ordered_on"):
    """Write one folder per day. The day goes in the folder name, not in the file."""
    by_day = defaultdict(list)
    for row in rows:
        by_day[row[day]].append(row)
    for value, day_rows in by_day.items():
        path = Path(folder) / f"{day}={value}" / "data.csv"
        path.parent.mkdir(parents=True)
        columns = [name for name in day_rows[0] if name != day]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(day_rows)
    return len(by_day)


def read_days(folder, first=None, last=None):
    """Return rows, files opened and bytes read. Values come back as text."""
    rows, files, size = [], 0, 0
    for path in sorted(Path(folder).glob("*=*/data.csv")):
        day, value = path.parent.name.split("=", 1)
        if (first and value < first) or (last and value > last):
            continue                       # decided from the name: nothing is opened
        files += 1
        size += path.stat().st_size
        with open(path, newline="", encoding="utf-8") as f:
            rows += [{day: value, **row} for row in csv.DictReader(f)]
    return rows, files, size


# ---------- 2. The shuffle ----------

def deal(rows, workers):
    """Hand out rows in blocks, the way files are handed to workers."""
    size = -(-len(rows) // workers)
    return [rows[i * size:(i + 1) * size] for i in range(workers)]


def owner(key, workers):
    """The worker that must receive this key. The same answer in every process."""
    return zlib.crc32(repr(key).encode()) % workers


def shuffle(outboxes, workers, route=owner):
    """Send (key, value) records to their owners. Return inboxes, moved, loads."""
    inboxes = [[] for _ in range(workers)]
    for outbox in outboxes:
        for key, value in outbox:
            inboxes[route(key, workers)].append((key, value))
    loads = [len(inbox) for inbox in inboxes]
    return inboxes, sum(loads), loads


def add_up(records):
    totals = defaultdict(int)
    for key, value in records:
        totals[key] += value
    return list(totals.items())


def shuffled_sum(chunks, workers, local=False, route=owner):
    """Sum per key. local=True adds up inside each chunk before anything moves."""
    if local:
        chunks = [add_up(chunk) for chunk in chunks]
    inboxes, moved, loads = shuffle(chunks, workers, route)
    result = dict(pair for inbox in inboxes for pair in add_up(inbox))
    return result, moved, loads


def shuffled_distinct(chunks, workers, local=False, route=owner):
    """Count different values per key. Locally we may only drop repeats."""
    if local:
        chunks = [list(dict.fromkeys(chunk)) for chunk in chunks]
    inboxes, moved, loads = shuffle(chunks, workers, route)
    seen = defaultdict(set)
    for inbox in inboxes:
        for key, value in inbox:
            seen[key].add(value)
    return {key: len(values) for key, values in seen.items()}, moved, loads


def split_key_sum(chunks, workers, hot, parts):
    """Spread the hot keys over several workers, then join the partial sums."""
    turn = 0
    outboxes = []
    for chunk in chunks:
        outbox = []
        for key, value in chunk:
            part = 0
            if key in hot:
                part, turn = turn % parts, turn + 1
            outbox.append(((key, part), value))
        outboxes.append(outbox)

    def route(key_part, n):
        key, part = key_part
        return (owner(key, n) + part) % n

    inboxes, moved, loads = shuffle(outboxes, workers, route)
    partial = [[(key, v) for (key, _), v in add_up(inbox)] for inbox in inboxes]
    result, moved_again, _ = shuffled_sum(partial, workers)
    return result, moved + moved_again, loads


# ---------- 3. Two ways to join ----------

def join_moves(big, small, key, workers):
    """Join on key both ways. Rows already on the right worker are not counted."""
    big_chunks, small_chunks = deal(big, workers), deal(small, workers)

    broadcast = len(small) * (workers - 1)   # every row must reach the others
    table = {row[key]: row for row in small}
    joined_broadcast = [{**row, **table[row[key]]}
                        for chunk in big_chunks for row in chunk if row[key] in table]

    moved = 0
    big_in = [[] for _ in range(workers)]
    small_in = [{} for _ in range(workers)]
    for home, chunk in enumerate(big_chunks):
        for row in chunk:
            to = owner(row[key], workers)
            moved += to != home
            big_in[to].append(row)
    for home, chunk in enumerate(small_chunks):
        for row in chunk:
            to = owner(row[key], workers)
            moved += to != home
            small_in[to][row[key]] = row
    joined_shuffle = [{**row, **small_in[w][row[key]]}
                      for w in range(workers) for row in big_in[w]
                      if row[key] in small_in[w]]
    return joined_broadcast, broadcast, joined_shuffle, moved


# ---------- The lab ----------

def skewed_sales(n, hot_share, seed=7):
    """(shop, pence, customer) rows in which one invented shop has hot_share of all rows."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        shop = "web" if rng.random() < hot_share else f"shop-{rng.randrange(200)}"
        rows.append((shop, rng.randrange(300, 6000), rng.randrange(n // 4)))
    return rows


def pruning_lab(orders, folder):
    write_days(orders, folder)
    first, last = "2026-03-01", "2026-03-07"
    everything, files, size = read_days(folder)
    late_filter = [r for r in everything if first <= r["ordered_on"] <= last]
    print("filter after reading:", files, "files", size, "bytes")
    early_filter, files, size = read_days(folder, first, last)
    print("filter on the folder:", files, "files", size, "bytes")
    if late_filter != early_filter:
        raise AssertionError("pruning changed the answer")


def shuffle_lab(workers=8):
    for hot_share in (0.0, 0.5, 0.9):
        rows = skewed_sales(80_000, hot_share)
        money = deal([(shop, pence) for shop, pence, _ in rows], workers)
        people = deal([(shop, customer) for shop, _, customer in rows], workers)
        truth = dict(add_up((shop, pence) for shop, pence, _ in rows))
        sums = {
            "sum, plain": shuffled_sum(money, workers),
            "sum, local first": shuffled_sum(money, workers, local=True),
            "sum, hot key split": split_key_sum(money, workers, {"web"}, workers),
        }
        for name, (result, moved, loads) in sums.items():
            if result != truth:
                raise AssertionError(f"{name} is wrong")
            print(hot_share, name, "moved", moved, "largest load", max(loads))
        plain = shuffled_distinct(people, workers)
        local = shuffled_distinct(people, workers, local=True)
        if plain[0] != local[0]:
            raise AssertionError("distinct counts differ")
        for name, (_, moved, loads) in (("plain", plain), ("local first", local)):
            print(hot_share, "distinct,", name, "moved", moved, "largest load", max(loads))


def join_lab(shop):
    for workers in (2, 8, 32):
        for small in ("products", "customers"):
            key = {"products": "product_id", "customers": "customer_id"}[small]
            big = shop["order_items"] if small == "products" else shop["orders"]
            a, broadcast, b, shuffled = join_moves(big, shop[small], key, workers)
            if sorted(map(repr, a)) != sorted(map(repr, b)):
                raise AssertionError("the two joins differ")
            print(workers, "workers,", small, "broadcast", broadcast, "shuffle", shuffled)


def duckdb_lab(orders, folder):
    import duckdb

    flat, parts = Path(folder) / "orders.csv", Path(folder) / "parts"
    with open(flat, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(orders[0]))
        writer.writeheader()
        writer.writerows(orders)
    db = duckdb.connect()
    db.execute(f"""COPY (SELECT * FROM read_csv('{flat}'))
                   TO '{parts}' (FORMAT parquet, PARTITION_BY (ordered_on))""")
    source = f"read_parquet('{parts}/*/*.parquet', hive_partitioning = true)"
    filters = {
        "none": "true",
        "plain range": "ordered_on BETWEEN DATE '2026-03-01' AND DATE '2026-03-07'",
        "function on the day": "strftime(ordered_on, '%Y-%m-%d') "
                               "BETWEEN '2026-03-01' AND '2026-03-07'",
        "other column": "status = 'cancelled'",
    }
    for name, where in filters.items():
        plan = db.execute(
            f"EXPLAIN ANALYZE SELECT count(*) FROM {source} WHERE {where}").fetchall()
        print(f"--- {name}")
        print(plan[0][1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duckdb", action="store_true")
    args = parser.parse_args()
    shop = make_shop()
    with tempfile.TemporaryDirectory() as folder:
        pruning_lab(shop["orders"], folder)
    shuffle_lab()
    join_lab(shop)
    if args.duckdb:
        with tempfile.TemporaryDirectory() as folder:
            duckdb_lab(shop["orders"], folder)


if __name__ == "__main__":
    main()
