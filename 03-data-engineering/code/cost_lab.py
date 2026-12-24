"""Lab for lesson 3.39: split a query bill and rank the savings. Run with seeds 1 to 6 on 24 December 2026; the lesson quotes no results.

The query log is invented, with three planted wastes. Prices, day rates and days
of work are inputs, not facts. Needs only Python.

    python code/cost_lab.py                     the bill, answers hidden
    python code/cost_lab.py --answer            the planted wastes and the ranking
    python code/cost_lab.py --answer --rate 800 --seed 3
"""
import argparse
import math
import random
import re
from collections import defaultdict

GIB = 1024 ** 3
TIB = 1024 ** 4
PRICE = 6.25                # dollars per TiB, from lesson 3.29
DAYS = 30


# ---------- 1. Read a log ----------
def query_shape(sql):
    """The same text for queries that differ only in numbers, texts, comments and spaces."""
    parts = re.split(r"('(?:[^']|'')*')", sql)              # odd places hold the quoted texts
    plain = "?".join(re.sub(r"--[^\n]*", " ", part) for part in parts[::2])
    plain = re.sub(r"\b\d+(\.\d+)?\b", "?", plain)
    plain = re.sub(r"\(\s*\?(\s*,\s*\?)+\s*\)", "(?)", plain)  # lists of any length are one shape
    return " ".join(plain.lower().split())


def dollars(n_bytes, price=PRICE):
    return n_bytes / TIB * price


def cost_by(log, key, price=PRICE):
    """Dollars per value of `key`, largest first. `key` is a column name or a function of a row."""
    pick = key if callable(key) else lambda row: row[key]
    totals = defaultdict(int)
    for row in log:
        totals[pick(row)] += row["bytes"]
    return sorted(((name, dollars(n, price)) for name, n in totals.items()), key=lambda x: -x[1])


def unused_tables(log, tables, days):
    """Tables that nobody has read in the last `days` days of the log.

    A read by a job that only builds another unused table does not count as a read.
    """
    last_day = max(row["day"] for row in log)
    recent = [row for row in log if row["day"] > last_day - days]
    unused = set()
    while True:
        read = {t for row in recent if row["writes"] not in unused for t in row["tables"]}
        found = set(tables) - read
        if found == unused:
            return sorted(unused)
        unused = found


# ---------- 2. What is a change worth? ----------
def saving(log, shape, times_a_day, share=1.0, price=PRICE):
    """Dollars saved a day if queries of `shape` run `times_a_day` and each reads `share` of today."""
    rows = [row for row in log if query_shape(row["text"]) == shape]
    if not rows:
        raise ValueError("no query has this shape")
    days = len({row["day"] for row in log})
    total = sum(row["bytes"] for row in rows)
    after = total / len(rows) * share * times_a_day
    return dollars(total / days - after, price)


def payback_days(days_of_work, day_rate, saving_a_day):
    if saving_a_day <= 0:
        return math.inf
    return days_of_work * day_rate / saving_a_day


# ---------- 3. Speed ----------
def critical_path(tasks, deps, minutes):
    """(minutes in total, the chain that decides it). `deps` maps a task to those it waits for."""
    done, before, open_tasks = {}, {}, list(tasks)
    while open_tasks:
        ready = [t for t in open_tasks if all(d in done for d in deps.get(t, []))]
        if not ready:
            raise ValueError(f"a circle or an unknown task: {open_tasks}")
        for task in ready:
            slowest = max(deps.get(task, []), key=done.get, default=None)
            before[task] = slowest
            done[task] = minutes[task] + (done[slowest] if slowest is not None else 0)
            open_tasks.remove(task)
    task = max(done, key=done.get)
    total, path = done[task], []
    while task is not None:
        path.append(task)
        task = before[task]
    return total, path[::-1]


# ---------- 4. An invented log ----------
BOARD = ("SELECT city, SUM(value_pence) FROM fct_orders "
         "WHERE ordered_on >= '{day}' GROUP BY city -- board")
CHECK = "SELECT COUNT(*), COUNT(DISTINCT event_id) FROM fct_scans"
PAIRS = "CREATE OR REPLACE TABLE plant_pairs AS SELECT a.product_id, b.product_id AS other FROM order_items a JOIN order_items b USING (order_id)"
REBUILD = "CREATE OR REPLACE TABLE fct_orders AS SELECT * FROM raw_orders JOIN raw_items USING (order_id)"
LOAD = "INSERT INTO fct_scans SELECT * FROM raw_scans WHERE landed_on = '{day}'"
UGLY = "SELECT * FROM (SELECT * FROM (SELECT * FROM small_targets)) t WHERE UPPER(TRIM(city)) IN ('LEEDS', 'YORK')"
BACKFILL = "INSERT INTO fct_scans SELECT * FROM raw_scans WHERE landed_on < '{day}'"
ADHOC = [
    "SELECT * FROM fct_orders WHERE order_id = {n}",
    "SELECT COUNT(*) FROM fct_scans WHERE order_id IN ({n}, {m})",
    "SELECT kind, AVG(value) FROM fct_scans WHERE event_time > '{day}' GROUP BY kind",
]
TABLES = ["raw_orders", "raw_items", "raw_scans", "order_items", "fct_orders", "fct_scans",
          "plant_pairs", "small_targets"]


def make_log(seed):
    """30 days of queries. Planted: a refresh far too often, a check that reads all, a table without readers."""
    rng = random.Random(seed)
    log = []
    refreshes = rng.choice([48, 96, 144])
    board, check, pairs = rng.uniform(45, 60), rng.uniform(80, 120), rng.uniform(380, 480)

    def add(day, user, text, tables, gib, seconds, scheduled, writes=None):
        size = gib * rng.uniform(0.97, 1.03)
        log.append({"day": day, "user": user, "tables": tables, "writes": writes,
                    "text": text.format(day=f"2026-06-{day + 1:02}", n=rng.randrange(1, 10 ** 6),
                                        m=rng.randrange(1, 10 ** 6)),
                    "bytes": round(size * GIB), "seconds": round(seconds * rng.uniform(0.8, 1.2)),
                    "scheduled": scheduled})

    odd_day = rng.randrange(8, 22)
    for day in range(DAYS):
        add(day, "pipeline", REBUILD, ["raw_orders", "raw_items"], 2000, 2400, True, "fct_orders")
        add(day, "pipeline", LOAD, ["raw_scans"], 12, 90, True, "fct_scans")
        add(day, "pipeline", PAIRS, ["order_items"], pairs, 700, True, "plant_pairs")
        add(day, "planning", UGLY, ["small_targets"], 1, 3600, True)
        for _ in range(refreshes):
            add(day, "dashboard", BOARD, ["fct_orders"], board, 9, True)
        for _ in range(24):
            add(day, "checks", CHECK, ["fct_scans"], check, 40, True)
        weekend = day % 7 in (5, 6)                          # 1 June 2026 is a Monday
        for _ in range(rng.randrange(2, 6) if weekend else rng.randrange(16, 28)):
            choice = rng.randrange(len(ADHOC))
            add(day, rng.choice(["analyst 1", "analyst 2", "analyst 3"]), ADHOC[choice],
                ["fct_orders" if choice == 0 else "fct_scans"], rng.uniform(4, 16), 60, False)
        if day == odd_day:                                   # one repair, not a daily cost
            add(day, "pipeline", BACKFILL, ["raw_scans"], 9000, 5000, False, "fct_scans")
    return log


# Name, query, times a day afterwards, share still read, days of work, days of upkeep a year.
IDEAS = [
    ("board: compute once after the load", BOARD, 1, 1.0, 2.0, 0),
    ("check: read the newest day only", CHECK, 24, 0.02, 1.0, 0),
    ("plant_pairs: ask, then stop the job", PAIRS, 0, 1.0, 0.5, 0),
    ("fct_orders: load only what changed", REBUILD, 1, 0.05, 6.0, 6),
    ("planning: rewrite the ugly query", UGLY, 1, 0.5, 1.0, 0),
]


def rank_ideas(log, rate, price=PRICE):
    rows = []
    for name, text, times, share, work, upkeep in IDEAS:
        a_day = saving(log, query_shape(text), times, share, price) - upkeep * rate / 365
        rows.append((name, a_day, payback_days(work, rate, a_day)))
    return sorted(rows, key=lambda row: row[2])


def close(a, b, by=0.005):
    return abs(a - b) <= by


def check_hand_sums():
    """The sums of the lesson. Stops the script if one is wrong."""
    day = {"board": 96 * 50, "rebuild": 2000, "check": 24 * 100, "analysts": 20 * 10}
    assert sum(day.values()) == 9400 and close(dollars(9400 * GIB), 57.37)
    assert close(day["board"] / 9400, 0.51) and close(day["rebuild"] / 9400, 0.21)
    board = dollars(95 * 50 * GIB)
    assert close(board, 28.99) and round(payback_days(2, 400, board)) == 28
    analysts = dollars(100 * GIB)
    assert close(analysts, 0.61) and round(payback_days(2, 400, analysts)) == 1311
    rebuild = dollars(2000 * GIB)
    assert close(rebuild, 12.21) and round(rebuild * 30) == 366
    year = dollars(1900 * GIB) * 365
    assert round(year) == 4233 and close(6 * 400 / (year - 6 * 400), 1.31)
    assert close(dollars(24 * 98 * GIB), 14.36)                                  # exercise 1
    assert close(dollars(200 * GIB) * 30, 36.62) and close(200 * 0.023, 4.60)
    assert close(200 * 90 * 0.023, 414) and close(200 * 7 * 0.023, 32.20)
    assert close(math.log(2) / math.log(1.1), 7.27) and close(math.log(1 / 0.8) / math.log(1.1), 2.34)
    assert dollars(200 * TIB) == 1250                                            # the default limit of a day
    assert close(3 * 4 * 1.1, 13.2) and close(4 * 3.1, 12.4)
    # Speed: the example, a faster short task, a faster long task, exercise 2.
    tasks, deps = ["a", "b", "c", "report"], {"report": ["a", "b", "c"]}
    times = {"a": 10, "b": 40, "c": 15, "report": 5}
    assert critical_path(tasks, deps, times) == (45, ["b", "report"])
    assert critical_path(tasks, deps, {**times, "c": 7.5})[0] == 45
    assert critical_path(tasks, deps, {**times, "b": 15})[0] == 20
    assert critical_path(tasks, deps, {**times, "b": 5})[0] == 20
    four = {"A": 20, "B": 35, "C": 50, "D": 10}
    waits = {"B": ["A"], "D": ["B", "C"]}
    assert critical_path("DCBA", waits, four) == (65, ["A", "B", "D"])
    assert critical_path("ABCD", waits, {**four, "B": 30})[0] == 60
    assert critical_path("ABCD", waits, {**four, "B": 10})[0] == 60
    assert critical_path("ABCD", waits, {**four, "D": 5})[0] == 60       # D is on every chain
    # Shapes and tables
    assert query_shape("SELECT * FROM t1 WHERE id = 7 -- mine") == query_shape("select *  from t1 where id = 12")
    assert query_shape("x IN ('it''s', 'b')") == query_shape("x IN (1, 2, 3)") == "x in (?)"
    assert query_shape("SELECT a FROM t1") != query_shape("SELECT a FROM t2")
    small = [{"day": 0, "tables": ["a"], "writes": "b"}, {"day": 0, "tables": ["b"], "writes": "c"},
             {"day": 0, "tables": ["d"], "writes": None}]
    assert unused_tables(small, ["a", "b", "c", "d"], 30) == ["a", "b", "c"]     # a chain with no reader


def main():
    parser = argparse.ArgumentParser(description="Split a query bill and rank the savings.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rate", type=float, default=400, help="dollars for a day of work")
    parser.add_argument("--price", type=float, default=PRICE, help="dollars per TiB read")
    parser.add_argument("--answer", action="store_true")
    args = parser.parse_args()
    check_hand_sums()
    log = make_log(args.seed)

    print(f"{len(log)} queries in {DAYS} days, {sum(c for _, c in cost_by(log, 'day', args.price)):.2f} dollars")
    print("\nby user")
    for name, cost in cost_by(log, "user", args.price):
        print(f"  {cost:9.2f}  {name}")
    print("\nby shape: dollars, runs, seconds each, text")
    for shape, cost in cost_by(log, lambda row: query_shape(row["text"]), args.price)[:10]:
        rows = [row for row in log if query_shape(row["text"]) == shape]
        seconds = sum(row["seconds"] for row in rows) / len(rows)
        print(f"  {cost:9.2f} {len(rows):5} {seconds:6.0f}  {shape[:78]}")
    print("\nthe three dearest days: day, dollars")
    for day, cost in cost_by(log, "day", args.price)[:3]:
        print(f"  {day + 1:3} {cost:9.2f}")
    if not args.answer:
        print("\nName the three largest savings that are worth the work. Then add --answer.")
        return
    print("\ntables without readers:", ", ".join(unused_tables(log, TABLES, DAYS)))
    print(f"\nideas at {args.rate:.0f} dollars a day: saved a day after upkeep, paid back in days")
    for name, a_day, days in rank_ideas(log, args.rate, args.price):
        verdict = "do it" if days <= 90 else "leave it"
        print(f"  {a_day:7.2f} {days:9.0f}  {verdict:9} {name}")


if __name__ == "__main__":
    main()
