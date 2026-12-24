"""A year of Spendlog for 200 people, and four ways to read a month, for lesson 1.38.

Run one part:   uv run --with "fastapi[standard]" --with pytest code/slow_service_lab.py percentiles
                (the others are: parts, ways, plan, writes, line, load, clean)
Run the tests:  uv run --with "fastapi[standard]" --with pytest pytest code/slow_service_lab.py

The first part that needs the year builds it once, in a temporary folder, and prints where.
"clean" deletes it. FastAPI and pytest are needed only because service_db_lab.py imports them.
All parts and tests were tried on Python 3.13. No web server runs here: the part "load" calls the
functions from several threads, so it leaves out the network and the web framework.
"""

import cProfile
import json
import math
import os
import pstats
import random
import sqlite3
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from service_db_lab import MIGRATIONS, connect, count_statements, migrate, month_range, roll_back
from spendlog_core import Entry, format_cents

YEAR = Path(tempfile.gettempdir()) / "spendlog-slow-lab" / "year.db"
MONTH = "2026-03"
CATEGORIES = ["food", "food", "food", "transport", "transport", "home", "fun"]

STATEMENTS = [
    *MIGRATIONS,
    "ALTER TABLE entry ADD COLUMN person TEXT NOT NULL DEFAULT ''",
    "CREATE INDEX entry_day ON entry (day)",
    "CREATE INDEX entry_person_day ON entry (person, day)",
    """CREATE TABLE month_total (
        month    TEXT NOT NULL,
        category TEXT NOT NULL,
        cents    INTEGER NOT NULL,
        PRIMARY KEY (month, category)
    ) STRICT""",
]


# --- The year -----------------------------------------------------------------


def make_year(path: Path, people: int = 200, per_day: int = 5, seed: int = 7) -> None:
    """Fill a new database with 365 days of made-up purchases."""
    rng = random.Random(seed)
    days = [(date(2026, 1, 1) + timedelta(days=number)).isoformat() for number in range(365)]
    rows = (
        (day, rng.choice(CATEGORIES), rng.randint(100, 5000), f"p{person:03d}")
        for day in days
        for person in range(1, people + 1)
        for _ in range(per_day)
    )
    with closing(connect(path)) as connection:
        migrate(connection, STATEMENTS)
        connection.execute("BEGIN IMMEDIATE")
        connection.executemany(
            "INSERT INTO entry (day, category, cents, person) VALUES (?, ?, ?, ?)", rows
        )
        recount(connection)
        connection.execute("COMMIT")


def open_year() -> sqlite3.Connection:
    """Open the year. Build it first if it is not there."""
    if not YEAR.exists():
        print(f"building {YEAR} ...")
        YEAR.parent.mkdir(exist_ok=True)
        unfinished = YEAR.with_name("unfinished.db")
        unfinished.unlink(missing_ok=True)
        make_year(unfinished)
        os.replace(unfinished, YEAR)  # a build that was stopped is never used
    return connect(YEAR)


# --- Four ways to the totals of a month ---------------------------------------


def load_all(connection: sqlite3.Connection, month: str) -> dict[str, int]:
    """As the service of Project 4 does it: every row becomes an Entry, then Python adds."""
    return add_up(make_entries(read_rows(connection)), month)


def this_month(connection: sqlite3.Connection, month: str) -> dict[str, int]:
    """The database finds the month and adds up."""
    return dict(connection.execute(HOUSE, month_range(month)))


def one_person(connection: sqlite3.Connection, month: str, person: str = "p017") -> dict[str, int]:
    """Another question: the totals of one person."""
    return dict(connection.execute(PERSON, (person, *month_range(month))))


def kept_sums(connection: sqlite3.Connection, month: str) -> dict[str, int]:
    """Read sums that were worked out before."""
    return dict(connection.execute(KEPT, (month,)))


HOUSE = "SELECT category, SUM(cents) FROM entry WHERE day >= ? AND day < ? GROUP BY category"
HOUSE_NO_INDEX = HOUSE.replace("FROM entry", "FROM entry NOT INDEXED")
PERSON = """SELECT category, SUM(cents) FROM entry
            WHERE person = ? AND day >= ? AND day < ? GROUP BY category"""
KEPT = "SELECT category, cents FROM month_total WHERE month = ?"
WAYS = {
    "load all rows": load_all,
    "this month": this_month,
    "one person": one_person,
    "kept sums": kept_sums,
}


def read_rows(connection: sqlite3.Connection) -> list[tuple[str, str, int, str]]:
    return connection.execute("SELECT day, category, cents, note FROM entry ORDER BY id").fetchall()


def make_entries(rows: list[tuple[str, str, int, str]]) -> list[Entry]:
    return [Entry(date.fromisoformat(day), *rest) for day, *rest in rows]


def add_up(entries: list[Entry], month: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for entry in entries:
        if entry.day.isoformat()[:7] == month:
            result[entry.category] = result.get(entry.category, 0) + entry.cents
    return result


def rows_read(connection: sqlite3.Connection, name: str, month: str) -> int:
    """How many rows this way must visit, counted with a query of its own."""
    first, after = month_range(month)
    query, values = {
        "load all rows": ("SELECT COUNT(*) FROM entry", ()),
        "this month": ("SELECT COUNT(*) FROM entry WHERE day >= ? AND day < ?", (first, after)),
        "one person": (
            "SELECT COUNT(*) FROM entry WHERE person = 'p017' AND day >= ? AND day < ?",
            (first, after),
        ),
        "kept sums": ("SELECT COUNT(*) FROM month_total WHERE month = ?", (month,)),
    }[name]
    return connection.execute(query, values).fetchone()[0]


# --- Kept sums: the price ------------------------------------------------------


def add_with_sum(connection: sqlite3.Connection, entry: Entry, person: str) -> None:
    """Store the entry and correct the kept sum, in one transaction."""
    day = entry.day.isoformat()
    connection.execute("BEGIN IMMEDIATE")
    try:
        connection.execute(
            "INSERT INTO entry (day, category, cents, note, person) VALUES (?, ?, ?, ?, ?)",
            (day, entry.category, entry.cents, entry.note, person),
        )
        connection.execute(
            """INSERT INTO month_total (month, category, cents) VALUES (?, ?, ?)
               ON CONFLICT (month, category) DO UPDATE SET cents = cents + excluded.cents""",
            (day[:7], entry.category, entry.cents),
        )
        connection.execute("COMMIT")
    except BaseException:
        roll_back(connection)
        raise


COUNTED = """SELECT substr(day, 1, 7) AS month, category, SUM(cents) AS cents
             FROM entry GROUP BY 1, 2"""


def recount(connection: sqlite3.Connection) -> None:
    """Throw the kept sums away and count again. The caller holds the transaction."""
    connection.execute("DELETE FROM month_total")
    connection.execute(f"INSERT INTO month_total (month, category, cents) {COUNTED}")


def wrong_sums(connection: sqlite3.Connection) -> list[tuple[str, str]]:
    """Return month and category wherever the kept sum and the entries disagree."""
    kept = "SELECT month, category, cents FROM month_total"
    differ = f"""SELECT month, category FROM (SELECT * FROM ({COUNTED}) EXCEPT {kept})
                 UNION
                 SELECT month, category FROM (SELECT * FROM ({kept}) EXCEPT {COUNTED})"""
    return connection.execute(differ).fetchall()


# --- Numbers -------------------------------------------------------------------


def percentile(values: list[float], share: float) -> float:
    """Nearest rank: sort, and take the first value that this share does not exceed."""
    return sorted(values)[math.ceil(round(share * len(values), 9)) - 1]


def milliseconds(work: Callable[[], object]) -> float:
    start = time.perf_counter()
    work()
    return (time.perf_counter() - start) * 1000


def plan(connection: sqlite3.Connection, query: str) -> list[str]:
    """What SQLite would do for this query. The values do not matter, so we send none."""
    values = [None] * query.count("?")
    return [row[3] for row in connection.execute(f"EXPLAIN QUERY PLAN {query}", values)]


def line(arrivals: float, seconds: float, minutes: float) -> tuple[float, float]:
    """One worker. Return its busy share, and how many wait at the end if they come evenly."""
    growth = arrivals - 1 / seconds
    return arrivals * seconds, max(0.0, growth * minutes * 60)


# --- The parts of the lab ------------------------------------------------------


def show_percentiles() -> None:
    times = [40.0] * 17 + [900.0] * 2 + [3000.0]
    print(f"mean {sum(times) / len(times):.0f} ms")
    for share in (0.5, 0.95, 1.0):
        print(f"p{share * 100:.0f} {percentile(times, share):.0f} ms")


def request_parts() -> dict[str, float]:
    """Milliseconds of each part of one request that loads everything."""
    parts: dict[str, float] = {}

    def timed(name: str, work: Callable[[], object]) -> object:
        start = time.perf_counter()
        result = work()
        parts[name] = (time.perf_counter() - start) * 1000
        return result

    with closing(open_year()) as connection:
        read_rows(connection)  # warm up: the file is now in memory
        rows = timed("read the rows", lambda: read_rows(connection))
        entries = timed("make the objects", lambda: make_entries(rows))
        totals = timed("add up", lambda: add_up(entries, MONTH))
        timed(
            "write the answer",
            lambda: json.dumps({name: format_cents(cents) for name, cents in totals.items()}),
        )
    return parts


def show_parts() -> None:
    parts = request_parts()
    whole = sum(parts.values())
    for name, ms in parts.items():
        rest = whole - ms
        print(f"{name:<18}{ms:8.1f} ms   without it: {rest:8.1f} ms, {whole / rest:.1f} times faster")
    with closing(open_year()) as connection, cProfile.Profile() as profile:
        load_all(connection, MONTH)
    pstats.Stats(profile).sort_stats("tottime").print_stats(8)


def show_ways() -> None:
    with closing(open_year()) as connection:
        answers = {name: way(connection, MONTH) for name, way in WAYS.items()}  # also warms up
        for name, way in WAYS.items():
            times = [milliseconds(lambda way=way: way(connection, MONTH)) for _ in range(5)]
            print(
                f"{name:<15}{rows_read(connection, name, MONTH):>8} rows"
                f"{percentile(times, 0.5):>10.2f} ms (p50 of 5)"
            )
        same = answers["load all rows"] == answers["this month"] == answers["kept sums"]
        print("the three totals of the house are equal:", same)
        by_hand: dict[str, int] = {}
        for day, category, cents, person in connection.execute(
            "SELECT day, category, cents, person FROM entry"
        ):
            if person == "p017" and day.startswith(MONTH):
                by_hand[category] = by_hand.get(category, 0) + cents
        print("the personal totals equal a plain loop:", answers["one person"] == by_hand)
        print("kept sums that disagree with the entries:", wrong_sums(connection) or "none")


def show_plan() -> None:
    queries = {
        "this month, index forbidden": HOUSE_NO_INDEX,
        "this month": HOUSE,
        "one person": PERSON,
        "kept sums": KEPT,
    }
    with closing(open_year()) as connection:
        for name, query in queries.items():
            print(name)
            for step in plan(connection, query):
                print("   ", step)


def show_writes(count: int = 20_000) -> None:
    """Time the same inserts with fewer and more things to keep up to date. Nothing is kept."""
    rng = random.Random(1)
    rows = [
        (
            f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            rng.choice(CATEGORIES),
            rng.randint(100, 5000),
            f"p{rng.randint(1, 200):03d}",
        )
        for _ in range(count)
    ]
    insert = "INSERT INTO entry (day, category, cents, person) VALUES (?, ?, ?, ?)"
    keep = "UPDATE month_total SET cents = cents + ? WHERE month = ? AND category = ?"
    sums = [(cents, day[:7], category) for day, category, cents, _ in rows]
    no_index = ["DROP INDEX entry_day", "DROP INDEX entry_person_day"]
    cases = [
        ("no index", no_index, False),
        ("one index", no_index[:1], False),
        ("two indexes", [], False),
        ("two indexes, kept sums", [], True),
    ]
    with closing(open_year()) as connection:
        for name, before, with_sums in cases:
            connection.execute("BEGIN IMMEDIATE")
            try:
                for statement in before:
                    connection.execute(statement)
                ms = milliseconds(lambda: connection.executemany(insert, rows))
                if with_sums:
                    ms += milliseconds(lambda: connection.executemany(keep, sums))
            finally:
                roll_back(connection)
            print(f"{name:<24}{ms:8.1f} ms for {count} entries")


def show_line() -> None:
    for name, per_hour in (("a normal hour", 1_000), ("the first of the month", 10_000)):
        for seconds in (0.8, 0.02):
            busy, waiting = line(per_hour / 3600, seconds, minutes=10)
            print(
                f"{name}, {seconds * 1000:.0f} ms each: asks for {busy:.0%} of one worker, "
                f"{waiting:.0f} waiting after 10 minutes"
            )


def show_load(threads: int = 4, each: int = 5) -> None:
    """Several clients at once. Every request opens a connection of its own, as the service does."""
    open_year().close()
    people = [f"p{number:03d}" for number in range(1, 201)]

    def request(name: str, number: int) -> float:
        def work() -> None:
            with closing(connect(YEAR)) as connection:
                if name == "one person":
                    one_person(connection, MONTH, people[number * 7 % len(people)])
                else:
                    WAYS[name](connection, MONTH)

        return milliseconds(work)

    print(f"{threads} clients at once, {threads * each} requests for each way")
    for name in WAYS:
        request(name, 0)  # warm up, not counted
        alone = percentile([request(name, number) for number in range(3)], 0.5)
        with ThreadPoolExecutor(threads) as pool:
            start = time.perf_counter()
            calls = [pool.submit(request, name, number) for number in range(threads * each)]
            times = [call.result() for call in calls]
            seconds = time.perf_counter() - start
        print(
            f"{name:<15} alone {alone:8.1f}   p50 {percentile(times, 0.5):8.1f}"
            f"   p95 {percentile(times, 0.95):8.1f} ms   {len(times) / seconds:8.1f} per second"
        )


def show_clean() -> None:
    for path in (YEAR, YEAR.with_name("unfinished.db")):
        path.unlink(missing_ok=True)
    if YEAR.parent.exists():
        YEAR.parent.rmdir()
    print("the year is deleted")


# --- Tests ----------------------------------------------------------------------


def small_year(folder: Path) -> Path:
    path = folder / "year.db"
    make_year(path, people=20, per_day=2)
    return path


def test_nearest_rank() -> None:
    times = [40.0] * 17 + [900.0] * 2 + [3000.0]
    assert [percentile(times, share) for share in (0.5, 0.95, 1)] == [40, 900, 3000]
    assert percentile(list(range(1, 101)), 0.55) == 55


def test_the_ways_agree(tmp_path: Path) -> None:
    with closing(connect(small_year(tmp_path))) as connection:
        house = load_all(connection, MONTH)
        assert len(house) == 4
        assert this_month(connection, MONTH) == house == kept_sums(connection, MONTH)
        people = [one_person(connection, MONTH, f"p{number:03d}") for number in range(1, 21)]
        assert sum(sum(one.values()) for one in people) == sum(house.values())
        assert rows_read(connection, "one person", MONTH) == 2 * 31


def test_the_personal_totals_stay_cheap(tmp_path: Path) -> None:
    """Guards the speed without a clock: one statement, and no walk through the whole table."""
    with closing(connect(small_year(tmp_path))) as connection:
        assert count_statements(connection, lambda: one_person(connection, MONTH)) == 1
        steps = plan(connection, PERSON)
        assert any(step.startswith("SEARCH entry") for step in steps)
        assert not any(step.startswith("SCAN entry") for step in steps)
        assert any(step.startswith("SCAN entry") for step in plan(connection, HOUSE_NO_INDEX))


def test_kept_sums_can_drift_and_be_repaired(tmp_path: Path) -> None:
    with closing(connect(small_year(tmp_path))) as connection:
        add_with_sum(connection, Entry(date(2026, 3, 21), "food", 300, "tea"), "p001")
        add_with_sum(connection, Entry(date(2027, 1, 1), "food", 300, "tea"), "p001")
        assert wrong_sums(connection) == []
        connection.execute("UPDATE entry SET cents = cents + 1 WHERE id = 1")  # forgets the sum
        assert len(wrong_sums(connection)) == 1
        connection.execute("DELETE FROM month_total WHERE month = '2027-01'")
        assert len(wrong_sums(connection)) == 2
        recount(connection)
        assert wrong_sums(connection) == []


def test_the_line() -> None:
    busy, waiting = line(10_000 / 3600, 0.8, minutes=10)
    assert (round(busy, 2), round(waiting)) == (2.22, 917)
    assert line(10_000 / 3600, 0.02, minutes=10)[1] == 0


PARTS = {
    "percentiles": show_percentiles,
    "parts": show_parts,
    "ways": show_ways,
    "plan": show_plan,
    "writes": show_writes,
    "line": show_line,
    "load": show_load,
    "clean": show_clean,
}


def main() -> None:
    part = sys.argv[1] if len(sys.argv) > 1 else "percentiles"
    if part not in PARTS:
        sys.exit(f"use one of: {', '.join(PARTS)}")
    PARTS[part]()


if __name__ == "__main__":
    main()
