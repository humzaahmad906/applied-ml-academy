"""Spendlog with a database behind the API, for lesson 1.32. Tried on Python 3.13: all parts and the tests in this file.

Run one part:   uv run --with "fastapi[standard]" --with pytest code/service_db_lab.py move
                (the others are: crash, restart, two, count)
Run the tests:  uv run --with "fastapi[standard]" --with pytest pytest code/service_db_lab.py

Needs Python 3.12 or newer, "fastapi[standard]" and pytest. SQLite comes with Python.
Every part works in a temporary folder and deletes it at the end. Not tried: the app behind a real uvicorn server.
"""

import multiprocessing
import sqlite3
import sys
import tempfile
from collections.abc import Callable, Iterable
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Annotated

import pytest
from fastapi import FastAPI, Header, Query, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from service_lab import EIGHT_LINES, EntryIn, EntryOut, TotalsOut
from spendlog_core import Entry, append_entry, format_cents, read_entries

# Never change a statement in this list. Add a new one at the end.
MIGRATIONS = [
    """CREATE TABLE entry (
        id       INTEGER PRIMARY KEY,
        day      TEXT NOT NULL,
        category TEXT NOT NULL CHECK (category <> ''),
        cents    INTEGER NOT NULL CHECK (cents > 0),
        note     TEXT NOT NULL DEFAULT ''
    ) STRICT""",
    """CREATE TABLE request_key (
        key      TEXT NOT NULL PRIMARY KEY,
        entry_id INTEGER NOT NULL REFERENCES entry (id)
    ) STRICT""",
]
CURRENCY = "ALTER TABLE entry ADD COLUMN currency TEXT NOT NULL DEFAULT 'EUR'"  # section 7


# --- Open the database and bring its tables up to date ----------------------


def connect(path: Path) -> sqlite3.Connection:
    """Open the file. We send BEGIN and COMMIT ourselves. Wait up to 10 seconds for a lock."""
    connection = sqlite3.connect(path, timeout=10, isolation_level=None)
    connection.execute("PRAGMA foreign_keys = ON")  # needed again for each connection
    return connection


def migrate(connection: sqlite3.Connection, statements: list[str] = MIGRATIONS) -> int:
    """Run the statements that this copy has not seen. Return how many were run."""
    done = 0
    while True:
        connection.execute("BEGIN IMMEDIATE")
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            missing = version < len(statements)
            if missing:
                connection.execute(statements[version])
                connection.execute(f"PRAGMA user_version = {version + 1}")
            connection.execute("COMMIT")
        except BaseException:
            roll_back(connection)
            raise
        if not missing:
            return done
        done += 1


def roll_back(connection: sqlite3.Connection) -> None:
    """Undo the open transaction. After some errors SQLite has already done it."""
    if connection.in_transaction:
        connection.execute("ROLLBACK")


# --- Write ------------------------------------------------------------------


class KeyReused(Exception):
    """The same idempotency key came with a different entry."""


class Stopped(Exception):
    """Stands for a crash."""


def keep_going(step: int) -> None:
    """The normal hook: do nothing."""


def insert(connection: sqlite3.Connection, entry: Entry) -> int:
    """Add one row and return its id."""
    cursor = connection.execute(
        "INSERT INTO entry (day, category, cents, note) VALUES (?, ?, ?, ?)",
        (entry.day.isoformat(), entry.category, entry.cents, entry.note),
    )
    return cursor.lastrowid


def stored_under(connection: sqlite3.Connection, key: str) -> Entry | None:
    """Return the entry that this key stored, or None if the key is new."""
    row = connection.execute(
        """SELECT entry.day, entry.category, entry.cents, entry.note
           FROM request_key JOIN entry ON entry.id = request_key.entry_id
           WHERE request_key.key = ?""",
        (key,),
    ).fetchone()
    return Entry(date.fromisoformat(row[0]), *row[1:]) if row else None


def add_entry(
    connection: sqlite3.Connection,
    entry: Entry,
    key: str | None = None,
    after: Callable[[int], None] = keep_going,
) -> bool:
    """Store the entry and its key together. Return False if this key had stored it before."""
    connection.execute("BEGIN IMMEDIATE")
    try:
        found = stored_under(connection, key) if key else None
        if found is None:
            entry_id = insert(connection, entry)
            after(1)
            if key:
                connection.execute(
                    "INSERT INTO request_key (key, entry_id) VALUES (?, ?)", (key, entry_id)
                )
            after(2)
        elif found != entry:
            raise KeyReused(key)
        connection.execute("COMMIT")
    except BaseException:
        roll_back(connection)
        raise
    return found is None


# --- Move the file into the table, and prove it -----------------------------


def file_totals(entries: Iterable[Entry]) -> dict[tuple[str, str], tuple[int, int]]:
    """Rows and cents per day and category, added up in Python."""
    result: dict[tuple[str, str], tuple[int, int]] = {}
    for entry in entries:
        place = (entry.day.isoformat(), entry.category)
        rows, cents = result.get(place, (0, 0))
        result[place] = (rows + 1, cents + entry.cents)
    return result


def control_totals(connection: sqlite3.Connection) -> dict[tuple[str, str], tuple[int, int]]:
    """The same totals, added up by the database."""
    found = connection.execute(
        "SELECT day, category, COUNT(*), SUM(cents) FROM entry GROUP BY day, category"
    )
    return {(day, category): (rows, cents) for day, category, rows, cents in found}


def import_csv(connection: sqlite3.Connection, path: Path) -> int:
    """Move all lines or none. Return the number of rows."""
    connection.execute("BEGIN IMMEDIATE")
    try:
        for entry in read_entries(path):
            insert(connection, entry)
        expected = file_totals(read_entries(path))
        if control_totals(connection) != expected:
            raise ValueError("the table and the file differ, nothing was moved")
        connection.execute("COMMIT")
    except BaseException:
        roll_back(connection)
        raise
    return sum(rows for rows, _ in expected.values())


# --- Read -------------------------------------------------------------------


def month_range(month: str) -> tuple[str, str]:
    """Return the first day of the month and the first day of the next one."""
    year, number = (int(part) for part in month.split("-"))
    after = (year + 1, 1) if number == 12 else (year, number + 1)
    return f"{year:04d}-{number:02d}-01", f"{after[0]:04d}-{after[1]:02d}-01"


def month_totals(connection: sqlite3.Connection, month: str) -> dict[str, int]:
    """Cents per category in one month, with one query."""
    found = connection.execute(
        """SELECT category, SUM(cents) FROM entry
           WHERE day >= ? AND day < ?
           GROUP BY category ORDER BY SUM(cents) DESC, category""",
        month_range(month),
    )
    return dict(found.fetchall())


def totals_one_by_one(connection: sqlite3.Connection) -> dict[str, int]:
    """Cents per category, with one query for the list and one more for each category."""
    names = connection.execute("SELECT DISTINCT category FROM entry").fetchall()
    return {
        name: connection.execute(
            "SELECT SUM(cents) FROM entry WHERE category = ?", (name,)
        ).fetchone()[0]
        for (name,) in names
    }


# --- The service ------------------------------------------------------------


def create_app(path: Path) -> FastAPI:
    """Build the service around one database file."""
    with closing(connect(path)) as connection:
        migrate(connection)
    app = FastAPI(title="Spendlog")

    @app.exception_handler(KeyReused)
    def key_reused(request: Request, error: KeyReused) -> JSONResponse:
        detail = "this Idempotency-Key was used for another entry"
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.post("/entries", status_code=201)
    def post_entry(
        new: EntryIn,
        idempotency_key: Annotated[str | None, Header(min_length=1, max_length=100)] = None,
    ) -> EntryOut:
        entry = new.to_entry()
        with closing(connect(path)) as connection:
            add_entry(connection, entry, idempotency_key)
        return EntryOut.from_entry(entry)

    @app.get("/totals")
    def show_totals(
        month: Annotated[str, Query(pattern=r"^[0-9]{4}-(0[1-9]|1[0-2])$")],
    ) -> TotalsOut:
        with closing(connect(path)) as connection:
            cents = month_totals(connection, month)
        return TotalsOut(
            categories={name: format_cents(value) for name, value in cents.items()},
            all=format_cents(sum(cents.values())),
        )

    return app


# --- The parts of the lab ---------------------------------------------------

TEA = Entry(date(2026, 3, 21), "food", 300, "tea")


def new_database(folder: Path, name: str = "spendlog.db") -> Path:
    """Make a database file with the eight purchases."""
    source = folder / "spending.csv"
    source.write_text(EIGHT_LINES, encoding="utf-8")
    path = folder / name
    with closing(connect(path)) as connection:
        migrate(connection)
        import_csv(connection, source)
    return path


def count_tea(connection: sqlite3.Connection) -> int:
    return connection.execute("SELECT COUNT(*) FROM entry WHERE note = 'tea'").fetchone()[0]


def show_move(folder: Path) -> None:
    path = new_database(folder)
    with closing(connect(path)) as connection:
        rows, cents = connection.execute("SELECT COUNT(*), SUM(cents) FROM entry").fetchone()
        print(f"rows {rows}, cents {cents}")
        print("per category:", month_totals(connection, "2026-03"))
        print("statements run by a second migrate:", migrate(connection))
        try:
            import_csv(connection, folder / "spending.csv")
        except ValueError as error:
            print("a second import:", error)


def two_writes(
    connection: sqlite3.Connection, key: str, order: str, after: Callable[[int], None] = keep_going
) -> None:
    """Store tea and its key as two separate changes. The key goes into a table of its own."""
    connection.execute("CREATE TABLE IF NOT EXISTS seen (key TEXT NOT NULL PRIMARY KEY)")
    if connection.execute("SELECT 1 FROM seen WHERE key = ?", (key,)).fetchone():
        return
    for step, what in enumerate(order.split(), start=1):
        if what == "entry":
            insert(connection, TEA)
        else:
            connection.execute("INSERT INTO seen (key) VALUES (?)", (key,))
        after(step)


def tea_after_crash_and_repeat(path: Path, way: str, stop_after: int) -> int:
    """Stop the first request after a step, send it again, and count what is stored."""

    def stop(step: int) -> None:
        if step == stop_after:
            raise Stopped

    def request(connection: sqlite3.Connection, after: Callable[[int], None]) -> None:
        if way == "one transaction":
            add_entry(connection, TEA, "k1", after)
        else:
            two_writes(connection, "k1", way, after)

    with closing(connect(path)) as connection:
        try:
            stop(0)
            request(connection, stop)
        except Stopped:
            pass
    with closing(connect(path)) as connection:
        request(connection, keep_going)
        return count_tea(connection)


def show_crash(folder: Path) -> None:
    ways = ("entry key", "key entry", "one transaction")
    for stop_after in (0, 1, 2):
        for way in ways:
            path = new_database(folder, f"{way.replace(' ', '-')}-{stop_after}.db")
            stored = tea_after_crash_and_repeat(path, way, stop_after)
            print(f"stop after step {stop_after}, {way:<16} tea stored {stored} times")


class DictStore:
    """Entries in a file, keys in memory. A new object stands for a new process."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.done: dict[str, Entry] = {}

    def add(self, entry: Entry, key: str) -> None:
        if key not in self.done:
            append_entry(self.path, entry)
            self.done[key] = entry


def show_restart(folder: Path) -> None:
    path = new_database(folder)
    source = folder / "spending.csv"
    for _ in range(2):  # the request, then a restart and the repeat
        DictStore(source).add(TEA, "k1")
        with closing(connect(path)) as connection:
            add_entry(connection, TEA, "k1")
    in_file = sum(entry == TEA for entry in read_entries(source))
    with closing(connect(path)) as connection:
        print(f"keys in a dict: tea stored {in_file} times")
        print(f"keys in a table: tea stored {count_tea(connection)} times")


def write_fifty(path: Path, barrier) -> None:
    """One of the two processes. Both use the keys k0 to k49."""
    with closing(connect(path)) as connection:
        barrier.wait()
        for number in range(50):
            add_entry(connection, TEA, f"k{number}")


def run_two(path: Path) -> int:
    """Start two processes and return the number of new entries."""
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    workers = [context.Process(target=write_fifty, args=(path, barrier)) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if any(worker.exitcode for worker in workers):
        raise RuntimeError("a process failed")
    with closing(connect(path)) as connection:
        return count_tea(connection)


def show_two(folder: Path) -> None:
    print(f"new entries from two processes with the same 50 keys: {run_two(new_database(folder))}")


def count_statements(connection: sqlite3.Connection, work: Callable[[], object]) -> int:
    """Return how many SQL statements the work sends."""
    seen: list[str] = []
    connection.set_trace_callback(seen.append)
    try:
        work()
    finally:
        connection.set_trace_callback(None)
    return len(seen)


def show_count(folder: Path) -> None:
    with closing(connect(new_database(folder))) as connection:
        slow = count_statements(connection, lambda: totals_one_by_one(connection))
        fast = count_statements(connection, lambda: month_totals(connection, "2026-03"))
    print(f"one by one: {slow} statements, GROUP BY: {fast}")


# --- Tests ------------------------------------------------------------------

GOOD = {"day": "2026-03-21", "category": "Food", "amount": "3", "note": "tea"}


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return new_database(tmp_path)


def test_the_move_keeps_every_cent(path: Path, tmp_path: Path) -> None:
    with closing(connect(path)) as connection:
        assert control_totals(connection) == file_totals(read_entries(tmp_path / "spending.csv"))
        assert month_totals(connection, "2026-03") == {
            "home": 6400,
            "food": 4500,
            "fun": 1500,
            "transport": 600,
        }


def test_a_second_import_changes_nothing(path: Path, tmp_path: Path) -> None:
    with closing(connect(path)) as connection:
        before = control_totals(connection)
        with pytest.raises(ValueError, match="differ"):
            import_csv(connection, tmp_path / "spending.csv")
        assert control_totals(connection) == before


def test_migrations_run_once_and_in_order(path: Path) -> None:
    with closing(connect(path)) as connection:
        assert migrate(connection) == 0
        assert migrate(connection, [*MIGRATIONS, CURRENCY]) == 1
        assert connection.execute("SELECT DISTINCT currency FROM entry").fetchall() == [("EUR",)]
        with pytest.raises(sqlite3.OperationalError):
            migrate(connection, [*MIGRATIONS, CURRENCY, "not SQL"])
        assert connection.execute("PRAGMA user_version").fetchone() == (3,)


@pytest.mark.parametrize("cents", [0, -500, "abc"])
def test_the_table_refuses_what_is_not_money(path: Path, cents: object) -> None:
    with closing(connect(path)) as connection, pytest.raises(sqlite3.IntegrityError):
        insert(connection, Entry(date(2026, 3, 21), "food", cents))


@pytest.mark.parametrize(
    ("way", "stored"),
    [("entry key", (1, 2, 1)), ("key entry", (1, 0, 1)), ("one transaction", (1, 1, 1))],
)
def test_crash_table(tmp_path: Path, way: str, stored: tuple[int, int, int]) -> None:
    found = [
        tea_after_crash_and_repeat(new_database(tmp_path, f"{stop}.db"), way, stop)
        for stop in (0, 1, 2)
    ]
    assert tuple(found) == stored


def test_a_repeat_after_a_restart_stores_nothing(path: Path) -> None:
    headers = {"Idempotency-Key": "k1"}
    for _ in range(2):  # a new app has a new memory, as after a restart
        response = TestClient(create_app(path)).post("/entries", json=GOOD, headers=headers)
        assert response.status_code == 201
    other = GOOD | {"amount": "4"}
    client = TestClient(create_app(path))
    assert client.post("/entries", json=other, headers=headers).status_code == 422
    assert client.get("/totals", params={"month": "2026-03"}).json()["all"] == "133.00"


def test_two_processes_share_the_keys(path: Path) -> None:
    assert run_two(path) == 50


def test_one_query_and_not_five(path: Path) -> None:
    with closing(connect(path)) as connection:
        assert count_statements(connection, lambda: totals_one_by_one(connection)) == 5
        assert count_statements(connection, lambda: month_totals(connection, "2026-03")) == 1
        assert totals_one_by_one(connection) == month_totals(connection, "2026-03")


def test_a_month_ends_where_the_next_begins(path: Path) -> None:
    assert month_range("2026-03") == ("2026-03-01", "2026-04-01")
    assert month_range("2026-12") == ("2026-12-01", "2027-01-01")
    with closing(connect(path)) as connection:
        insert(connection, Entry(date(2026, 3, 31), "fun", 100))
        insert(connection, Entry(date(2026, 4, 1), "fun", 100))
        assert month_totals(connection, "2026-03")["fun"] == 1600


PARTS = {
    "move": show_move,
    "crash": show_crash,
    "restart": show_restart,
    "two": show_two,
    "count": show_count,
}


def main() -> None:
    part = sys.argv[1] if len(sys.argv) > 1 else "move"
    if part not in PARTS:
        sys.exit(f"use one of: {', '.join(PARTS)}")
    with tempfile.TemporaryDirectory() as folder:
        PARTS[part](Path(folder))


if __name__ == "__main__":
    main()
