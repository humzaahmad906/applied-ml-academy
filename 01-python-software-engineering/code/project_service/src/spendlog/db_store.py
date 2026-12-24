"""The database behind the service: the same four methods as store.py. Tried on Python 3.13.

Move a file into a new database, with the service stopped:

    uv run python -m spendlog.db_store data/spending.csv data/spendlog.db
"""

import csv
import io
import sqlite3
import sys
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing
from datetime import date
from pathlib import Path

from spendlog.core import BadLine, Entry, format_cents, read_entries
from spendlog.store import KeyReused

BATCH = 1000  # rows of an export that are read with one query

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


def connect(path: Path) -> sqlite3.Connection:
    """Open the file. We send BEGIN and COMMIT ourselves. Wait up to 10 seconds for a lock."""
    connection = sqlite3.connect(path, timeout=10, isolation_level=None)
    connection.execute("PRAGMA foreign_keys = ON")  # needed again for each connection
    return connection


def roll_back(connection: sqlite3.Connection) -> None:
    """Undo the open transaction. After some errors SQLite has already done it."""
    if connection.in_transaction:
        connection.execute("ROLLBACK")


def migrate(connection: sqlite3.Connection, statements: Sequence[str] = MIGRATIONS) -> int:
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


def insert(connection: sqlite3.Connection, entry: Entry) -> int:
    """Add one row and return its id."""
    cursor = connection.execute(
        "INSERT INTO entry (day, category, cents, note) VALUES (?, ?, ?, ?)",
        (entry.day.isoformat(), entry.category, entry.cents, entry.note),
    )
    assert cursor.lastrowid is not None  # always set after an INSERT that worked
    return cursor.lastrowid


def stored_under(connection: sqlite3.Connection, key: str) -> Entry | None:
    """Return the entry that this key stored, or None if the key is new."""
    row = connection.execute(
        """SELECT entry.day, entry.category, entry.cents, entry.note
           FROM request_key JOIN entry ON entry.id = request_key.entry_id
           WHERE request_key.key = ?""",
        (key,),
    ).fetchone()
    return to_entry(row) if row else None


def to_entry(row: tuple[str, str, int, str]) -> Entry:
    day, category, cents, note = row
    return Entry(date.fromisoformat(day), category, cents, note)


class DbStore:
    """Every call opens its own connection, so threads and processes can share the file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def open(self) -> int:
        """Create the file if needed and update its tables. Return the number of entries."""
        with closing(connect(self.path)) as connection:
            migrate(connection)
            return connection.execute("SELECT COUNT(*) FROM entry").fetchone()[0]

    def snapshot(self) -> list[Entry]:
        """Return all entries as they are at this moment, in the order they were added."""
        with closing(connect(self.path)) as connection:
            rows = connection.execute("SELECT day, category, cents, note FROM entry ORDER BY id")
            return [to_entry(row) for row in rows]

    def add(self, entry: Entry, key: str | None = None) -> None:
        """Store the entry and its key together. If this key has stored it before, do nothing."""
        with closing(connect(self.path)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                found = stored_under(connection, key) if key is not None else None
                if found is None:
                    entry_id = insert(connection, entry)
                    if key is not None:
                        connection.execute(
                            "INSERT INTO request_key (key, entry_id) VALUES (?, ?)", (key, entry_id)
                        )
                elif found != entry:
                    raise KeyReused
                connection.execute("COMMIT")
            except BaseException:
                roll_back(connection)
                raise

    def export(self) -> Iterator[bytes]:
        """Return all entries as CSV, in pieces. Later entries are not included."""
        with closing(connect(self.path)) as connection:
            last = connection.execute("SELECT COALESCE(MAX(id), 0) FROM entry").fetchone()[0]
        return self._pieces(last)

    def _pieces(self, last: int) -> Iterator[bytes]:
        """Open a connection for each piece: the server may ask from another thread each time."""
        done = 0
        while done < last:
            with closing(connect(self.path)) as connection:
                rows = connection.execute(
                    """SELECT id, day, category, cents, note FROM entry
                       WHERE id > ? AND id <= ? ORDER BY id LIMIT ?""",
                    (done, last, BATCH),
                ).fetchall()
            if not rows:
                return
            buffer = io.StringIO()
            writer = csv.writer(buffer, lineterminator="\n")
            for _, day, category, cents, note in rows:
                writer.writerow([day, category, format_cents(cents), note])
            yield buffer.getvalue().encode("utf-8")
            done = rows[-1][0]


Totals = dict[tuple[str, str], tuple[int, int]]  # (day, category) -> (rows, cents)


def file_totals(entries: Iterable[Entry]) -> Totals:
    """Rows and cents per day and category, added up in Python."""
    result: Totals = {}
    for entry in entries:
        place = (entry.day.isoformat(), entry.category)
        rows, cents = result.get(place, (0, 0))
        result[place] = (rows + 1, cents + entry.cents)
    return result


def control_totals(connection: sqlite3.Connection) -> Totals:
    """The same totals, added up by the database."""
    found = connection.execute(
        "SELECT day, category, COUNT(*), SUM(cents) FROM entry GROUP BY day, category"
    )
    return {(day, category): (rows, cents) for day, category, rows, cents in found}


def move(source: Path, target: Path) -> tuple[Totals, Totals]:
    """Copy all entries into the database and return the totals of both sides.

    Nothing is saved if they differ, so a second run changes nothing.
    """
    with closing(connect(target)) as connection:
        migrate(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            for entry in read_entries(source):
                insert(connection, entry)
            expected, stored = file_totals(read_entries(source)), control_totals(connection)
            connection.execute("COMMIT" if stored == expected else "ROLLBACK")
        except BaseException:
            roll_back(connection)
            raise
    return expected, stored


def main(argv: Sequence[str] | None = None) -> int:
    """Move a file. Return 0 if both sides agree, 1 if not."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("use: python -m spendlog.db_store FILE.csv FILE.db", file=sys.stderr)
        return 1
    source, target = Path(args[0]), Path(args[1])
    try:
        expected, stored = move(source, target)
    except (BadLine, OSError, UnicodeDecodeError, sqlite3.Error) as error:
        print(f"db_store: {error}", file=sys.stderr)
        return 1
    for name, side in ((source, expected), (target, stored)):
        rows = sum(rows for rows, _ in side.values())
        cents = sum(cents for _, cents in side.values())
        print(f"{name}: {rows} rows, {cents} cents")
    if stored != expected:
        print("db_store: the two sides differ, nothing was moved", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
