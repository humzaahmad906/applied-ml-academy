"""Build the two practice folders of lesson 1.40: the service you take over, and its bad day.

Run from the course folder:

    uv run code/project_takeover/make_takeover.py year ~/spendlog-takeover
    uv run code/project_takeover/make_takeover.py incident ~/spendlog-bad-day

Everything is made up, with fixed seeds. The keys follow a pattern that anybody can guess
("practice-p017"), because they are for practice only. Tried on Python 3.13, on macOS.
The function make_incident() contains the answer to part D. Read it after you have solved it.
"""

import argparse
import csv
import hashlib
import os
import random
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_service" / "src"))

from spendlog.db_store import MIGRATIONS, connect, migrate  # noqa: E402

PEOPLE = [f"p{number:03d}" for number in range(1, 201)]
PER_DAY = 5
DAYS = 365
ROWS_PER_DAY = len(PEOPLE) * PER_DAY
KEY_DAYS = 4  # request keys are kept for the last four days only
SHARED_KEY = "practice-shared"
PRODUCTS = [
    ("food", "groceries"),
    ("food", "lunch"),
    ("food", "bread"),
    ("transport", "bus"),
    ("transport", "train"),
    ("home", "electricity"),
    ("fun", "cinema"),
]

# What your colleague did last week, by hand. It is in no file of the service.
COLLEAGUE = "ALTER TABLE entry ADD COLUMN person TEXT NOT NULL DEFAULT ''"
INSERT_ENTRY = "INSERT INTO entry (id, day, category, cents, note, person) VALUES (?, ?, ?, ?, ?, ?)"
INSERT_KEY = "INSERT INTO request_key (key, entry_id) VALUES (?, ?)"


def practice_key(person: str) -> str:
    return f"practice-{person}"


def hash_of(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def request_key(rng: random.Random, person: str) -> str:
    return f"{person}-{rng.getrandbits(64):016x}"


def row_id(day: int, person: int, turn: int) -> int:
    """Rows are numbered by day, then by person. All three arguments count from 0."""
    return day * ROWS_PER_DAY + person * PER_DAY + turn + 1


def new_database(folder: Path, name: str) -> Path:
    """Return the path of a database that does not exist yet."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if path.exists():
        sys.exit(f"{path} is already there. Choose a new folder.")
    path.with_suffix(".unfinished").unlink(missing_ok=True)
    return path


# --- The service you take over --------------------------------------------------


def make_year(folder: Path, seed: int = 40) -> None:
    """Write spendlog.db with 365,000 purchases of 2026, people.csv and service.env."""
    path = new_database(folder, "spendlog.db")
    rng = random.Random(seed)
    p017 = PEOPLE.index("p017")
    old_app = {p017, *rng.sample([n for n in range(len(PEOPLE)) if n != p017], 59)}
    first_empty_day = DAYS - KEY_DAYS

    empty = [
        row_id(day, person, turn)
        for day in range(first_empty_day, DAYS)
        for person in sorted(old_app)
        for turn in range(PER_DAY)
    ]
    of_p017 = {row_id(day, p017, turn) for day in range(DAYS) for turn in range(PER_DAY)}
    without_key = set(rng.sample([number for number in empty if number not in of_p017], 20))
    untidy = {row_id(63, p017, 0), row_id(75, p017, 3)}  # two days in March
    before = range(1, first_empty_day * ROWS_PER_DAY + 1)
    untidy |= set(rng.sample([number for number in before if number not in of_p017], 35))
    empty_ids = set(empty)

    entries, keys = [], []
    for day in range(DAYS):
        day_text = (datetime(2026, 1, 1) + timedelta(days=day)).date().isoformat()
        for number, person in enumerate(PEOPLE):
            for turn in range(PER_DAY):
                entry_id = row_id(day, number, turn)
                category, note = rng.choice(PRODUCTS)
                stored = person
                if entry_id in empty_ids:
                    stored = ""
                elif entry_id in untidy:
                    stored = rng.choice([person.upper(), person + " "])
                cents = rng.randint(100, 5000)
                entries.append((entry_id, day_text, category, cents, f"{note} {entry_id}", stored))
                if day >= first_empty_day and entry_id not in without_key:
                    keys.append((request_key(rng, person), entry_id))

    write_database(path, [*MIGRATIONS, COLLEAGUE], entries, keys)
    with open(folder / "people.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["person", "key_hash"])
        writer.writerows((person, hash_of(practice_key(person))) for person in PEOPLE)
    (folder / "service.env").write_text(
        f'SPENDLOG_DATA_FILE="{path.resolve().as_posix()}"\n'
        "SPENDLOG_STORE=sqlite\n"
        f"SPENDLOG_KEY_HASH={hash_of(SHARED_KEY)}\n"
        "SPENDLOG_LOG_LEVEL=INFO\n",
        encoding="utf-8",
    )


def write_database(
    path: Path,
    statements: list[str],
    entries: list[tuple],
    keys: list[tuple[str, int]],
    sums: dict[tuple[str, str], int] | None = None,
) -> None:
    """Fill a database under another name and rename it, so a half-built one is never used."""
    unfinished = path.with_suffix(".unfinished")
    with closing(connect(unfinished)) as connection:
        migrate(connection, statements)
        connection.execute("BEGIN IMMEDIATE")
        connection.executemany(INSERT_ENTRY, entries)
        connection.executemany(INSERT_KEY, keys)
        if sums is not None:
            connection.executemany(
                "INSERT INTO month_total (month, category, cents) VALUES (?, ?, ?)",
                [(month, category, cents) for (month, category), cents in sums.items()],
            )
        connection.execute("COMMIT")
    os.replace(unfinished, path)


# --- The bad day. The answer to part D is below this line. ----------------------

MONTH_TOTAL = """CREATE TABLE month_total (
    month    TEXT NOT NULL,
    category TEXT NOT NULL,
    cents    INTEGER NOT NULL,
    PRIMARY KEY (month, category)
) STRICT"""
CHANGES = """\
2027-02-01 07:00  release 3.1.0: the totals of the house come from the table month_total
2027-02-02 09:00  the backup copy runs at 03:00 (before: 23:00)
2027-02-03 07:00  release 3.2.0: new route POST /imports for files from the bank
2027-02-08 07:00  release 3.2.1: amounts in the list are aligned to the right
2027-02-10 06:30  the database file was moved to a larger disk
"""
MESSAGES = """\
2027-02-11 09:10  Ann: I added up the January lists of everybody. The total of the house says less. Did somebody delete something?
2027-02-11 09:25  Ben: All my purchases are in my list. I counted them.
2027-02-11 09:40  Cara: Was it the new disk?
"""


def make_incident(folder: Path, seed: int = 41) -> dict[str, str | int]:
    """Write ledger.db, service.log, changes.txt and messages.txt. Return the answer."""
    path = new_database(folder, "ledger.db")
    rng = random.Random(seed)
    start = datetime(2027, 1, 1)
    people = PEOPLE[:40]
    days = 41  # the last full day is 10 February
    log_from = datetime(2027, 2, 1)

    events: list[tuple[datetime, str, str, int]] = []  # when, what, who, how many rows
    for day in range(days):
        for person in people * 2:
            moment = start + timedelta(days=day, seconds=rng.randint(7 * 3600, 22 * 3600))
            events.append((moment, "POST /entries", person, 1))
    refused = datetime(2027, 2, 4, 18, 12, 9)
    imports = [
        datetime(2027, 2, 5, 19, 41, 30),
        datetime(2027, 2, 6, 10, 5, 12),
        datetime(2027, 2, 6, 20, 30, 44),
        datetime(2027, 2, 7, 11, 17, 3),
        datetime(2027, 2, 9, 21, 2, 51),
        datetime(2027, 2, 10, 8, 26, 37),
    ]
    events.append((refused, "POST /imports", "", 0))
    for moment, person in zip(imports, rng.sample(people, len(imports)), strict=True):
        events.append((moment, "POST /imports", person, rng.randint(20, 45)))
    events.sort()

    # Nine single purchases came without a request key. Their sums are right.
    alone = [
        place
        for place in range(1, len(events) - 1)
        if all(event[1] == "POST /entries" for event in events[place - 1 : place + 2])
    ]
    no_key = set(rng.sample(alone, 9))

    entries, keys, log = [], [], []
    sums: dict[tuple[str, str], int] = {}
    lost_rows = lost_cents = 0
    for place, (moment, route, person, count) in enumerate(events):
        for _ in range(count):
            bought = moment
            if route == "POST /imports":  # a bank file goes back to the first of January
                bought = start + timedelta(days=rng.randrange((moment - start).days))
            day = bought.date().isoformat()
            category, note = rng.choice(PRODUCTS)
            cents = rng.randint(100, 5000)
            entry_id = len(entries) + 1
            entries.append((entry_id, day, category, cents, f"{note} {entry_id}", person))
            if route == "POST /imports":
                lost_rows += 1
                lost_cents += cents
                continue
            sums[day[:7], category] = sums.get((day[:7], category), 0) + cents
            if place not in no_key:
                keys.append((request_key(rng, person), entry_id))
        if moment >= log_from:
            status = 201 if count else 422
            ms = rng.uniform(8, 25) + count * 0.2
            log.append((moment, route, status, ms))
    for day in range((start + timedelta(days=days) - log_from).days):
        for _ in range(120):
            moment = log_from + timedelta(days=day, seconds=rng.randint(7 * 3600, 23 * 3600))
            route, ms = rng.choice([("GET /totals", 2), ("GET /v2/entries", 9), ("GET /health", 1)])
            log.append((moment, route, 200, ms * rng.uniform(0.8, 1.6)))

    write_database(path, [*MIGRATIONS, COLLEAGUE, MONTH_TOTAL], entries, keys, sums)
    lines = []
    for moment, route, status, ms in sorted(log):
        method, address = route.split()
        lines.append(
            f"{moment:%Y-%m-%d %H:%M:%S},{rng.randrange(1000):03d} INFO spendlog.service "
            f"id={rng.getrandbits(48):012x} method={method} path='{address}' "
            f"status={status} ms={ms:.1f}\n"
        )
    (folder / "service.log").write_text("".join(lines), encoding="utf-8")
    (folder / "changes.txt").write_text(CHANGES, encoding="utf-8")
    (folder / "messages.txt").write_text(MESSAGES, encoding="utf-8")
    return {"day": imports[0].date().isoformat(), "entries": lost_rows, "cents": lost_cents}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a practice folder for lesson 1.40.")
    parser.add_argument("part", choices=["year", "incident"])
    parser.add_argument("folder", type=Path, help="a new folder outside the course")
    args = parser.parse_args()
    folder = args.folder.expanduser()
    try:
        make_year(folder) if args.part == "year" else make_incident(folder)
    except (OSError, sqlite3.Error) as error:
        sys.exit(f"make_takeover: {error}")
    print(f"written: {folder}")


if __name__ == "__main__":
    main()
