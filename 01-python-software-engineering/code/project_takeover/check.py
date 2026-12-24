"""Checks for the final project, lesson 1.40. Each part ends with 0 if it is content, else with 1.

    uv run code/project_takeover/check.py totals DATABASE --save before.json
    uv run code/project_takeover/check.py totals DATABASE --against before.json
    uv run code/project_takeover/check.py views DATABASE http://127.0.0.1:8000
    uv run code/project_takeover/check.py old_client http://127.0.0.1:8000
    uv run code/project_takeover/check.py kill DATABASE "python /full/path/move.py {db}"
    uv run code/project_takeover/check.py plan DATABASE "SELECT ... WHERE person = ? AND ..."
    uv run code/project_takeover/check.py rows DATABASE
    uv run code/project_takeover/check.py incident --day 2027-01-31 --entries 1 --cents 100

"kill" and "rows" work on copies. No part changes your database, except "old_client", which
stores purchases through the service. Standard library only. Tried on Python 3.13, on macOS, with a
solution of our own. The way to end a program on Windows has not been tried.
"""

import argparse
import hashlib
import json
import os
import shlex
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import closing
from pathlib import Path

import old_client as old_app
from make_takeover import SHARED_KEY, make_incident, practice_key
from spendlog.core import format_cents
from spendlog.db_store import connect, control_totals

MONTH = "2026-03"
MARCH = ("2026-03-01", "2026-04-01")
CLOSED = {401, 403, 404, 405, 410}  # 405: the path is still there, but only for POST


def report(good: bool, text: str) -> bool:
    print(f"{'ok ' if good else 'BAD'}  {text}")
    return good


def existing(path: Path) -> sqlite3.Connection:
    """Open a database that must be there. sqlite3 would quietly make a new one."""
    if not path.is_file():
        sys.exit(f"there is no file {path}")
    return connect(path)


# --- Control totals -------------------------------------------------------------


def totals(database: Path, save: Path | None, against: Path | None) -> bool:
    """Rows and cents for each day and category, saved or compared with saved ones."""
    with closing(existing(database)) as connection:
        found = {
            f"{day} {category}": [rows, cents]
            for (day, category), (rows, cents) in control_totals(connection).items()
        }
    print(f"{sum(r for r, _ in found.values())} rows, {sum(c for _, c in found.values())} cents")
    if save is not None:
        save.write_text(json.dumps(found, indent=0), encoding="utf-8")
    if against is None:
        return True
    saved = json.loads(against.read_text(encoding="utf-8"))
    different = [place for place in sorted(saved | found) if saved.get(place) != found.get(place)]
    for place in different[:10]:
        print(f"     {place}: before {saved.get(place)}, now {found.get(place)}")
    return report(not different, f"{len(different)} days and categories differ")


# --- Who sees what ---------------------------------------------------------------


def get(address: str, path: str, key: str | None, **query: object) -> tuple[int, dict]:
    """Return status and JSON. An answer that is not JSON gives an empty dict."""
    url = f"{address.rstrip('/')}{path}?{urllib.parse.urlencode(query)}"
    request = urllib.request.Request(url, headers={} if key is None else {"X-API-Key": key})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            status, body = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, body = error.code, error.read()
    except OSError as error:
        sys.exit(f"no answer from {url}: {error}")
    try:
        return status, json.loads(body)
    except ValueError:
        return status, {}


def notes_of(answer: dict) -> list[str]:
    return [item["note"] for item in answer.get("items", [])]


def all_notes(address: str, key: str) -> list[str]:
    """The notes of all entries in March, page by page. Every note in the data is different."""
    notes: list[str] = []
    after: dict[str, object] = {}
    for _ in range(100):
        status, answer = get(address, "/v2/entries", key, month=MONTH, limit=50, **after)
        if status != 200:
            print(f"     /v2/entries answered {status}")
            return notes
        notes += notes_of(answer)
        if answer.get("next_cursor") is None:
            return notes
        after = {"after": answer["next_cursor"]}
    print("     stopped after 100 pages")
    return notes


def views(database: Path, address: str) -> bool:
    """Ask as p017 and compare with the table, then ask for what nobody may see."""
    with closing(existing(database)) as connection:
        rows = connection.execute(
            "SELECT note, category, cents FROM entry WHERE person = 'p017' AND day >= ? AND day < ?",
            MARCH,
        ).fetchall()
        mine = {
            note for (note,) in connection.execute("SELECT note FROM entry WHERE person = 'p017'")
        }
    sums: dict[str, int] = {}
    for _, category, cents in rows:
        sums[category] = sums.get(category, 0) + cents
    key, other = practice_key("p017"), practice_key("p018")

    good = [report(len(rows) == 155, f"p017 has {len(rows)} rows in March, 155 are right")]
    found = all_notes(address, key)
    good.append(report(sorted(found) == sorted(r[0] for r in rows), "/v2/entries: all, once, own"))
    status, answer = get(address, "/v2/totals", key, month=MONTH)
    expected = {category: format_cents(cents) for category, cents in sums.items()}
    right = answer.get("categories") == expected
    right = right and answer.get("all") == format_cents(sum(sums.values()))
    good.append(report(status == 200 and right, "/v2/totals: the sums of p017"))

    _, page = get(address, "/v2/entries", other, month=MONTH, limit=2)
    good.append(report(bool(notes_of(page)), "p018 gets a page too"))
    tricks = {"the cursor of p018": {"after": page.get("next_cursor")}, "person=p018": {"person": "p018"}}
    for name, query in tricks.items():
        status, answer = get(address, "/v2/entries", key, month=MONTH, **query)
        foreign = [note for note in notes_of(answer) if note not in mine]
        good.append(report(status < 500 and not foreign, f"p017 with {name}: nothing foreign"))

    for path in ("/v2/entries", "/v2/totals"):
        for name, bad_key in (("no key", None), ("a wrong key", "x"), ("the shared key", SHARED_KEY)):
            status, _ = get(address, path, bad_key, month=MONTH)
            good.append(report(status in {401, 403}, f"{path} with {name}: {status}"))
    for path in ("/entries", "/export"):
        for name, old_key in (("no key", None), ("the shared key", SHARED_KEY), ("p017's key", key)):
            status, _ = get(address, path, old_key)
            good.append(report(status in CLOSED, f"reading {path} with {name}: {status}"))
    return all(good)


def old_client(address: str) -> bool:
    try:
        old_app.one_round(address, "p017")
    except old_app.Broken as error:
        return report(False, f"old app: {error}")
    return report(True, "the old app still works")


# --- A move that is killed --------------------------------------------------------


def copy_of(database: Path, target: Path) -> Path:
    with closing(existing(database)) as source, closing(sqlite3.connect(target)) as copy:
        source.backup(copy)
    return target


def content(database: Path) -> str:
    """One hash for the version of the tables and every row of the two that matter."""
    digest = hashlib.sha256()
    with closing(connect(database)) as connection:
        digest.update(repr(connection.execute("PRAGMA user_version").fetchone()).encode())
        for query in (
            "SELECT id, day, category, cents, note, person FROM entry ORDER BY id",
            "SELECT key, entry_id FROM request_key ORDER BY key",
        ):
            for row in connection.execute(query):
                digest.update(repr(row).encode())
    return digest.hexdigest()


def start(command: str, database: Path) -> subprocess.Popen:
    """Start the move in a group of its own, so that its children can be ended too."""
    words = [
        os.path.expanduser(word).replace("{db}", str(database)) for word in shlex.split(command)
    ]
    return subprocess.Popen(words, start_new_session=True)


def end_hard(process: subprocess.Popen) -> None:
    """End the program and its children at once, without a chance to tidy up."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # it had already finished. macOS reports that as a missing permission
    process.wait()


def kill(database: Path, command: str, moments: int = 6) -> bool:
    """Run the move without a stop, then stop it at several moments and run it again."""
    if "{db}" not in command:
        sys.exit("write {db} in the command, where the path of the database belongs")
    with tempfile.TemporaryDirectory() as folder:
        before = content(copy_of(database, Path(folder) / "start.db"))
        whole = copy_of(database, Path(folder) / "whole.db")
        clock = time.perf_counter()
        if start(command, whole).wait() != 0:
            return report(False, "the move failed, although nobody stopped it")
        seconds = time.perf_counter() - clock
        after = content(whole)
        good = [report(after != before, "the move changes something")]
        halfway = 0
        for number in range(1, moments + 1):
            path = copy_of(database, Path(folder) / f"kill{number}.db")
            process = start(command, path)
            time.sleep(seconds * number / (moments + 1))
            end_hard(process)
            halfway += content(path) not in (before, after)
            again = start(command, path).wait()
            same = again == 0 and content(path) == after
            good.append(report(same, f"stopped at {number}/{moments + 1} of the time, run again"))
        print(f"     {halfway} of {moments} stops left the data half moved")
        if halfway == 0:
            print("     so this proves little, unless your move is one transaction")
    return all(good)


# --- The query and the rows --------------------------------------------------------


def plan(database: Path, query: str) -> bool:
    """Ask SQLite how it would run the query for one person and month. The query is not run."""
    with closing(existing(database)) as connection:
        steps = [
            row[3]
            for row in connection.execute(f"EXPLAIN QUERY PLAN {query}", [None] * query.count("?"))
        ]
    for step in steps:
        print("    ", step)
    on_entry = [step for step in steps if step.startswith(("SCAN entry", "SEARCH entry"))]
    good = bool(on_entry) and all(
        step.startswith("SEARCH") and "person=?" in step and "day>" in step for step in on_entry
    )
    return report(good, "SEARCH, by person and by day")


def rows(database: Path) -> bool:
    """Try to store bad owners in a copy. The database itself must refuse them."""
    good = []
    with tempfile.TemporaryDirectory() as folder:
        path = copy_of(database, Path(folder) / "copy.db")
        with closing(connect(path)) as connection:
            for person, wanted in (("p017", True), ("", False), ("P017", False), ("p999", False)):
                try:
                    connection.execute(
                        "INSERT INTO entry (day, category, cents, note, person) "
                        "VALUES ('2027-01-04', 'food', 100, 'check', ?)",
                        (person,),
                    )
                    stored = True
                except sqlite3.IntegrityError:
                    stored = False
                text = "stored" if stored else "refused"
                good.append(report(stored == wanted, f"a row for {person!r} is {text}"))
            try:
                connection.execute("UPDATE entry SET person = 'p999' WHERE id = 1")
                good.append(report(False, "a change to 'p999' is stored"))
            except sqlite3.IntegrityError:
                good.append(report(True, "a change to 'p999' is refused"))
    return all(good)


# --- The bad day -------------------------------------------------------------------


def incident(day: str, entries: int, cents: int) -> bool:
    """Build the bad day again and compare. It says only which numbers are right."""
    with tempfile.TemporaryDirectory() as folder:
        answer = make_incident(Path(folder))
    given = {"day": day, "entries": entries, "cents": cents}
    return all([report(given[name] == answer[name], name) for name in given])


def main() -> int:
    parser = argparse.ArgumentParser(description="Checks for lesson 1.40.")
    parts = parser.add_subparsers(dest="part", required=True)
    command = {
        name: parts.add_parser(name)
        for name in ("totals", "views", "old_client", "kill", "plan", "rows", "incident")
    }
    for name in ("totals", "views", "kill", "plan", "rows"):
        command[name].add_argument("database", type=Path)
    command["totals"].add_argument("--save", type=Path)
    command["totals"].add_argument("--against", type=Path)
    command["views"].add_argument("address")
    command["old_client"].add_argument("address")
    command["kill"].add_argument("command", help="the move, with {db} for the database")
    command["plan"].add_argument("query")
    command["incident"].add_argument("--day", required=True, help="for example 2027-01-31")
    command["incident"].add_argument("--entries", type=int, required=True)
    command["incident"].add_argument("--cents", type=int, required=True)
    options = vars(parser.parse_args())
    work = {
        "totals": totals,
        "views": views,
        "old_client": old_client,
        "kill": kill,
        "plan": plan,
        "rows": rows,
        "incident": incident,
    }[options.pop("part")]
    return 0 if work(**options) else 1


if __name__ == "__main__":
    sys.exit(main())
