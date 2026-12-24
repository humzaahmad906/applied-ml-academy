"""Two people and one last place (lesson 11.3). Tried on small inputs, 60 people at most; never on a real booking service.

python code/data_lab.py             # plain Python with its own SQLite, no packages

It makes a small database in a temporary folder and deletes it at the end. Numbers are example values.
"""
import pathlib
import sqlite3
import tempfile
import threading
import time

PEOPLE = 60
PLACES = 40
PAUSE = 0.010               # seconds between looking and taking, in the wrong version

SCHEMA = """
CREATE TABLE slots (
    id     INTEGER PRIMARY KEY,
    places INTEGER NOT NULL,
    taken  INTEGER NOT NULL CHECK (taken BETWEEN 0 AND places)
);
CREATE TABLE bookings (
    id          INTEGER PRIMARY KEY,
    slot_id     INTEGER NOT NULL REFERENCES slots (id),
    customer_id INTEGER NOT NULL,
    request_key TEXT NOT NULL UNIQUE,
    UNIQUE (slot_id, customer_id)
);
"""


def connect(path: str) -> sqlite3.Connection:
    """We send BEGIN and COMMIT ourselves. A connection waits up to 30 seconds for its turn to write."""
    db = sqlite3.connect(path, timeout=30, isolation_level=None)
    db.execute("PRAGMA foreign_keys = ON")
    return db


def make_db(path: str, places: int, taken: int) -> sqlite3.Connection:
    """One slot with the id 1. The first `taken` places belong to customers 1, 2, 3 and so on."""
    db = connect(path)
    db.executescript(SCHEMA)
    db.execute("INSERT INTO slots VALUES (1, ?, ?)", (places, taken))
    db.executemany("INSERT INTO bookings (slot_id, customer_id, request_key) VALUES (1, ?, ?)",
                   [(customer, f"old-{customer}") for customer in range(1, taken + 1)])
    return db


# ---------- The wrong version: look first, take later ----------
def look(db: sqlite3.Connection, slot: int) -> tuple[int, int]:
    """(taken, places) at this moment."""
    return db.execute("SELECT taken, places FROM slots WHERE id = ?", (slot,)).fetchone()


def take(db: sqlite3.Connection, slot: int, customer: int, key: str, seen: tuple[int, int]) -> str:
    """Decide with the numbers that were seen earlier. The two writes are one transaction, and that does not help."""
    taken, places = seen
    if taken >= places:
        return "full"
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute("UPDATE slots SET taken = ? WHERE id = ?", (taken + 1, slot))
        db.execute("INSERT INTO bookings (slot_id, customer_id, request_key) VALUES (?, ?, ?)", (slot, customer, key))
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    return "booked"


# ---------- The right version: check and change in one step ----------
def book_in_one_step(db: sqlite3.Connection, slot: int, customer: int, key: str) -> str:
    """"booked", "full", or "known" if this customer already has a place in this slot."""
    db.execute("BEGIN IMMEDIATE")
    try:
        changed = db.execute("UPDATE slots SET taken = taken + 1 WHERE id = ? AND taken < places", (slot,)).rowcount
        if changed == 1:
            db.execute("INSERT INTO bookings (slot_id, customer_id, request_key) VALUES (?, ?, ?)",
                       (slot, customer, key))
            db.execute("COMMIT")
            return "booked"
        db.execute("ROLLBACK")
    except sqlite3.IntegrityError:          # a rule of the tables said no
        db.execute("ROLLBACK")              # this also gives the place back
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    # Not booked now. Perhaps an earlier try was: ask before saying "full".
    if db.execute("SELECT 1 FROM bookings WHERE slot_id = ? AND customer_id = ?", (slot, customer)).fetchone():
        return "known"
    if db.execute("SELECT 1 FROM bookings WHERE request_key = ?", (key,)).fetchone():
        raise ValueError("this request key belongs to another booking")
    if look(db, slot) is None:
        raise ValueError(f"there is no slot {slot}")
    return "full"


# ---------- The lab ----------
def count(db: sqlite3.Connection) -> tuple[int, int]:
    """(the number in `taken`, the rows in `bookings`) for slot 1. They should always be equal."""
    return look(db, 1)[0], db.execute("SELECT COUNT(*) FROM bookings WHERE slot_id = 1").fetchone()[0]


def two_people(way: str) -> tuple[list[str], int, int]:
    """A (customer 101) and B (102) want the last place of 40. The order is fixed, so the result is always the same."""
    db = make_db(":memory:", places=40, taken=39)
    if way == "look, then take":
        seen_by_a = look(db, 1)
        seen_by_b = look(db, 1)
        answers = [take(db, 1, 101, "key-a", seen_by_a), take(db, 1, 102, "key-b", seen_by_b)]
    else:
        answers = [book_in_one_step(db, 1, 101, "key-a"), book_in_one_step(db, 1, 102, "key-b")]
    taken, rows = count(db)
    db.close()
    return answers, taken, rows


def rush(way: str, people: int, places: int, pause: float = PAUSE) -> tuple[int, int, int]:
    """All at once, each with a connection of their own. Returns ("booked" answers, `taken`, rows)."""
    answers, start = [], threading.Barrier(people)

    def visitor(customer: int) -> None:
        db = connect(path)
        try:
            start.wait()
            if way == "look, then take":
                seen = look(db, 1)
                time.sleep(pause)
                answers.append(take(db, 1, customer, f"key-{customer}", seen))
            else:
                answers.append(book_in_one_step(db, 1, customer, f"key-{customer}"))
        finally:
            db.close()

    with tempfile.TemporaryDirectory() as folder:
        path = str(pathlib.Path(folder) / "pools.db")
        db = make_db(path, places, taken=0)
        threads = [threading.Thread(target=visitor, args=(customer,)) for customer in range(1, people + 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        taken, rows = count(db)
        db.close()
    if len(answers) != people:
        raise RuntimeError("a visitor got no answer, see the error above")
    return answers.count("booked"), taken, rows


def check_hand_sums() -> None:
    """The sums of the lesson, with the numbers of the lesson."""
    slots = 12 * 14 * 7
    bookings = slots * 40 * 60 // 100
    assert (slots, bookings, bookings * 10) == (1_176, 28_224, 282_240)
    assert round(bookings / 2 / 600, 1) == 23.5 and round(bookings * 10 / 2 / 600) == 235
    assert bookings * 52 == 1_467_648 and round(bookings * 52 * 200 / 1e6) == 294
    assert 5_000 * 20 * 15 * 365 == 547_500_000 and round(547_500_000 * 300 / 1e9) == 164


def main() -> None:
    check_hand_sums()
    for way in ("look, then take", "one step"):
        answers, taken, rows = two_people(way)
        print(f"{way:<16} A: {answers[0]}, B: {answers[1]}. taken says {taken}, bookings has {rows} rows")
    print(f"\n{PEOPLE} people at once, {PLACES} places")
    for way in ("look, then take", "one step"):
        booked, taken, rows = rush(way, PEOPLE, PLACES)
        print(f"{way:<16} {booked} were told 'booked', taken says {taken}, bookings has {rows} rows")

    print("\nthe answer got lost, and the app sends again")
    db = make_db(":memory:", places=40, taken=39)
    print(f"first try: {book_in_one_step(db, 1, 101, 'key-a')}, same key again: {book_in_one_step(db, 1, 101, 'key-a')}")
    db.close()


if __name__ == "__main__":
    main()
