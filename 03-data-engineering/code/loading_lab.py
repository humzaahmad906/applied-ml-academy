"""Lesson 3.21: loading only what changed. Run at full size on 23 December 2026; the lesson quotes no results.

upsert_newer is the safe write that projects import. The lab plays a day of
changes in a shop database and keeps a copy of it in four ways.
Needs only Python and shop_data.py.

    python code/loading_lab.py hand
    python code/loading_lab.py lab
    python code/loading_lab.py outbox
"""
import json
import random
import sqlite3
import sys
from datetime import datetime, timedelta

FORMAT = "%Y-%m-%dT%H:%M:%SZ"
DAY_START = datetime(2027, 1, 4)         # later than every updated_at that make_shop gives
COLUMNS = ["order_id", "customer_id", "status", "updated_at"]


def stamp(second):
    return (DAY_START + timedelta(seconds=second)).strftime(FORMAT)


def earlier(text, seconds):
    return (datetime.strptime(text, FORMAT) - timedelta(seconds=seconds)).strftime(FORMAT)


# ---------- 1. The safe write ----------
def upsert_newer(db, table, key, rows, version="updated_at"):
    """Insert or update rows in one transaction. Never replaces a newer version.

    Returns the number of rows changed, so a repeat returns 0. On equal versions
    the last row to arrive wins. All rows need the same columns. The table and
    column names go straight into the SQL, so they must come from trusted code.
    """
    rows = list(rows)
    if not rows:
        return 0
    if any(row[version] is None for row in rows):
        raise ValueError(f"a row has no {version}, so it cannot be put in order")
    columns = list(rows[0])
    others = [c for c in columns if c != key]
    db.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS {table}_{key}_unique ON {table} ({key})")
    sql = f"""
        INSERT INTO {table} ({", ".join(columns)})
        VALUES ({", ".join(":" + c for c in columns)})
        ON CONFLICT ({key}) DO UPDATE
        SET {", ".join(f"{c} = excluded.{c}" for c in others)}
        WHERE excluded.{version} >= {table}.{version}
          AND ({" OR ".join(f"{table}.{c} IS NOT excluded.{c}" for c in others)})"""
    with db:                                   # commit at the end, undo on an error
        return db.executemany(sql, rows).rowcount


# ---------- 2. The source, with a change table ----------
SOURCE = """
CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT, updated_at TEXT);
CREATE TABLE changes (
    position INTEGER PRIMARY KEY AUTOINCREMENT,
    deleted INTEGER, order_id INTEGER, customer_id INTEGER, status TEXT, updated_at TEXT);
CREATE TRIGGER orders_insert AFTER INSERT ON orders BEGIN
    INSERT INTO changes (deleted, order_id, customer_id, status, updated_at)
    VALUES (0, NEW.order_id, NEW.customer_id, NEW.status, NEW.updated_at);
END;
CREATE TRIGGER orders_update AFTER UPDATE ON orders BEGIN
    INSERT INTO changes (deleted, order_id, customer_id, status, updated_at)
    VALUES (0, NEW.order_id, NEW.customer_id, NEW.status, NEW.updated_at);
END;
CREATE TRIGGER orders_delete AFTER DELETE ON orders BEGIN
    INSERT INTO changes (deleted, order_id) VALUES (1, OLD.order_id);
END;
"""
COPY = """
CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT, updated_at TEXT,
                     position INTEGER, deleted INTEGER NOT NULL DEFAULT 0)
"""


def fetch(db, sql, args=()):
    cursor = db.execute(sql, args)
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor]


# ---------- 3. Four ways to load. Each returns the number of rows it read ----------
def load_full(source, copy):
    rows = fetch(source, "SELECT * FROM orders")
    with copy:
        copy.execute("DELETE FROM orders")
        copy.executemany("INSERT INTO orders (order_id, customer_id, status, updated_at) "
                         "VALUES (:order_id, :customer_id, :status, :updated_at)", rows)
    return len(rows)


def load_cursor(source, copy, overlap=0):
    """Read rows newer than the newest one we have, minus an overlap in seconds."""
    mark = copy.execute("SELECT max(updated_at) FROM orders").fetchone()[0]
    since = earlier(mark, overlap) if mark else ""
    rows = fetch(source, "SELECT * FROM orders WHERE updated_at > ?", (since,))
    upsert_newer(copy, "orders", "order_id", rows)
    return len(rows)


def load_changes(source, copy, repeat=0):
    """Read the change table from the last position. repeat re-reads some, as after a crash."""
    last = copy.execute("SELECT max(position) FROM orders").fetchone()[0] or 0
    rows = fetch(source, "SELECT * FROM changes WHERE position > ? ORDER BY position",
                 (last - repeat,))
    upsert_newer(copy, "orders", "order_id", rows, version="position")
    return len(rows)


METHODS = {
    "full copy": load_full,
    "cursor": load_cursor,
    "overlap 5 s": lambda source, copy: load_cursor(source, copy, overlap=5),
    "overlap 300 s": lambda source, copy: load_cursor(source, copy, overlap=300),
    "change table": lambda source, copy: load_changes(source, copy, repeat=20),
}


# ---------- 4. A day of random changes ----------
def make_changes(order_ids, n, slow, forgot, deletes, seed=7):
    """Changes as (commit, start, kind, order_id, forgot_the_time), in commit order.

    slow, forgot and deletes are the shares of each kind of trouble.
    """
    rng = random.Random(seed)
    alive, next_id = list(order_ids), max(order_ids) + 1
    free_from, changes = {}, []
    for start in sorted(rng.randrange(86400) for _ in range(n)):
        length = rng.randrange(10, 121) if rng.random() < slow else 0
        kind = rng.choices(["insert", "update"], [30, 70])[0]
        if rng.random() < deletes:
            kind = "delete"
        if kind == "insert":
            order_id, next_id = next_id, next_id + 1
            alive.append(order_id)
        else:
            order_id = rng.choice(alive)
        start = max(start, free_from.get(order_id, 0))    # one transaction per row at a time
        free_from[order_id] = start + length + 1
        if kind == "delete":
            alive.remove(order_id)
        forgets = kind == "update" and rng.random() < forgot
        changes.append((start + length, start, kind, order_id, forgets))
    return sorted(changes)


def apply_to_source(source, change, rng):
    _, start, kind, order_id, forgets = change
    status = rng.choice(["paid", "unpaid", "cancelled", "refunded"])
    with source:
        if kind == "insert":
            source.execute("INSERT INTO orders VALUES (?, ?, ?, ?)",
                           (order_id, rng.randrange(1, 501), status, stamp(start)))
        elif kind == "delete":
            source.execute("DELETE FROM orders WHERE order_id = ?", (order_id,))
        elif forgets:
            source.execute("UPDATE orders SET status = ? WHERE order_id = ?", (status, order_id))
        else:
            source.execute("UPDATE orders SET status = ?, updated_at = ? WHERE order_id = ?",
                           (status, stamp(start), order_id))


def compare(source, copy):
    """Rows that are missing from the copy, different in it, or no longer in the source."""
    query = "SELECT order_id, customer_id, status, updated_at FROM orders"
    left = {row[0]: row for row in source.execute(query)}
    right = {row[0]: row for row in copy.execute(query + " WHERE deleted = 0")}
    return {"missing": len(left.keys() - right.keys()),
            "stale": sum(left[k] != right[k] for k in left.keys() & right.keys()),
            "extra": len(right.keys() - left.keys())}


def play_day(orders, changes, every=300, seed=7):
    """Play the changes in commit order and let every method load every `every` seconds."""
    rng = random.Random(seed)
    source = sqlite3.connect(":memory:")
    source.executescript(SOURCE)
    with source:
        source.executemany("INSERT INTO orders VALUES (:order_id, :customer_id, :status, :updated_at)",
                           orders)
    copies = {name: sqlite3.connect(":memory:") for name in METHODS}
    read = dict.fromkeys(METHODS, 0)
    for copy in copies.values():
        copy.execute(COPY)

    todo, last_commit = list(reversed(changes)), changes[-1][0]
    for now in range(0, last_commit + 2 * every, every):
        while todo and todo[-1][0] <= now:
            apply_to_source(source, todo.pop(), rng)
        for name, load in METHODS.items():
            read[name] += load(source, copies[name])
    return {name: {**compare(source, copies[name]), "rows read": read[name]} for name in METHODS}


def lab():
    from shop_data import make_shop

    orders = [{c: order[c] for c in COLUMNS} for order in make_shop()["orders"]]
    ids = [order["order_id"] for order in orders]
    days = {
        "no trouble": dict(slow=0, forgot=0, deletes=0),
        "slow transactions": dict(slow=0.05, forgot=0, deletes=0),
        "forgotten updated_at": dict(slow=0, forgot=0.05, deletes=0),
        "deletes": dict(slow=0, forgot=0, deletes=0.05),
        "all three": dict(slow=0.05, forgot=0.05, deletes=0.05),
    }
    for title, trouble in days.items():
        print(f"\n{title}")
        for name, score in play_day(orders, make_changes(ids, 2000, **trouble)).items():
            print(f"  {name:14}", "  ".join(f"{k} {v:>8,}" for k, v in score.items()))


# ---------- 5. The hand examples ----------
def hand():
    a = {"order_id": 1, "customer_id": 1, "status": "paid", "updated_at": "2026-01-12T10:00:00Z"}
    b = {"order_id": 2, "customer_id": 2, "status": "paid", "updated_at": "2026-01-12T09:59:58Z"}
    for overlap in [0, 5]:
        source, copy = sqlite3.connect(":memory:"), sqlite3.connect(":memory:")
        source.executescript(SOURCE)
        copy.execute(COPY)
        insert = "INSERT INTO orders VALUES (:order_id, :customer_id, :status, :updated_at)"
        source.execute(insert, a)
        load_cursor(source, copy, overlap)     # 10:00:01, B has not committed
        source.execute(insert, b)              # 10:00:03, B commits
        load_cursor(source, copy, overlap)
        print("overlap", overlap, "orders in the copy:",
              [row["order_id"] for row in fetch(copy, "SELECT order_id FROM orders ORDER BY 1")])

    copy = sqlite3.connect(":memory:")
    copy.execute(COPY)
    empty = dict.fromkeys(COLUMNS)
    log = [{**empty, "order_id": 7, "status": "unpaid", "position": 1, "deleted": 0},
           {**empty, "order_id": 7, "status": "paid", "position": 2, "deleted": 0},
           {**empty, "order_id": 7, "position": 3, "deleted": 1}]
    for change in log + [log[1]]:              # change 2 arrives a second time
        changed = upsert_newer(copy, "orders", "order_id", [change], version="position")
        print("position", change["position"], "rows changed", changed,
              fetch(copy, "SELECT status, position, deleted FROM orders"))


# ---------- 6. The outbox ----------
def place_order(db, order_id):
    """The order and the message about it are saved together, or not at all."""
    with db:
        db.execute("INSERT INTO orders VALUES (?, 'paid')", (order_id,))
        db.execute("INSERT INTO outbox (kind, body) VALUES (?, ?)",
                   ("order_paid", json.dumps({"order_id": order_id})))


def publish(db, send, stop_after_send=False):
    """Send what has not been sent. A stop between the two steps sends a message again."""
    for message_id, kind, body in db.execute(
            "SELECT message_id, kind, body FROM outbox WHERE sent = 0 ORDER BY message_id").fetchall():
        send(message_id, kind, json.loads(body))
        if stop_after_send:
            raise RuntimeError("stopped after sending")
        with db:
            db.execute("UPDATE outbox SET sent = 1 WHERE message_id = ?", (message_id,))


def outbox():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status TEXT);
        CREATE TABLE outbox (message_id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, body TEXT,
                             sent INTEGER NOT NULL DEFAULT 0);""")
    place_order(db, 100)
    received = []

    def send(message_id, kind, body):
        received.append((message_id, kind, body["order_id"]))

    try:
        publish(db, send, stop_after_send=True)
    except RuntimeError as error:
        print(error)
    publish(db, send)
    print("messages received:", received)
    print("after dropping repeated ids:", sorted(set(received)))


if __name__ == "__main__":
    commands = {"hand": hand, "lab": lab, "outbox": outbox}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("usage: python loading_lab.py " + "|".join(commands))
    commands[sys.argv[1]]()
