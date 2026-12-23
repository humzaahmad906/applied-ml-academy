"""Lesson 3.23b: access and backups. Run in full on 23 December 2026 (about a second); the lesson quotes no results.

Works out what a role may read, lets one database hold two shops, reverses a
weak pseudonym, and restores a database to every minute of a small day. All
data is invented. SQLite has no roles, so its authorizer callback plays the
guard. The Postgres commands in the lesson were read in the manual and not run.

    python code/access_lab.py            # all four parts
    python code/access_lab.py restore    # one part: rights, tenants, names or restore
"""
import hashlib
import hmac
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path

# ---------- part 1: what may a role read? ----------

MEMBER_OF = {"eva": ["analyst"], "analyst": ["reader"], "noor": ["packer"]}
GRANTS = {
    "reader": {("orders", "order_id"), ("orders", "shop_id"), ("orders", "minute")},
    "analyst": {("orders", "pence")},
    "packer": {("orders", "order_id"), ("customers", "customer_id"), ("customers", "phone")},
}


def rights(role):
    """The role's own grants and those of every role it belongs to."""
    found, waiting, seen = set(), [role], set()
    while waiting:
        name = waiting.pop()
        if name in seen:
            continue
        seen.add(name)
        found |= GRANTS.get(name, set())
        waiting += MEMBER_OF.get(name, [])
    return found


def guard(db, columns, views=()):
    """Refuse everything except reading these columns, or reading through these views."""
    tables = {table for table, _ in columns}

    def check(action, first, second, _database, source):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            whole_table = second == "" and first in tables        # count(*) names no column
            if (first, second) in columns or whole_table or first in views or source in views:
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    db.set_authorizer(check)


def attempt(db, sql):
    try:
        return db.execute(sql).fetchall()
    except sqlite3.DatabaseError as error:
        return f"refused: {error}"


def make_shops():
    """Shop 1 has four orders and shop 2 has two."""
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.executescript("""
        CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, shop_id INTEGER, phone TEXT);
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY, shop_id INTEGER, minute INTEGER, pence INTEGER);
        INSERT INTO customers VALUES (1, 1, '555-0101'), (2, 2, '555-0102');
        INSERT INTO orders VALUES (1, 1, 0, 1200), (2, 1, 1, 800), (3, 2, 2, 5000),
                                  (4, 1, 3, 1500), (5, 2, 4, 700), (6, 1, 5, 500);
    """)
    return db


def rights_part():
    for role in ("eva", "noor"):
        db = make_shops()
        guard(db, rights(role))
        print(f"\n{role} may read {sorted(rights(role))}")
        for sql in ("SELECT sum(pence) FROM orders", "SELECT phone FROM customers",
                    "SELECT * FROM orders", "DELETE FROM orders"):
            print(" ", sql, "->", attempt(db, sql))


# ---------- part 2: two shops in one table ----------

QUERIES = {                             # what a programmer wrote; one forgot the shop
    "list": "SELECT shop_id, order_id FROM {t} WHERE shop_id = :shop",
    "large": "SELECT shop_id, order_id FROM {t} WHERE shop_id = :shop AND pence > 1000",
    "report": "SELECT shop_id, sum(pence) FROM {t} GROUP BY shop_id",
}


def foreign_rows(protected):
    """Run every query for every shop and count rows that belong to somebody else."""
    leaks = Counter()
    for shop in (1, 2):
        db = make_shops()
        db.create_function("current_shop", 0, lambda shop=shop: shop)
        db.execute("CREATE VIEW my_orders AS SELECT * FROM orders WHERE shop_id = current_shop()")
        if protected:
            guard(db, set(), views={"my_orders"})
        for name, sql in QUERIES.items():
            rows = db.execute(sql.format(t="my_orders" if protected else "orders"),
                              {"shop": shop}).fetchall()
            leaks[name] += sum(row[0] != shop for row in rows)
        if protected:
            print(f"  shop {shop} asks the table itself ->", attempt(db, "SELECT * FROM orders"))
    return dict(leaks)


# ---------- part 3: a pseudonym that is not one ----------

def plain_hash(phone):
    return hashlib.sha256(phone.encode()).hexdigest()[:16]


def keyed_hash(phone, key):
    return hmac.new(key, phone.encode(), hashlib.sha256).hexdigest()[:16]


def reverse_by_trying(pseudonyms, disguise, digits=4):
    """Try every number of a toy phone book. No key is known here."""
    book = {disguise(f"555-{n:0{digits}d}"): n for n in range(10 ** digits)}
    return sum(p in book for p in pseudonyms)


def smallest_groups(rows, columns):
    """How many people share each combination? A group of one is a person."""
    groups = Counter(tuple(row[c] for c in columns) for row in rows)
    return min(groups.values()), sum(size == 1 for size in groups.values())


PEOPLE = [
    {"town": "York", "born": 1980, "plan": "basic"}, {"town": "York", "born": 1980, "plan": "plus"},
    {"town": "York", "born": 1991, "plan": "basic"}, {"town": "Leeds", "born": 1980, "plan": "plus"},
    {"town": "Leeds", "born": 1980, "plan": "basic"}, {"town": "Leeds", "born": 1964, "plan": "plus"},
]


def names_part():
    phones = [f"555-{n:04d}" for n in range(0, 10_000, 97)]
    key = b"an example key, never one from a file in Git"
    print("\nphones:", len(phones))
    print("found again, plain hash:",
          reverse_by_trying([plain_hash(p) for p in phones], plain_hash))
    print("found again, keyed hash:",
          reverse_by_trying([keyed_hash(p, key) for p in phones], plain_hash))
    for columns in (["town"], ["town", "born"], ["town", "born", "plan"]):
        print(columns, "(smallest group, people alone in a group):", smallest_groups(PEOPLE, columns))


# ---------- part 4: restore, and prove it ----------

BASE_MINUTE, MISTAKE, END = 120, 870, 1200         # 02:00, 14:30 and 20:00


def fingerprint(db):
    """Orders and pence of each shop. Compared with the live shop at the same minute."""
    return db.execute("SELECT shop_id, count(*), sum(pence) FROM orders "
                      "GROUP BY shop_id ORDER BY shop_id").fetchall()


def copy_of(db):
    other = sqlite3.connect(":memory:", isolation_level=None)
    db.backup(other)
    return other


def play_the_day():
    """One order every 5 minutes, and a DELETE without WHERE for shop 2 at 14:30."""
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, shop_id INTEGER, minute INTEGER, pence INTEGER)")
    log, truth, base = [], {}, None
    for minute in range(END + 1):
        if minute == MISTAKE:
            change = ("DELETE FROM orders WHERE shop_id = 2", ())
        elif minute % 5 == 0:
            change = ("INSERT INTO orders (shop_id, minute, pence) VALUES (?, ?, ?)",
                      (1 + (minute // 5) % 2, minute, 500 + 7 * (minute % 100)))
        else:
            change = None
        if change:
            db.execute(*change)
            log.append((minute, *change))
        truth[minute] = fingerprint(db)
        if minute == BASE_MINUTE:
            base = copy_of(db)
    return base, log, truth


def restore(base, log, until):
    """Start from the base backup and repeat the changes after it, up to a minute."""
    db = copy_of(base)
    for minute, sql, values in log:
        if BASE_MINUTE < minute <= until:
            db.execute(sql, values)
    return db


def minutes_lost(crash, first_copy, every, takes):
    """A copy started at minute s holds the state of s, and exists from s + takes."""
    ready = [s for s in range(first_copy, crash + 1, every) if s + takes <= crash]
    return crash - ready[-1] if ready else None


def check_backup(path, truth, wanted_minute):
    """Four checks, from weak to strong. Returns which ones pass."""
    path = Path(path)
    result = {"file is there": path.exists(), "opens": False, "fresh": False, "content": False}
    if not result["file is there"]:
        return result
    db = sqlite3.connect(path)
    try:
        result["opens"] = db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        newest = db.execute("SELECT max(minute) FROM orders").fetchone()[0]
        result["fresh"] = newest is not None and wanted_minute - newest <= 10
        result["content"] = fingerprint(db) == truth[wanted_minute]
    except sqlite3.DatabaseError:
        pass
    finally:
        db.close()
    return result


def save(db, path):
    with sqlite3.connect(path) as target:
        db.backup(target)
    target.close()


def restore_part():
    base, log, truth = play_the_day()
    wrong = sum(fingerprint(restore(base, log, m)) != truth[m] for m in range(BASE_MINUTE, END + 1))
    print("\nminutes restored wrongly:", wrong, "of", END + 1 - BASE_MINUTE)
    print("shops just before the mistake:", truth[MISTAKE - 1])
    print("restored to the minute before:", fingerprint(restore(base, log, MISTAKE - 1)))
    print("restored to the newest minute:", fingerprint(restore(base, log, END)))

    day = 24 * 60
    for name, every, takes in (("nightly, takes 60", day, 60), ("log every 5, takes 1", 5, 1)):
        worst = max(minutes_lost(crash, 0, every, takes) for crash in range(2 * day, 3 * day))
        print(f"worst loss in minutes, {name}: {worst}")

    good = restore(base, log, MISTAKE - 1)
    one_shop = copy_of(good)
    one_shop.execute("DELETE FROM orders WHERE shop_id = 2")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        save(good, folder / "good.db")
        save(base, folder / "old.db")
        save(one_shop, folder / "one_shop.db")
        (folder / "empty.db").write_bytes(b"")
        whole = (folder / "good.db").read_bytes()
        (folder / "half.db").write_bytes(whole[:len(whole) // 2])
        for name in ("good", "missing", "empty", "half", "old", "one_shop"):
            print(f"{name:9}", check_backup(folder / f"{name}.db", truth, MISTAKE - 1))


def main(parts):
    if "rights" in parts:
        rights_part()
    if "tenants" in parts:
        print("\nrows of another shop, filter in each query:", foreign_rows(protected=False))
        print("rows of another shop, filter in the database:", foreign_rows(protected=True))
    if "names" in parts:
        names_part()
    if "restore" in parts:
        restore_part()


if __name__ == "__main__":
    names = ("rights", "tenants", "names", "restore")
    chosen = sys.argv[1:] or names
    if set(chosen) - set(names):
        sys.exit(f"unknown part, choose from: {', '.join(names)}")
    main(chosen)
