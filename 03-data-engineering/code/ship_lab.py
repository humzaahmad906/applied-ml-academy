"""Lesson 3.33: shipping a pipeline. Run in full on 24 December 2026 (SQLite only, a few seconds); the lesson quotes no results.

Six bad changes meet four gates. A column gets a new name in small steps. A bad
version runs for three nights and is repaired. All data is invented, and "real
days" means days of the generated shop. The workflow file in the lesson and
everything about GitHub and dbt was read in the docs and not run.

    python code/ship_lab.py              # all three parts
    python code/ship_lab.py gates        # one part: gates, deploy or repair
    python code/ship_lab.py check v1     # gates 1 to 3 on one version; exit code 1 if one complains
"""
import argparse
import ast
import builtins
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shop_data import TINY, load_sqlite, make_shop  # noqa: E402

# ---------- the job, as text, because a gate must be able to read it without starting it ----------

V1 = '''
TABLE = "CREATE TABLE daily_sales (day TEXT, city TEXT, orders INTEGER, total INTEGER)"

SQL = """
SELECT o.ordered_on, COALESCE(c.city, 'guest'), COUNT(DISTINCT o.order_id), SUM(i.qty * i.unit_price_pence)
FROM orders o JOIN order_items i USING (order_id) LEFT JOIN customers c USING (customer_id)
WHERE o.ordered_on = ? AND LOWER(o.status) = 'paid'
GROUP BY 1, 2"""


def load(db, day):
    rows = db.execute(SQL, (day,)).fetchall()
    db.execute("DELETE FROM daily_sales WHERE day = ?", (day,))
    db.executemany("INSERT INTO daily_sales (day, city, orders, total) VALUES (?, ?, ?, ?)", rows)
'''


def edit(source, *changes):
    """Replace each (old, new) in the text. An old text that is not there is a mistake in this file."""
    for old, new in changes:
        if old not in source:
            raise ValueError(f"not in the job: {old}")
        source = source.replace(old, new)
    return source


INSERT = "(day, city, orders, total) VALUES (?, ?, ?, ?)"
JOBS = {
    "v1": V1,
    # six changes that should not be merged
    "unknown name": edit(V1, ("?, ?)\", rows)", "?, ?)\", row)")),
    "wrong column in SQL": edit(V1, ("i.qty", "i.quantity")),
    "join that repeats": edit(V1, ("LEFT JOIN customers", "JOIN payments p USING (order_id) LEFT JOIN customers")),
    "published name changed": edit(V1, ("total", "sales_pence")),
    "no delete": edit(V1, ('    db.execute("DELETE FROM daily_sales WHERE day = ?", (day,))\n', "")),
    "strict status": edit(V1, ("LOWER(o.status)", "o.status")),
    # the two later versions of a rename in small steps
    "both": edit(V1, ("total INTEGER", "total INTEGER, sales_pence INTEGER"),
                 (INSERT, "(day, city, orders, total, sales_pence) VALUES (?1, ?2, ?3, ?4, ?4)")),
    "new": edit(V1, ("total", "sales_pence")),
}
CHANGES = list(JOBS)[1:7]
PROMISED = {"daily_sales": ("day", "city", "orders", "total")}
KEY = ("day", "city")

# ---------- settings ----------

SETTINGS = {
    "dev": {"database": "dev.db", "folder": "out/dev", "password_from": "SHOP_DEV_PASSWORD", "hosts": None},
    "prod": {"database": "prod.db", "folder": "out/prod", "password_from": "SHOP_PROD_PASSWORD", "hosts": ("jobs-1",)},
}


def settings(env):
    """The only place where development and production differ. An unknown name raises KeyError."""
    return {"env": env, **SETTINGS[env]}


def refuse_laptop(chosen, host):
    """Stop if these settings may only be used on named machines and this is not one of them."""
    if chosen["hosts"] is not None and host not in chosen["hosts"]:
        raise PermissionError(f"{chosen['env']} settings on {host}: only the job may write there")


# ---------- running the job ----------

def start_db(shop, code="v1"):
    """A new database in memory: the raw tables of the shop, the published table of this code, and a run log."""
    db = load_sqlite(shop)
    space = {}
    exec(JOBS[code], space)
    db.execute(space["TABLE"])
    db.execute("CREATE TABLE run_log (day TEXT, code_version TEXT, finished_at TEXT)")
    db.commit()
    return db


def run_day(db, day, code):
    """Load one day with one version of the job, and note in the same transaction which version it was."""
    space = {}
    exec(JOBS[code], space)
    with db:
        space["load"](db, day)
        db.execute("INSERT INTO run_log VALUES (?, ?, ?)",
                   (day, code, datetime.now(timezone.utc).isoformat(timespec="seconds")))


def days_of(db, code_version):
    """The days whose newest run used this version. Days that were repaired since are not in the list."""
    return [day for day, in db.execute(
        "SELECT day FROM run_log r WHERE code_version = ? "
        "AND r.rowid = (SELECT MAX(rowid) FROM run_log WHERE day = r.day) ORDER BY day", (code_version,))]


def published(db):
    cursor = db.execute("SELECT * FROM daily_sales ORDER BY day, city")
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor]


def days_in(shop):
    return sorted({order["ordered_on"] for order in shop["orders"]})


def run_all(shop, code, days=None, times=1):
    """Run every day in a new database, each one this many times, and return the published rows."""
    db = start_db(shop, code)
    for day in days or days_in(shop):
        for _ in range(times):
            run_day(db, day, code)
    rows = published(db)
    db.close()
    return rows


# ---------- the four gates: each returns a list of complaints ----------

def gate_static(code):
    """Can it be parsed, and is every name known? The job is not started. Scopes are ignored, unlike in ruff."""
    try:
        tree = ast.parse(JOBS[code])
    except SyntaxError as error:
        return [f"line {error.lineno}: {error.msg}"]
    known, used = set(dir(builtins)), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                used.append((node.lineno, node.id))
            else:
                known.add(node.id)
        elif isinstance(node, ast.FunctionDef):
            known.add(node.name)
        elif isinstance(node, ast.arg):
            known.add(node.arg)
        elif isinstance(node, ast.alias):
            known.add((node.asname or node.name).split(".")[0])
    return [f"line {line}: unknown name {name}" for line, name in sorted(used) if name not in known]


EXPECTED = {                                                 # added up by hand from the six orders
    ("2026-01-05", "London"): (1, 2900),
    ("2026-01-07", "Leeds"): (1, 2500),
    ("2026-01-07", "London"): (1, 800),
    ("2026-01-12", "London"): (1, 3000),
    ("2026-01-12", "guest"): (1, 2400),
}


def gate_tests(code):
    """Run the tiny shop once. Compare the promised columns, then the rows we know by hand."""
    try:
        rows = run_all(TINY, code)
    except (NameError, sqlite3.Error) as error:
        return [f"stopped: {error}"]
    missing = [c for c in PROMISED["daily_sales"] if c not in rows[0]]
    if missing:
        return [f"promised column is gone: {c}" for c in missing]
    got = {(r["day"], r["city"]): (r["orders"], r["total"]) for r in rows}
    return [f"{key}: expected {EXPECTED.get(key)}, got {got.get(key)}"
            for key in sorted(EXPECTED.keys() | got.keys()) if EXPECTED.get(key) != got.get(key)]


def gate_twice(code):
    """Run each day of the tiny shop once and twice. The tables must be equal."""
    try:
        once, twice = run_all(TINY, code), run_all(TINY, code, times=2)
    except (NameError, sqlite3.Error) as error:
        return [f"stopped: {error}"]
    return [] if once == twice else [f"{len(once)} rows after one run, {len(twice)} after two"]


def compare_runs(old, new, key):
    """Two lists of rows, by key: rows on one side only, changed rows, and new minus old for each number column.

    The columns of the old rows decide. A column that only the new rows have is not a difference.
    """
    def by_key(rows):
        found = {tuple(row[k] for k in key): row for row in rows}
        if len(found) != len(rows):
            raise ValueError(f"the key {key} repeats")
        return found

    left, right = by_key(old), by_key(new)
    columns = [c for c in (old[0] if old else {}) if c not in key]
    return {
        "only_old": sorted(left.keys() - right.keys()),
        "only_new": sorted(right.keys() - left.keys()),
        "changed": sorted(k for k in left.keys() & right.keys()
                          if any(left[k][c] != right[k].get(c) for c in columns)),
        "difference": {c: sum(r.get(c) or 0 for r in new) - sum(r[c] or 0 for r in old) for c in columns},
    }


def real_days(n_days=14):
    """Stands in for production: a larger shop where one paid order in 40 says PAID. Returns (shop, days)."""
    shop = make_shop(n_customers=300, n_orders=8000)
    for order in [o for o in shop["orders"] if o["status"] == "paid"][::40]:
        order["status"] = "PAID"
    return shop, [(date(2026, 3, 2) + timedelta(days=i)).isoformat() for i in range(n_days)]


def gate_shadow(code, live="v1"):
    """Old and new code read the same real days and write to two databases. Every difference is a complaint."""
    shop, days = real_days()
    try:
        found = compare_runs(run_all(shop, live, days), run_all(shop, code, days), KEY)
    except (NameError, sqlite3.Error) as error:
        return [f"stopped: {error}"]
    complaints = [f"{len(found[part])} rows {part}" for part in ("only_old", "only_new", "changed") if found[part]]
    return complaints + [f"{column}: new minus old is {n}" for column, n in found["difference"].items() if n]


GATES = {"static": gate_static, "tests": gate_tests, "twice": gate_twice, "shadow": gate_shadow}


# ---------- code and table on the way to a new column name ----------

def migrate(db, step):
    """One small change of the table. 'fill' can be repeated, 'remove' cannot be taken back."""
    with db:
        if step == "add":
            db.execute("ALTER TABLE daily_sales ADD COLUMN sales_pence INTEGER")
        elif step == "fill":
            db.execute("UPDATE daily_sales SET sales_pence = total WHERE sales_pence IS NULL")
        elif step == "remove":
            db.execute("ALTER TABLE daily_sales DROP COLUMN total")
        else:
            raise ValueError(f"unknown step {step}")


TABLES = {"old table": (), "both columns": ("add",), "new table": ("add", "remove")}


def works(code, steps):
    """Can this version of the job write to the table after these steps?"""
    db = start_db(TINY)
    for step in steps:
        migrate(db, step)
    try:
        run_day(db, "2026-01-05", code)
    except sqlite3.Error as error:
        return f"fails: {error}"
    finally:
        db.close()
    return "works"


# ---------- the lab ----------

def self_check():
    """The sums done by hand in the lesson."""
    def total(rows):
        return sum(row["total"] for row in rows)

    good = run_all(TINY, "v1")
    assert total(good) == 11600 and len(good) == 5
    assert total(run_all(TINY, "join that repeats")) == 11600 + 2900
    odd = {**TINY, "orders": [{**o, "status": "PAID"} if o["order_id"] == 104 else o for o in TINY["orders"]]}
    assert compare_runs(run_all(odd, "v1"), run_all(odd, "strict status"), KEY) == {
        "only_old": [("2026-01-12", "London")], "only_new": [], "changed": [],
        "difference": {"orders": -1, "total": -3000}}
    assert not any(gate("v1") for gate in GATES.values())
    refuse_laptop(settings("dev"), "my-laptop")
    refuse_laptop(settings("prod"), "jobs-1")
    try:
        refuse_laptop(settings("prod"), "my-laptop")
    except PermissionError:
        pass
    else:
        raise AssertionError("production settings were accepted on a laptop")


def gates_lab():
    for code in ["v1", *CHANGES]:
        print(f"\n{code}")
        for name, gate in GATES.items():
            complaints = gate(code)
            print(f"  {name:7} {'complains: ' + '; '.join(complaints[:3]) if complaints else 'silent'}")


def deploy_lab():
    print("\nwhich job can write to which table?")
    for code in ("v1", "both", "new"):
        for table, steps in TABLES.items():
            print(f"  {code:5} {table:13} {works(code, steps)}")

    print("\nthe way in small steps, one day after each")
    shop, days = real_days(6)
    db = start_db(shop)
    run_day(db, days[0], "v1")
    migrate(db, "add")
    run_day(db, days[1], "v1")                               # old code, table already has both columns
    run_day(db, days[2], "both")
    empty = db.execute("SELECT COUNT(*) FROM daily_sales WHERE sales_pence IS NULL").fetchone()[0]
    print(f"  rows without the new value before 'fill': {empty}")
    migrate(db, "fill")
    unequal = db.execute("SELECT COUNT(*) FROM daily_sales WHERE sales_pence IS NOT total").fetchone()[0]
    print(f"  rows where the two columns differ after it: {unequal}")
    run_day(db, days[3], "both")                             # the readers move during this time
    run_day(db, days[4], "new")
    migrate(db, "remove")
    run_day(db, days[5], "new")
    same = published(db) == run_all(shop, "new", days)
    print(f"  the table equals one that was always written by the new code: {same}")
    assert same and unequal == 0


def repair_lab():
    shop, days = real_days(10)
    truth = run_all(shop, "v1", days)
    db = start_db(shop)
    for number, day in enumerate(days):
        run_day(db, day, "strict status" if number in (4, 5, 6) else "v1")
    found = compare_runs(truth, published(db), KEY)
    print(f"\nafter three nights with a bad version: new minus old {found['difference']}")
    bad = days_of(db, "strict status")
    print(f"days to run again, from the log: {bad}")
    for day in bad:
        run_day(db, day, "v1")
    print(f"equal to a run without the fault: {published(db) == truth}, days left: {days_of(db, 'strict status')}")
    assert bad == days[4:7] and published(db) == truth and not days_of(db, "strict status")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="?", choices=["all", "gates", "deploy", "repair", "check"], default="all")
    parser.add_argument("code", nargs="?", choices=list(JOBS), default="v1")
    args = parser.parse_args()
    self_check()
    if args.what == "check":
        complaints = [c for gate in (gate_static, gate_tests, gate_twice) for c in gate(args.code)]
        sys.exit("\n".join(complaints) if complaints else 0)
    parts = {"gates": gates_lab, "deploy": deploy_lab, "repair": repair_lab}
    for name, part in parts.items():
        if args.what in ("all", name):
            part()


if __name__ == "__main__":
    main()
