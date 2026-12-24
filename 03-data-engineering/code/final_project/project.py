"""Final project: one step at a time. Run from start to end on 23 December 2026.

    python code/final_project/project.py make
    python code/final_project/project.py run
    python code/final_project/project.py waits | crash | future | cost | fingerprint
    python code/final_project/project.py remove --customer 17
"""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections import defaultdict
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dag_lab import run_dag
from shop_data import load_sqlite, make_events, make_shop

from shop_pipeline import (DEPS, WAIT_MINUTES, check_scans, live_board, load_source,
                           make_tasks, order_facts, read_lake, rows_at_order_time,
                           write_json)

HERE = Path(__file__).resolve().parent
FIRST, LAST = "2026-01-01", "2026-02-28"
KILLED = 9
STOPS = ("land:start", "land:half", "land:end", "build:half", "build:end",
         "compare:end", "order_rows:end", "day:end")


def days(first, last):
    d, end = date.fromisoformat(first), date.fromisoformat(last)
    while d <= end:
        yield d.isoformat()
        d += timedelta(days=1)


def make(work):
    """The source system: a database and a log of scans, with four bad scans."""
    shutil.rmtree(work, ignore_errors=True)
    (work / "source").mkdir(parents=True)
    shop = make_shop(n_customers=1000, n_orders=24000, seed=28)
    db = load_sqlite(shop, str(work / "source" / "shop.db"))
    db.commit()
    db.close()
    events = make_events(shop, seed=28)
    faults = [("2026-01-10", {"kind": "lost"}),
              ("2026-01-15", {"order_id": 999999999}),
              ("2026-01-20", {"value": 2}),
              ("2026-02-03", {"event_time": "2027-01-01T00:00:00Z"})]
    for n, (day, change) in enumerate(faults, start=1):
        at = next(i for i, e in enumerate(events) if e["arrival_time"][:10] >= day)
        events.insert(at, {**events[at], "event_id": f"bad-{n}", **change})
    with open(work / "source" / "events.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)


def run(work, first, last, again=False, stop_at=None):
    """Run the graph for each day. Return False at the first day that fails."""
    done_file = work / "derived" / "done.json"
    done = set()
    if done_file.exists():
        done = {tuple(pair) for pair in json.loads(done_file.read_text(encoding="utf-8"))}
    chosen = list(days(first, last))
    if again:
        done = {(name, d) for name, d in done if d not in chosen}

    def stop(point, day):
        if stop_at == f"{point}@{day}":
            os._exit(KILLED)          # no clean-up, like a power cut

    tasks = make_tasks(work, load_source(work), done, stop)
    for day in chosen:
        status = run_dag(tasks, DEPS, day, done)
        stop("day:end", day)
        write_json(done_file, sorted(done))
        if not set(status.values()) <= {"ok", "skipped"}:
            print(day, status)
            return False
    return True


def fingerprint(work):
    """One hash for all results, not for file names or snapshot numbers."""
    out = work / "derived"
    parts = {"lake": sorted(json.dumps(r, sort_keys=True) for r in read_lake(work))}
    for path in sorted(out.glob("rejected/*.json")) + [
            out / "board.json", out / "comparison.json", out / "order_rows.json"]:
        parts[path.name] = json.loads(path.read_text(encoding="utf-8"))
    with closing(sqlite3.connect(out / "warehouse.db")) as db:
        for table in ("dim_customer", "fct_orders", "fct_scans"):
            parts[table] = sorted(map(repr, db.execute(f"SELECT * FROM {table}")))
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def crash(work):
    """Kill the program at each stop point, run again, compare with a calm run."""
    first, middle, last = "2026-01-12", "2026-01-14", "2026-01-16"

    def fresh(name):
        folder = work / "crash" / name
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(work / "source", folder / "source")
        return folder

    def start(folder, *extra):
        return subprocess.run([sys.executable, str(Path(__file__).resolve()), "run",
                               "--work", str(folder), "--first", first, "--last", last,
                               *extra], check=False).returncode

    calm = fresh("calm")
    if start(calm) != 0:
        raise SystemExit("the calm run failed, so there is nothing to compare with")
    want, all_passed = fingerprint(calm), True
    for point in STOPS:
        folder = fresh(point.replace(":", "-"))
        killed = start(folder, "--stop", f"{point}@{middle}") == KILLED
        finished = start(folder) == 0
        same = finished and fingerprint(folder) == want
        all_passed &= killed and same
        print(f"{point:16} killed={killed} same_result={same}")
    shutil.rmtree(work / "crash")
    return all_passed


def waits(work, month):
    """For each wait: which share of the scans came too late for the board?"""
    src = load_source(work)
    scans = [e for e in src["events"] if e["arrival_time"].startswith(month)]
    good, _ = check_scans(scans, {o["order_id"] for o in src["orders"]})
    total = len({e["event_id"] for e in good})
    for minutes in (0, 5, 30, 120):
        _, late = live_board(good, minutes)
        print(f"wait {minutes:3} min: {len(late)} of {total} scans late "
              f"({len(late) / total:.2%})")


def future(work):
    """Rebuild each row from only what had arrived when its order was placed."""
    src, scans = load_source(work), read_lake(work)
    built = rows_at_order_time(order_facts(src, LAST), scans)

    def grouped(rows, key):
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        return groups

    orders = {o["order_id"]: o for o in src["orders"]}
    items, scans_of = grouped(src["order_items"], "order_id"), grouped(scans, "order_id")
    people, moves, orders_of = (grouped(src[name], "customer_id") for name in
                                ("customers", "customer_changes", "orders"))
    changed = []
    for row in built:
        order = orders[row["order_id"]]
        who, now = order["customer_id"], order["ordered_at"]
        mine = [order] if who is None else [
            o for o in orders_of[who] if o["ordered_at"] <= now]
        past = {"customers": people[who], "orders": mine,
                "customer_changes": [c for c in moves[who]
                                     if c["changed_on"] <= order["ordered_on"]],
                "order_items": [i for o in mine for i in items[o["order_id"]]]}
        arrived = [e for o in mine for e in scans_of[o["order_id"]]
                   if e["arrival_time"] < now]
        again = {r["order_id"]: r for r in rows_at_order_time(
            order_facts(past, order["ordered_on"]), arrived)}
        if again[row["order_id"]] != row:
            changed.append(row["order_id"])
    print(f"{len(built)} rows checked, {len(changed)} changed: {changed[:10]}")
    return bool(built) and not changed


def find_customer(work, customer_id, email):
    """Every place that still holds this customer's e-mail or number."""
    found = [f"{p.relative_to(work)}: e-mail" for p in sorted(work.rglob("*"))
             if p.is_file() and email.encode() in p.read_bytes()]
    for name in ("source/shop.db", "derived/warehouse.db"):
        with closing(sqlite3.connect(work / name)) as db:
            tables = [t for (t,) in db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'")]
            for table in tables:
                columns = [c[1] for c in db.execute(f"PRAGMA table_info({table})")]
                if "customer_id" in columns and db.execute(
                        f"SELECT 1 FROM {table} WHERE customer_id = ? LIMIT 1",
                        (customer_id,)).fetchone():
                    found.append(f"{name}, table {table}: number")
    return found


def remove(work, customer_id):
    """Take one person out of the source, then rebuild everything after it."""
    source = work / "source" / "shop.db"
    with closing(sqlite3.connect(source)) as db:
        row = db.execute("SELECT email FROM customers WHERE customer_id = ?",
                         (customer_id,)).fetchone()
        if row is None:
            raise SystemExit("no such customer")
        before = find_customer(work, customer_id, row[0])
        if not any("e-mail" in b for b in before):
            raise SystemExit("the search misses a customer who is there: fix it first")
        print("before:", *before, sep="\n  ")
        with db:
            db.execute("DELETE FROM customers WHERE customer_id = ?", (customer_id,))
            db.execute("DELETE FROM customer_changes WHERE customer_id = ?", (customer_id,))
            db.execute("UPDATE orders SET customer_id = NULL WHERE customer_id = ?",
                       (customer_id,))
        db.execute("VACUUM")          # deleted rows can stay in unused pages
    shutil.rmtree(work / "derived")   # old snapshots go too
    if not run(work, FIRST, LAST):
        return False
    after = find_customer(work, customer_id, row[0])
    print("after:", *(after or ["nothing found"]), sep="\n  ")
    return not after


def cost(prices):
    storage = prices["storage_gb"] * prices["storage_per_gb_month"]
    for name, d in prices["designs"].items():
        machine = (d["machine_hours_per_day"] * prices["days_per_month"]
                   * prices["machine_per_hour"])
        people = d["person_hours_per_month"] * prices["person_per_hour"]
        print(f"{name}: machines {machine:.2f} + storage {storage:.2f} "
              f"+ people {people:.2f} = {machine + storage + people:.2f} a month")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["make", "run", "waits", "crash", "future",
                                    "remove", "cost", "fingerprint"])
    p.add_argument("--work", type=Path, default=HERE / "work")
    p.add_argument("--first", default=FIRST)
    p.add_argument("--last", default=LAST)
    p.add_argument("--again", action="store_true", help="run finished days again")
    p.add_argument("--stop", help="for the crash test: point@day")
    p.add_argument("--month", default="2026-01", help="for waits")
    p.add_argument("--customer", type=int, help="for remove")
    a = p.parse_args()
    ok = True
    if a.step == "make":
        make(a.work)
    elif a.step == "run":
        ok = run(a.work, a.first, a.last, a.again, a.stop)
    elif a.step == "waits":
        print(f"the board now waits {WAIT_MINUTES} minutes")
        waits(a.work, a.month)
    elif a.step == "crash":
        ok = crash(a.work)
    elif a.step == "future":
        ok = future(a.work)
    elif a.step == "remove":
        if a.customer is None:
            p.error("remove needs --customer")
        ok = remove(a.work, a.customer)
    elif a.step == "cost":
        cost(json.loads((HERE / "prices.json").read_text(encoding="utf-8")))
    else:
        print(fingerprint(a.work))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
