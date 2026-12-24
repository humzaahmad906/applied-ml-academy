"""Lesson 3.23: a small task runner, and writes that survive a second run. Run at full size on 23 December 2026; the lesson quotes no results.

Run from 03-data-engineering/:  python code/dag_lab.py
"""
import logging
import sqlite3
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import date, timedelta

from shop_data import make_shop

log = logging.getLogger(__name__)


# ---------- the runner ----------

class DoNotRetry(Exception):
    """Raise this when trying again cannot help, such as a missing column."""


def order_tasks(tasks, deps):
    """Every task after its inputs, found by counting the inputs still open."""
    unknown = {p for name in deps for p in (name, *deps[name])} - set(tasks)
    if unknown:
        raise ValueError(f"unknown tasks: {sorted(unknown)}")
    open_inputs = {name: len(set(deps.get(name, ()))) for name in tasks}
    readers = defaultdict(list)
    for name in tasks:
        for parent in set(deps.get(name, ())):
            readers[parent].append(name)
    ready = deque(name for name in tasks if open_inputs[name] == 0)
    order = []
    while ready:
        name = ready.popleft()
        order.append(name)
        for reader in readers[name]:
            open_inputs[reader] -= 1
            if open_inputs[reader] == 0:
                ready.append(reader)
    if len(order) < len(tasks):
        raise ValueError(f"cycle among: {sorted(set(tasks) - set(order))}")
    return order


def attempt(name, task, day, retries):
    """Run one task, up to 1 + retries times. True when it worked."""
    for number in range(1, retries + 2):
        try:
            task(day)
            return True
        except DoNotRetry:
            log.exception("%s %s failed, not retried", name, day)
            return False
        except Exception:
            log.exception("%s %s failed, attempt %d", name, day, number)
    return False


def run_dag(tasks, deps, day, done, retries=2):
    """Run all tasks for one data day. `done` holds (name, day) and is updated."""
    status = {}
    for name in order_tasks(tasks, deps):
        if (name, day) in done:
            status[name] = "skipped"
        elif any(status[p] in ("failed", "blocked") for p in deps.get(name, ())):
            status[name] = "blocked"
        elif attempt(name, tasks[name], day, retries):
            done.add((name, day))
            status[name] = "ok"
        else:
            status[name] = "failed"
    return status


def clear(tasks, deps, name, day, done):
    """Forget a task and everything after it for one day, so they run again."""
    affected = {name}
    for other in order_tasks(tasks, deps):
        if affected & set(deps.get(other, ())):
            affected.add(other)
    done -= {(task, day) for task in affected}
    return affected


def days_between(first, last):
    """Both ends included, as text."""
    start, stop = date.fromisoformat(first), date.fromisoformat(last)
    return [(start + timedelta(days=n)).isoformat() for n in range((stop - start).days + 1)]


def backfill(tasks, deps, first_task, days, done):
    """Run first_task and everything after it again, one day at a time."""
    result = {}
    for day in days:
        clear(tasks, deps, first_task, day, done)
        result[day] = run_dag(tasks, deps, day, done)
    return result


# ---------- three ways to write one day ----------

@contextmanager
def transaction(db):
    db.execute("begin immediate")
    try:
        yield
    except BaseException:
        db.execute("rollback")
        raise
    db.execute("commit")


INSERT = "insert into sales (day, order_id, pence) values (?, ?, ?)"


def append_day(db, day, rows, stop):
    stop("before write")
    with transaction(db):
        db.executemany(INSERT, rows)
        stop("mid write")
    stop("after write")


def replace_two_steps(db, day, rows, stop):
    """Delete and insert as two separate transactions."""
    stop("before write")
    db.execute("delete from sales where day = ?", (day,))
    stop("mid write")
    with transaction(db):
        db.executemany(INSERT, rows)
    stop("after write")


def replace_day(db, day, rows, stop):
    """Delete and insert in one transaction."""
    stop("before write")
    with transaction(db):
        db.execute("delete from sales where day = ?", (day,))
        db.executemany(INSERT, rows)
        stop("mid write")
    stop("after write")


# ---------- the lab ----------

class Killed(BaseException):
    """Stands for a killed process: run_dag does not catch it."""


def stop_once(point, error):
    """A function that raises `error` the first time it is called with `point`."""
    used = []

    def stop(here):
        if here == point and not used:
            used.append(here)
            raise error(f"stopped {here}")
    return stop


def paid_rows(shop):
    """Data day -> [(day, order_id, pence), ...] for paid orders."""
    pence = defaultdict(int)
    for item in shop["order_items"]:
        pence[item["order_id"]] += item["qty"] * item["unit_price_pence"]
    rows = defaultdict(list)
    for order in shop["orders"]:
        if order["status"] == "paid":
            day = order["ordered_on"]
            rows[day].append((day, order["order_id"], pence[order["order_id"]]))
    return rows


def wrong_days(db, rows, days):
    """How many days have a total that differs from the source."""
    stored = dict(db.execute("select day, sum(pence) from sales group by day"))
    return sum(stored.get(day, 0) != sum(row[2] for row in rows[day]) for day in days)


def trial(write, point, error, rows, days, loaded):
    """Run each day with one stop. After a kill, look at the table, then run again.

    With loaded=True every day already holds correct rows, as in a backfill.
    """
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.execute("create table sales (day text, order_id integer, pence integer)")
    if loaded:
        for day in days:
            db.executemany(INSERT, rows[day])
    done = set()
    wrong_while_down = 0
    for day in days:
        stop = stop_once(point, error)
        tasks = {"load": lambda d, stop=stop: write(db, d, rows[d], stop)}
        try:
            run_dag(tasks, {}, day, done)
        except Killed:
            wrong_while_down += wrong_days(db, rows, [day])
            run_dag(tasks, {}, day, done)
    return wrong_while_down, wrong_days(db, rows, days)


STOPS = [("never", Killed), ("before write", Killed), ("mid write", Killed),
         ("after write", RuntimeError), ("after write", Killed)]


def crash_lab(rows, days):
    for loaded in (False, True):
        print("\nday already loaded" if loaded else "\nday still empty")
        print("writer              stop           kind          while down   at end")
        for write in (append_day, replace_two_steps, replace_day):
            for point, error in STOPS:
                down, end = trial(write, point, error, rows, days, loaded)
                kind = "error" if error is RuntimeError else "killed"
                print(f"{write.__name__:19} {point:14} {kind:12} {down:11} {end:8}")


def clock_lab(rows, days, today):
    """Backfill with a task that asks for the date, then with one that is told it."""
    never = stop_once("never", RuntimeError)
    for label, pick in (("asks the clock", lambda day: today), ("uses the data day", lambda day: day)):
        db = sqlite3.connect(":memory:", isolation_level=None)
        db.execute("create table sales (day text, order_id integer, pence integer)")
        tasks = {"load": lambda d, pick=pick, db=db: replace_day(db, pick(d), rows[pick(d)], never)}
        backfill(tasks, {}, "load", days, set())
        print(f"{label:20} days still wrong: {wrong_days(db, rows, days)} of {len(days)}")


def main():
    logging.basicConfig(level=logging.CRITICAL)
    rows = paid_rows(make_shop())
    days = days_between("2026-01-01", "2026-01-31")
    crash_lab(rows, days)
    clock_lab(rows, days, today="2026-02-20")


if __name__ == "__main__":
    main()
