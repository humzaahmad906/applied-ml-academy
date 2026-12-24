"""Project 2 (lesson 3.17): check your pipeline, step by step, then on 14 mornings. Run on 24 December 2026.

    python code/project_small_pipeline/check.py              all steps in order, then the two weeks
    python code/project_small_pipeline/check.py --step 3     one step alone
    python code/project_small_pipeline/check.py --seed 21    other orders, for the final score

It stops at the first step that is not right yet, and says what to look at. Your results
stay in code/project_small_pipeline/out/<seed>/, so that you can open them.
Nothing here changes the schedule of your computer.
"""
import argparse
import csv
import importlib
import json
import logging
import re
import shutil
import sqlite3
import subprocess
import sys
import traceback
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]                # this folder, and the lab files above it

import feeds  # noqa: E402
from fetch_lab import Incomplete, checksum, is_complete, read_orders  # noqa: E402

DAYS = feeds.DAYS
START = "2026-05-31"                                       # the day before the first one
MORNINGS = [feeds.next_day(day) for day in DAYS]           # 2 to 15 June
OFF = ["2026-06-12", "2026-06-13"]                         # the computer is off
DOUBLE, CUT = "2026-06-08", "2026-06-07"
SECOND = ("import sys; sys.path[:0] = {path!r}; from pathlib import Path; import {module}; "
          "sys.exit({module}.run_morning({today!r}, {url!r}, Path({drop!r}), Path({home!r})))")

HINTS = {                                                  # part of an error message -> where to look
    "UNIQUE constraint failed: clean_payments": "A payment arrived twice. What should an INSERT do when "
        "payment_id is already there? Lesson 3.6, section 6 (upsert).",
    "NOT NULL constraint failed: daily_sales.city": "Orders without a known city belong to 'unknown'. "
        "Lesson 3.15 uses coalesce for this, in SELECT and in GROUP BY.",
    "UNIQUE constraint failed": "The row is already there, perhaps from an earlier run. Is there a DELETE "
        "of the day before the INSERT? Lesson 3.15, section 5.",
    "no such table: clean_payments": "Add a CREATE TABLE IF NOT EXISTS for clean_payments to SCHEMA (step 3).",
    "cannot start a transaction within a transaction": "You are inside a transaction already. Use "
        "'with transaction(db):' once, around everything that belongs together.",
    "database is locked": "Another connection is still writing. Do not open a second 'with connect(home)' "
        "inside a transaction.",
    "CHECK constraint failed": "The database refused a value. Print the row. A number from a CSV file is "
        "text until you use int().",
    "supply a value for binding": "The name after the colon must be a key of your dict. Print one dict. "
        "split_order calls the day 'ordered_on'.",
    "binding": "The number of ? and the number of values are not the same. One value needs a comma: (day,)",
}


class NotRight(Exception):
    """One thing is not right yet. The text is for the student."""


def need(condition, message):
    if not condition:
        raise NotRight(message)


# ---------- 1. Run the student's code, and explain what goes wrong ----------
def load_module(name):
    try:
        return importlib.import_module(name)
    except SyntaxError as error:
        raise NotRight(f"Python cannot read {Path(error.filename or name).name}, line {error.lineno}: {error.msg}\n"
                       f"    {(error.text or '').strip()}\nLook at this line and at the one above it.") from None
    except Exception as error:
        raise NotRight(explain(error, name)) from None


def explain(error, module):
    """One short text instead of a long trace: what happened, where in your file, and a hint."""
    if isinstance(error, NotImplementedError):
        return f"This is not written yet ({error}). Open {module}.py, write the function, and run the check again."
    text = f"Your program stopped with {type(error).__name__}: {error}"
    own = [f for f in traceback.extract_tb(error.__traceback__) if Path(f.filename).stem == module]
    if own:
        text += f"\nIn {module}.py, line {own[-1].lineno}, in {own[-1].name}:\n    {own[-1].line}"
    hint = next((hint for part, hint in HINTS.items() if part in str(error)), None)
    return text + (f"\nHint: {hint}" if hint else "")


class Student:
    """Calls the functions of the module. Every error becomes a NotRight with a short text."""

    def __init__(self, name):
        self.name, self.module = name, load_module(name)

    def call(self, function, *arguments, allow=()):
        action = getattr(self.module, function, None)
        need(callable(action), f"{self.name}.py has no function {function}. Was it renamed?")
        try:
            return action(*arguments)
        except allow:
            raise
        except (Exception, SystemExit) as error:
            raise NotRight(f"While the check called {function}:\n{explain(error, self.name)}") from None

    def refuses(self, function, *arguments, why):
        try:
            self.call(function, *arguments, allow=(Incomplete,))
        except Incomplete:
            return
        raise NotRight(why)


# ---------- 2. Read the results, and compare ----------
def query(home, sql):
    path = Path(home) / "report.db"
    need(path.exists(), f"There is no {path.name} in {home}. Use 'with connect(home) as db:' to open it.")
    with closing(sqlite3.connect(path)) as db:
        try:
            return db.execute(sql).fetchall()
        except sqlite3.Error as error:
            raise NotRight(f"The check could not read report.db: {error}\nThe query was: {sql}") from None


def read_sales(home):
    rows = query(home, "SELECT day, city, orders, sales_pence FROM daily_sales")
    keys = [row[:2] for row in rows]
    twice = [key for key in keys if keys.count(key) > 1]
    need(not twice, f"daily_sales has more than one row for {twice[:1]}. A reader would count the day twice.\n"
                    "Hint: DELETE the day before the INSERT, and keep the primary key (day, city). Lesson 3.15, section 5.")
    return {(day, city): (n, pence) for day, city, n, pence in rows}


def read_unpaid(home):
    return dict(query(home, "SELECT order_id, owed_pence FROM unpaid"))


def read_review(home):
    path = Path(home) / "review.csv"
    need(path.exists(), f"There is no review.csv in {home}.")
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        need(reader.fieldnames == ["day", "order_id", "city_as_sent"],
             f"The first line of review.csv must be day,order_id,city_as_sent. It is: {reader.fieldnames}")
        return [(int(row["order_id"]), row["city_as_sent"]) for row in reader]


def last_good(home):
    path = Path(home) / "status.json"
    need(path.exists(), f"There is no status.json in {home}. Call write_status at the end of run_morning, "
                        "also when a day failed.")
    return json.loads(path.read_text(encoding="utf-8")).get("last_good_day")


def compare_sales(home, month, day):
    ours, right = read_sales(home), feeds.expected(month, day)[0]
    need(ours, "The table daily_sales is empty.")
    later = sorted({d for d, _ in ours if d > day})
    need(not later, f"daily_sales has rows for {later[0] if later else ''}, but only the days up to {day} are good.")
    for key in sorted(right.keys() | ours.keys(), key=str):
        if ours.get(key) == right.get(key):
            continue
        (d, city), mine, truth = key, ours.get(key), right.get(key)
        text = (f"daily_sales, {d}, {city!r}:\n"
                f"    yours: {show(mine)}\n    right: {show(truth)}")
        hint = ""
        if truth is None:
            hint = ("This is not one of the cities. Does every city go through tidy_city?"
                    if city not in {c for _, c in right} else "Which orders are in this row?")
        elif mine is None:
            hint = ("Was this day loaded at all? If only the first day is missing: FIRST_DAY is the first day to "
                    "load, so the last good day before it is day_before(FIRST_DAY)." if d not in {d for d, _ in ours}
                    else "Orders without a known city belong to 'unknown'. Lesson 3.15 uses coalesce for this."
                    if city == "unknown" else "Was a city left out?")
        elif mine[1] == truth[1]:
            hint = "The money is right and the count is not. After the join, an order with two items is two rows."
        elif mine[1] == 2 * truth[1]:
            hint = "This is exactly double. Was the day added a second time?"
        elif mine == feeds.expected(month, day, ("paid", "unpaid", "cancelled"))[0].get(key):
            hint = "These are all orders. Sales count only orders with status 'paid'."
        elif mine == feeds.expected(month, day, ("paid", "unpaid"))[0].get(key):
            hint = "Orders with status 'unpaid' are in it. Sales count only orders with status 'paid'."
        raise NotRight(text + (f"\nHint: {hint}" if hint else ""))


def show(row):
    return "no row" if row is None else f"{row[0]} orders, {row[1]} pence"


def compare_unpaid(home, month, day):
    ours, right = read_unpaid(home), feeds.expected(month, day)[1]
    for order_id in sorted(right.keys() | ours.keys()):
        mine, truth = ours.get(order_id), right.get(order_id)
        if mine == truth:
            continue
        order = month["orders"][order_id]
        paid = order["value"] - (truth or 0)
        text = (f"unpaid, order {order_id} ({order['day']}, status {order['status']}, items {order['value']} pence):\n"
                f"    yours: {'not in the list' if mine is None else f'owes {mine}'}\n"
                f"    right: {'not in the list' if truth is None else f'owes {truth}'}")
        if order["status"] == "cancelled":
            hint = "Nobody has to pay for a cancelled order."
        elif mine is None and paid == 0:
            hint = ("This order has no payment at all. An inner join loses it (lesson 3.3: LEFT JOIN). After a "
                    "LEFT JOIN its sum is NULL, and no comparison with NULL is true: use coalesce(..., 0).")
        elif mine is None and order["status"] == "paid":
            hint = (f"{paid} pence were paid, which is only a part. The status says 'paid', but the payments decide. "
                    "Do you filter on the status, or count a payment twice?")
        elif mine is None:
            hint = f"{paid} pence were paid, which is only a part. Is a payment counted twice?"
        elif paid and not query(home, f"SELECT 1 FROM clean_payments WHERE order_id = {order_id}"):
            hint = ("clean_payments has no payment for this order, and one was sent. "
                    "Are the payments landed before clean runs?")
        elif truth is None and 2 * mine == order["value"]:
            hint = "It was paid in two equal halves, and one is lost. Is there a DISTINCT in your sum of the payments?"
        else:
            hint = ("Add up the items per order, add up the payments per order, and join the two sums. "
                    "If you join the rows first, they multiply (lesson 3.3).")
        raise NotRight(f"{text}\nHint: {hint}")


def compare_review(home, month, day):
    ours, right = read_review(home), feeds.expected(month, day)[2]
    need(len(ours) == len(set(ours)), "An order is in review.csv twice. Write the whole file new each time, "
                                      "and do not add to the end.")
    extra, missing = dict(set(ours) - set(right.items())), dict(set(right.items()) - set(ours))
    need(not extra, f"review.csv has a line that does not belong there (or was changed): "
                    f"order {min(extra, default='')}, city {extra.get(min(extra, default=''))!r}\n"
                    "It is only for a city that was typed and that nobody knows. "
                    "A guest has no city, so there is nothing to look at.")
    need(not missing, f"review.csv does not have this order with the city exactly as it was sent: {missing}")


def compare_all(home, month, day):
    compare_sales(home, month, day)
    compare_unpaid(home, month, day)
    compare_review(home, month, day)


def results(home):
    """Everything that must be the same after a second run."""
    return {"daily_sales": read_sales(home), "unpaid": read_unpaid(home), "review.csv": read_review(home)}


def raw_files(home, up_to=DAYS[-1]):
    """Checksum of each raw file that belongs to a good day."""
    raw = Path(home) / "raw"
    return {str(path.relative_to(raw)): checksum(path) for path in sorted(raw.rglob("*"))
            if path.is_file() and any(day in path.parts for day in DAYS if day <= up_to)}


# ---------- 3. The seven steps ----------
class Place:
    """A new, empty folder for one check, with a home and a drop folder in it."""

    def __init__(self, out, name):
        self.folder = out / name
        shutil.rmtree(self.folder, ignore_errors=True)
        self.home, self.drop = self.folder / "home", self.folder / "drop"
        self.home.mkdir(parents=True)
        self.drop.mkdir()


def step_1(student, month, place):
    with feeds.serve_month(month) as url:
        for day in DAYS[:2]:
            student.call("land_orders", day, url, place.home)
            folder = place.home / "raw" / "orders" / day
            need((folder / "manifest.json").exists(),
                 f"There is no manifest.json in {folder}.\n"
                 "fetch_orders of lesson 3.13 writes it. raw_folder(day, home) gives the right folder.")
            need(is_complete(folder), f"The files in {folder} are not the ones that the manifest names.")
            ours = {order["order_id"] for order in read_orders(folder)}
            right = {i for i, order in month["orders"].items() if order["day"] == day}
            need(ours == right, f"{day}: you saved {len(ours)} orders, the shop has {len(right)}.\n"
                                "Fewer: did you read all pages? More: did you give the day to fetch_orders?")


def step_2(student, month, place):
    for morning in MORNINGS[:5]:
        feeds.drop_payments(month, place.drop, morning)
    day = DAYS[0]
    student.call("land_payments", day, place.drop, place.home)
    same_payments(place, day)
    student.refuses("land_payments", "2026-06-20", place.drop, place.home,
                    why="There is no file for 20 June, and land_payments ended without an error.\n"
                        "No file is not the same as no payments. If the list of files is empty, raise Incomplete.")
    feeds.drop_payments(month, place.drop, CUT)
    student.refuses("land_payments", feeds.CUT_DAY, place.drop, place.home,
                    why="The file of 6 June has fewer rows than its manifest says, and land_payments took it.\n"
                        "read_drop(path, manifest) of lesson 3.13 raises Incomplete for such a file.")
    for morning in MORNINGS[6:10]:
        feeds.drop_payments(month, place.drop, morning)
    student.call("land_payments", "2026-06-10", place.drop, place.home)
    same_payments(place, "2026-06-10")


def same_payments(place, day):
    folder = place.home / "raw" / "payments" / day
    for sent in sorted(place.drop.glob(f"payments-{day}*")):
        copy = folder / sent.name
        need(copy.exists(), f"{sent.name} is in the drop folder, but not in {folder}.\n"
                            "A day can have more than one file, and each file has a manifest. Copy all of them.")
        need(copy.read_bytes() == sent.read_bytes(),
             f"The copy of {sent.name} is not the same as the original. Copy the bytes: "
             "write_safely(target, path.read_bytes())")


def land(student, month, place, url, days):
    for day in days:
        feeds.drop_payments(month, place.drop, feeds.next_day(day))
        student.call("land_orders", day, url, place.home)
        student.call("land_payments", day, place.drop, place.home)


def step_3(student, month, place):
    for text, right in [("Leeds", "Leeds"), ("LEEDS ", "Leeds"), (" leeds", "Leeds"), ("Lodnon", None), (None, None)]:
        ours = student.call("tidy_city", text)
        need(ours == right, f"tidy_city({text!r}) gives {ours!r}. It should give {right!r}.")
    with feeds.serve_month(month) as url:
        land(student, month, place, url, DAYS[:4])
    for day in DAYS[:4]:
        student.call("clean", day, place.home)
    right = {i: o for i, o in month["orders"].items() if o["day"] <= DAYS[3]}
    ours = {i: (day, city, sent) for i, day, city, sent in
            query(place.home, "SELECT order_id, day, city, city_as_sent FROM clean_orders")}
    need(ours.keys() == right.keys(), f"clean_orders has {len(ours)} orders after four days. It should have {len(right)}.")
    for order_id, order in right.items():
        day, city, sent = ours[order_id]
        need(day == order["day"], f"clean_orders, order {order_id}: the day is {day!r}, and should be {order['day']!r}.")
        need((city or "unknown") == order["city"],
             f"clean_orders, order {order_id}: the city is {city!r}. The API sent {order['typed'] or order['city']!r}, "
             f"so it should be {None if order['city'] == 'unknown' else order['city']!r}.")
        need(order["typed"] is None or sent == order["typed"],
             f"clean_orders, order {order_id}: city_as_sent is {sent!r}, and the API sent {order['typed']!r}.\n"
             "Keep it exactly as it came. The review list needs it.")
    amount = query(place.home, "SELECT count(*), coalesce(sum(qty * unit_price_pence), 0) FROM clean_items")[0][1]
    truth = sum(o["value"] for o in right.values())
    need(amount == truth, f"The items in clean_items are worth {amount} pence. The shop has {truth}.")
    rows = [row for day in DAYS[:4] for row in month["payments"][day]]
    n, amount, kind = query(place.home, "SELECT count(*), sum(amount_pence), max(typeof(amount_pence)) "
                                        "FROM clean_payments")[0]
    truth = sum(row["amount_pence"] for row in rows)
    need((n, amount) == (len(rows), truth), f"clean_payments has {n} rows and {amount} pence. "
                                            f"The four files have {len(rows)} rows and {truth} pence."
         + ("\nHint: which columns are the key? Two payments may have the same order and the same amount."
            if 0 < n < len(rows) else ""))
    need(kind == "integer", "amount_pence in clean_payments is text. Declare it INTEGER, and use int().")


def step_4(student, month, place):
    with feeds.serve_month(month) as url:
        land(student, month, place, url, DAYS[:4])
    for day in DAYS[:4]:
        student.call("clean", day, place.home)
        student.call("publish", day, place.home)
    compare_all(place.home, month, DAYS[3])


def step_5(student, month, place):
    with feeds.serve_month(month) as url:
        for morning in MORNINGS[:10]:                       # whole files, and day 9 sent again
            feeds.drop_payments(month, place.drop, morning)
        for day in DAYS[:4]:
            student.call("load_day", day, url, place.drop, place.home)
        compare_all(place.home, month, DAYS[3])
        before = results(place.home)
        for day in DAYS[:4]:
            student.call("load_day", day, url, place.drop, place.home)
        for name, content in results(place.home).items():
            need(content == before[name], f"The first four days ran a second time, and {name} is not the same as before.\n"
                                          "Hint: for a day, DELETE and then INSERT (lesson 3.15, section 5). For "
                                          "payments, which key says that a row is already there (lesson 3.6, section 6)?")
        half_a_publish(student, place, before)
        one_transaction(student, place, before)
        for day in DAYS[4:10]:
            student.call("load_day", day, url, place.drop, place.home)
        compare_all(place.home, month, DAYS[9])


def half_a_publish(student, place, before):
    """Make the database refuse every new sales row, publish a good day again, and look what is left."""
    with closing(sqlite3.connect(place.home / "report.db")) as db:
        db.execute("CREATE TRIGGER stop_here BEFORE INSERT ON daily_sales "
                   "BEGIN SELECT RAISE(ABORT, 'the check stopped this on purpose'); END")
        db.commit()
    try:
        student.module.publish(DAYS[3], place.home)
    except Exception:                                      # any error will do: we only look at what is left
        pass
    ours = read_sales(place.home)
    with closing(sqlite3.connect(place.home / "report.db")) as db:
        db.execute("DROP TRIGGER stop_here")
        db.commit()
    need(ours == before["daily_sales"],
         f"The check stopped publish between its DELETE and its INSERT. Now {DAYS[3]} is gone from daily_sales.\n"
         "Hint: put both into one 'with transaction(db):'. Lesson 3.15, section 5.")


def one_transaction(student, place, before):
    """Damage one table, make the database refuse the other, and publish. Nothing may be saved."""
    for blocked, other, damage in [
            ("unpaid", "daily_sales", f"DELETE FROM daily_sales WHERE day = '{DAYS[3]}'"),
            ("daily_sales", "unpaid", "DELETE FROM unpaid")]:
        with closing(sqlite3.connect(place.home / "report.db")) as db:
            db.execute(damage)
            db.execute(f"CREATE TRIGGER stop_here BEFORE INSERT ON {blocked} "
                       "BEGIN SELECT RAISE(ABORT, 'the check stopped this on purpose'); END")
            db.commit()
        damaged = results(place.home)
        try:
            student.module.publish(DAYS[3], place.home)
        except Exception:                                  # any error will do: we only look at what is left
            pass
        ours = results(place.home)
        with closing(sqlite3.connect(place.home / "report.db")) as db:
            db.execute("DROP TRIGGER stop_here")
            db.commit()
        for table in ("daily_sales", "unpaid"):
            need(ours[table] == damaged[table],
                 f"The check stopped publish while it wrote {blocked}, and {table} was changed all the same.\n"
                 "A reader could now see new sales with old debts, or no debts at all.\n"
                 "Hint: one 'with transaction(db):' around both tables.")
        student.call("publish", DAYS[3], place.home)       # repair the damage
        need(results(place.home) == before, f"The check removed rows from {other}, and publish did not bring them back.")


def morning_run(student, today, url, place, wanted):
    code = student.call("run_morning", today, url, place.drop, place.home)
    if code == wanted:
        return
    text = f"On the morning of {today}, run_morning gave {code!r}. It should give {wanted}."
    if code is None:
        text += "\nHint: a function without return gives None."
    elif code == 3:
        text += "\n3 means that another run is active, and none is. Does the lock go away after an error too?"
    elif wanted == 1:
        text += "\nThe payments file of 6 June was cut, so the day must fail and wait."
    elif code == 1:
        status = place.home / "status.json"
        message = json.loads(status.read_text(encoding="utf-8")).get("message") if status.exists() else None
        text += f"\n1 means that a day failed. The status says: {message}"
        if today in str(message):
            text += "\nToday is not over, so it must wait. days_to_run of lesson 3.16 leaves it out."
        text += f"\nIf you used log.exception, the whole error is in {place.folder / 'run.log'}"
    raise NotRight(text)


def need_last_good(place, today, wanted):
    ours = last_good(place.home)
    hint = ""
    if ours is not None and ours >= today:
        hint = "\nToday is not over, so it must wait. days_to_run of lesson 3.16 leaves it out."
    elif ours is not None and ours > wanted:
        hint = "\nA day before that one failed. Stop at the first failure (break), or the page has a hole."
    elif ours is not None and ours < wanted:
        hint = "\nWas the status written on every morning, also after a day that failed?"
    need(ours == wanted, f"After the morning of {today}, last_good_day is {ours!r}. It should be {wanted!r}.{hint}")


def second_program(student, today, url, place):
    """Start the pipeline in a new process while the first one waits for the API. Return what was wrong."""
    def state():
        report = place.home / "report.db"
        tables = results(place.home) if report.exists() and (place.home / "review.csv").exists() else None
        return tables, raw_files(place.home), last_good(place.home) if (place.home / "status.json").exists() else None

    before = state()
    code = SECOND.format(path=sys.path[:], module=student.name,
                         today=today, url=url, drop=str(place.drop), home=str(place.home))
    try:
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=8)
    except subprocess.TimeoutExpired:
        return "The second program was still running after 8 seconds. It should stop at once, and not wait."
    if done.returncode != 3:
        last = (done.stderr.strip().splitlines() or ["no message"])[-1]
        return (f"A second program started in the middle of the run. Its exit code was {done.returncode}, not 3 "
                f"(its last line: {last}).\nHint: 'with one_at_a_time(home / \"run.lock\"):' around everything, "
                "before any work, and return BUSY for AlreadyRunning.")
    if state() != before:
        return "The second program gave exit code 3, but it changed files first. Take the lock before any work."
    return None


def double_start(student, month, today, place, wanted=0):
    """One morning in which a second program starts. Return what was wrong with the second one."""
    found, address = [], []
    with feeds.serve_month(month, lambda: found.append(second_program(student, today, address[0], place))) as url:
        address.append(url)
        morning_run(student, today, url, place, wanted)
    need(found, f"On the morning of {today}, run_morning never asked the API. Which days are due?")
    return found[0]


def step_6(student, month, place):
    with feeds.serve_month(month) as url:
        for today in MORNINGS[:3]:
            feeds.drop_payments(month, place.drop, today)
            morning_run(student, today, url, place, 0)
            need_last_good(place, today, START if today == DAYS[0] else before_day(today))
        morning_run(student, MORNINGS[2], url, place, 0)    # nothing is due
        need_last_good(place, MORNINGS[2], DAYS[2])
        compare_all(place.home, month, DAYS[2])
        for today in MORNINGS[3:7]:                         # three quiet mornings, then a cut file
            feeds.drop_payments(month, place.drop, today)
        whole = (place.drop / f"payments-{feeds.CUT_DAY}.csv").read_bytes()
        feeds.drop_payments(month, place.drop, CUT)
        morning_run(student, DOUBLE, url, place, 1)
        need_last_good(place, DOUBLE, DAYS[4])              # day 7 is fine, and waits behind day 6
        compare_sales(place.home, month, DAYS[4])
        (place.drop / f"payments-{feeds.CUT_DAY}.csv").write_bytes(whole)
    problem = double_start(student, month, DOUBLE, place)
    need(problem is None, problem)
    need_last_good(place, DOUBLE, DAYS[6])
    compare_all(place.home, month, DAYS[6])


def before_day(day):
    return DAYS[DAYS.index(day) - 1] if day in DAYS else DAYS[-1]


def late_at(student, place, moment, wanted, why):
    ours = student.call("is_late", place.home, datetime.fromisoformat(moment))
    need(ours is wanted, f"is_late gives {ours!r} for {moment.replace('T', ' ')}. It should give {wanted}.\n{why}")


def step_7(student, month, place):
    late_at(student, place, "2026-06-02T08:00", True, "There is no status.json yet, so nothing was ever loaded.")
    with feeds.serve_month(month) as url:
        for today in MORNINGS[:3]:
            feeds.drop_payments(month, place.drop, today)
        morning_run(student, "2026-06-04", url, place, 0)
    for moment, wanted, why in [
            ("2026-06-04T08:00", False, "The last good day is 3 June. Yesterday is there."),
            ("2026-06-05T06:40", False, "The last good day is 3 June. Before 08:00, today's run may still come."),
            ("2026-06-05T08:00", True, "The last good day is 3 June, and yesterday was the 4th."),
            ("2026-06-06T06:40", True, "The last good day is 3 June. Even before 08:00, the 4th should be there.")]:
        late_at(student, place, moment, wanted, why)
    need_page(place, "2026-06-03")


def need_page(place, good):
    """The first date on the page must be the last good day. The rest of the layout is free."""
    page = place.home / "page.txt"
    need(page.exists(), "There is no page.txt. Write write_page, and call it in run_morning before write_status.")
    first = re.search(r"\d{4}-\d{2}-\d{2}", page.read_text(encoding="utf-8"))
    need(first and first[0] == good, f"The first date on page.txt is {first[0] if first else 'missing'}. It should be "
                                     f"the last good day, {good}, in this form and above everything else.")


STEPS = {1: ("land the orders", step_1), 2: ("land the payments", step_2),
         3: ("clean, with cities and payments", step_3), 4: ("publish the tables and the review list", step_4),
         5: ("the same day twice", step_5), 6: ("the morning: due days, status and lock", step_6),
         7: ("late or not, and the page", step_7)}


# ---------- 4. Fourteen mornings ----------
MARKS = ["right to the penny on every morning", "a second run of each morning changes nothing",
         "6 June never appears half", "the second program changed nothing", "payments of 9 June counted once",
         "caught up on 14 June", "is_late is right on all 14 mornings", "raw files unchanged since they landed"]


@contextmanager
def marking(problems, mark, today):
    """Write the first problem of a mark down, and go on."""
    try:
        yield
    except NotRight as error:
        problems.setdefault(MARKS[mark], f"First seen on the morning of {today}.\n{error}")


def two_weeks(student, month, place):
    """Play 2 to 15 June with run_morning and is_late only. Return {mark: first problem}."""
    problems, landed, good = {}, {}, START
    for today in MORNINGS:
        feeds.drop_payments(month, place.drop, today)
        if today not in OFF:
            wanted = 1 if today == CUT else 0
            good = DAYS[4] if today == CUT else before_day(today)
            if today == DOUBLE:
                problem = double_start(student, month, today, place)
                if problem:
                    problems[MARKS[3]] = problem
            with feeds.serve_month(month) as url:
                if today != DOUBLE:
                    morning_run(student, today, url, place, wanted)
                with marking(problems, 0, today):
                    need_last_good(place, today, good)
                    compare_all(place.home, month, good)
                before = results(place.home)
                with marking(problems, 1, today):
                    morning_run(student, today, url, place, wanted)
                    need(results(place.home) == before, "The tables or review.csv changed.")
                    need_last_good(place, today, good)
        if today == CUT:
            with marking(problems, 2, today):
                rows = [key for key in read_sales(place.home) if key[0] == feeds.CUT_DAY]
                orders = [i for i in read_unpaid(place.home) if month["orders"][i]["day"] == feeds.CUT_DAY]
                need(not rows and not orders, "The payments file of 6 June was cut, and the day is in the report.")
                need_page(place, good)
        if today == "2026-06-11":
            with marking(problems, 4, today):
                order_id, right = month["part_paid"], feeds.expected(month, good)[1]
                ours = read_unpaid(place.home).get(order_id)
                need(ours == right[order_id], f"Order {order_id} is paid in part and owes {right[order_id]} pence. "
                     f"Your table unpaid says: {ours}.\nWhat is the key of a payment?")
        if today == "2026-06-14":
            with marking(problems, 5, today):
                need_last_good(place, today, "2026-06-13")
                need_page(place, "2026-06-13")
        with marking(problems, 6, today):
            wanted = today in OFF or today == CUT
            late_at(student, place, f"{today}T08:00", wanted, f"The last good day is {good}.")
        with marking(problems, 7, today):
            now = raw_files(place.home, good)
            for kind in ["orders", "payments"]:
                for day in [d for d in DAYS if d <= good]:
                    need(any(Path(name).parts[:2] == (kind, day) for name in now),
                         f"There are no files in raw/{kind}/{day}.")
            changed = [name for name in landed if now.get(name) != landed[name]]
            need(not changed, f"This raw file is not as it was when its day was loaded: {changed[:1]}")
            landed.update(now)
    return problems


# ---------- 5. Say it ----------
def short(text):
    """Paths as you type them in the folder 03-data-engineering/."""
    return str(text).replace(f"{HERE.parents[1]}/", "")


def say(ok, name, text=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    for line in short(text).splitlines():
        print(f"      {line}")


@contextmanager
def log_to(path):
    """The log of the student's program goes to a file, so that the screen stays short."""
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()


def check_step(student, month, out, number):
    name, action = STEPS[number]
    place = Place(out, f"step-{number}")
    try:
        with log_to(place.folder / "run.log"):
            action(student, month, place)
    except NotRight as error:
        say(False, f"step {number}: {name}", str(error))
        print(f"\nThe files of this check are in {short(place.folder)}")
        print(f"The lesson has more about step {number}. When you have changed something, run the check again.")
        return False
    say(True, f"step {number}: {name}")
    return True


def check_weeks(student, month, out):
    place = Place(out, "two-weeks")
    print("\nTwo weeks in June, played with run_morning and is_late only:")
    try:
        with log_to(place.folder / "run.log"):
            problems = two_weeks(student, month, place)
    except NotRight as error:
        say(False, "the two weeks could not be played to the end", str(error))
        print(f"\nThe files are in {short(place.folder)}")
        return False
    for mark in MARKS:
        say(mark not in problems, mark, problems.get(mark, ""))
    print(f"\nThe results are in {short(place.home)}")
    return not problems


def main():
    parser = argparse.ArgumentParser(description="Check the pipeline of Project 2.")
    parser.add_argument("--module", default="pipeline", help="another file to check, for example my_pipeline")
    parser.add_argument("--step", type=int, choices=STEPS, help="check only this step")
    parser.add_argument("--seed", type=int, default=7, help="another number gives other orders")
    options = parser.parse_args()
    try:
        student = Student(options.module.removesuffix(".py"))
    except NotRight as error:
        say(False, f"open {options.module}", str(error))
        return 1
    out = HERE / "out" / str(options.seed)
    month = feeds.make_month(options.seed)
    for number in [options.step] if options.step else STEPS:
        if not check_step(student, month, out, number):
            return 1
    if options.step:
        return 0
    if not check_weeks(student, month, out):
        return 1
    print(f"All marks passed with seed {options.seed}. "
          + ("Now try a seed that you have never used, for example --seed 21."
             if options.seed == 7 else "Fill in report.md."))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt as stopped:
        print("\nStopped by Ctrl+C.")
        own = [f for f in traceback.extract_tb(stopped.__traceback__) if Path(f.filename).parent == HERE
               and Path(f.filename).name not in ("check.py", "feeds.py")]
        if own:
            print(f"It was in {Path(own[-1].filename).name}, line {own[-1].lineno}: {own[-1].line}\n"
                  "If this took very long: does your loop ever end?")
        sys.exit(1)
