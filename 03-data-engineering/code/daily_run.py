"""Lesson 3.16: run the pipeline of lesson 3.15 every day. Run on 24 December 2026; the lesson quotes no results.

It catches up on missed days, runs one at a time, checks each day before it is
published, and writes home/page.txt and home/status.json. Nothing here changes the
schedule of your computer: you do that yourself, with the line in the lesson.
Needs only Python, first_pipeline.py, fetch_lab.py, shop_api.py and shop_data.py.

    python code/daily_run.py                      the lab: mornings of January 2026, no waiting
    python code/daily_run.py data/daily_lab       the same, and keep the files (an empty folder)

By hand. Start "python code/shop_api.py --port 8103" in another terminal first:

    python code/daily_run.py run --home data/daily --today 2026-01-08 --first-day 2026-01-05
    python code/daily_run.py run --home data/daily --day 2026-01-07      one day again
    python code/daily_run.py late --home data/daily                      exit code 1 if late

Exit codes of run: 0 good, 1 a day failed, 3 another run is active.
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from fetch_lab import is_complete, read_orders, write_safely
from first_pipeline import clean, connect, land, publish, raw_folder, report_rows
from shop_api import order_documents, serve
from shop_data import TINY

log = logging.getLogger("daily_run")
GOOD, FAILED, BUSY = 0, 1, 3
OLD_LOCK = timedelta(hours=2)


class AlreadyRunning(Exception):
    """Another run holds the lock, or it was killed and left the lock behind."""


class CheckFailed(Exception):
    """The day was loaded, but it must not be published."""


def keep_going(step, day):
    """The normal hook: do nothing."""


# ---------- 1. Which days? ----------
def days_to_run(last_good, today):
    """Every day after last_good and before today, oldest first. Today is not over yet."""
    day, end = date.fromisoformat(last_good), date.fromisoformat(today)
    days = []
    while (day := day + timedelta(days=1)) < end:
        days.append(day.isoformat())
    return days


def day_before(day):
    return (date.fromisoformat(day) - timedelta(days=1)).isoformat()


# ---------- 2. One at a time ----------
@contextmanager
def one_at_a_time(path):
    """Hold a lock file for the time of the block. "x" fails if the file is already there."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock = open(path, "x", encoding="utf-8")
    except FileExistsError as error:
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        raise AlreadyRunning(text) from error
    try:
        with lock:
            lock.write(json.dumps({"process": os.getpid(), "started": utc_now().isoformat()}))
        yield
    finally:
        path.unlink(missing_ok=True)


def utc_now():
    return datetime.now(timezone.utc)


def is_old(lock_text, now):
    """True if the lock is older than two hours. False if it says nothing that we can read."""
    try:
        return now - datetime.fromisoformat(json.loads(lock_text)["started"]) > OLD_LOCK
    except (ValueError, KeyError):
        return False


# ---------- 3. Checks before anybody sees the day ----------
def check_day(day, home):
    """Compare raw, clean and the coming report rows. Return the problems; empty is good."""
    folder = raw_folder(day, home)
    if not is_complete(folder):
        return ["the raw folder is not complete"]
    problems = []
    raw_ids = [order["order_id"] for order in read_orders(folder)]
    with connect(home) as db:
        clean_ids = [row[0] for row in
                     db.execute("SELECT order_id FROM clean_orders WHERE day = ?", (day,))]
        paid = db.execute(
            "SELECT coalesce(sum(qty * unit_price_pence), 0) FROM clean_items WHERE order_id IN "
            "(SELECT order_id FROM clean_orders WHERE day = ? AND status = 'paid')",
            (day,)).fetchone()[0]
    if len(raw_ids) != len(set(raw_ids)):
        problems.append("an order is twice in the raw files")
    if set(raw_ids) != set(clean_ids):
        problems.append(f"raw has {len(set(raw_ids))} orders, clean has {len(clean_ids)}")
    reported = sum(pence for _, _, _, pence in report_rows(day, home))
    if reported != paid:
        problems.append(f"the report says {reported} pence, the paid items {paid}")
    promised = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["orders"]
    if not clean_ids and promised != 0:
        problems.append(f"no orders, but the source promised {promised}")
    return problems


def load_day(day, base_url, home, after=keep_going):
    """Land, clean, check, publish. An error leaves the old report rows of the day in place."""
    log.info("%s land: %s orders", day, land(day, base_url, home)["orders"])
    after("land", day)
    clean(day, home)
    log.info("%s clean: done", day)
    after("clean", day)
    problems = check_day(day, home)
    if problems:
        raise CheckFailed("; ".join(problems))
    publish(day, home)
    log.info("%s publish: done", day)
    after("publish", day)


# ---------- 4. Say what happened ----------
def read_status(home):
    """The status as a dict, or None if there never was one."""
    path = Path(home) / "status.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_status(home, last_good, message):
    write_safely(Path(home) / "status.json", json.dumps(
        {"last_good_day": last_good, "finished_at": utc_now().isoformat(timespec="seconds"),
         "message": message}, indent=2))


def write_page(home, last_good):
    """The page for the owner. It shows no day after the last good one."""
    with connect(home) as db:
        rows = db.execute("SELECT day, city, orders, sales_pence FROM daily_sales "
                          "WHERE day <= ? ORDER BY day, city", (last_good,)).fetchall()
    lines = ["Mossgate Plants: paid sales by day and city",
             f"Complete up to {date.fromisoformat(last_good):%A %d %B %Y}. "
             "A day without a row had no paid orders.", "",
             f"{'day':<10}  {'city':<10} {'orders':>6} {'pounds':>10}"]
    lines += [f"{day}  {city:<10} {orders:>6} {pence / 100:>10.2f}"
              for day, city, orders, pence in rows]
    write_safely(Path(home) / "page.txt", "\n".join(lines) + "\n")


def is_late(status, now, due="08:00"):
    """True if yesterday should be on the page by now and is not. Before due, the day before."""
    if status is None:
        return True
    missing_nights = 1 if now.time() >= time.fromisoformat(due) else 2
    expected = now.date() - timedelta(days=missing_nights)
    return date.fromisoformat(status["last_good_day"]) < expected


# ---------- 5. The whole morning ----------
def run_daily(today, base_url, home, first_day=None, only=None, after=keep_going):
    """Do all days that are due, or only one day again. Return an exit code.

    first_day is needed once, when there is no status file yet.
    """
    home = Path(home)
    try:
        with one_at_a_time(home / "run.lock"):
            return _run(today, base_url, home, first_day, only, after)
    except AlreadyRunning as error:
        if is_old(str(error), utc_now()):
            log.error("the lock is old, a person must look: %s", error)
        else:
            log.warning("another run is active, nothing done: %s", error)
        return BUSY


def _run(today, base_url, home, first_day, only, after):
    status = read_status(home)
    if status:
        last_good = status["last_good_day"]
    elif first_day:
        last_good = day_before(first_day)
    else:
        log.error("no status.json in %s: say where to start, with first_day", home)
        return FAILED
    message = f"{only} loaded again" if only else "nothing was due"
    code = GOOD
    for day in [only] if only else days_to_run(last_good, today):
        try:
            load_day(day, base_url, home, after)
        except Exception as error:                 # whatever it is: stop here and say so
            log.exception("%s failed", day)
            message, code = f"{day} failed: {type(error).__name__}: {error}", FAILED
            break
        if not only:
            last_good = day
            message = f"loaded up to {day}"
    write_page(home, last_good)
    write_status(home, last_good, message)         # last: from now on it is true
    return code


# ---------- 6. Checks and lab ----------
def check_by_hand():
    assert days_to_run("2026-01-07", "2026-01-12") == [
        "2026-01-08", "2026-01-09", "2026-01-10", "2026-01-11"]
    assert days_to_run("2026-02-27", "2026-03-02") == ["2026-02-28", "2026-03-01"]
    assert days_to_run("2026-01-11", "2026-01-12") == []
    status = {"last_good_day": "2026-01-07"}
    assert not is_late(status, datetime(2026, 1, 8, 8, 0))
    assert not is_late(status, datetime(2026, 1, 9, 6, 40))      # today's run may still come
    assert is_late(status, datetime(2026, 1, 9, 8, 0))
    assert is_late(None, datetime(2026, 1, 9, 8, 0))


def show(home, name, code=None):
    status = read_status(home)
    ended = "" if code is None else f"exit code {code}, "
    print(f"   {name}: {ended}complete up to {status['last_good_day']} ({status['message']})")


def lab(home):
    with serve(order_documents(TINY)) as base_url:
        print("1. Thursday 8 January: the first run")
        code = run_daily("2026-01-08", base_url, home, first_day="2026-01-05")
        show(home, "06:30", code)
        assert code == GOOD and read_status(home)["last_good_day"] == "2026-01-07"

        print("2. Four mornings on which nobody starts it")
        for morning in ["2026-01-09", "2026-01-10", "2026-01-11", "2026-01-12"]:
            late = is_late(read_status(home), datetime.fromisoformat(f"{morning}T08:00"))
            print(f"   {morning} 08:00: late: {late}")
            assert late

        print("3. Monday 12 January, 09:00: catch up, and a second program starts in the middle")
        second = []

        def start_another(step, day):
            if (step, day) == ("clean", "2026-01-09"):
                before = read_status(home)
                command = [sys.executable, __file__, "run", "--url", base_url,
                           "--home", str(home), "--today", "2026-01-12"]
                second.append(subprocess.run(command, capture_output=True).returncode)
                assert read_status(home) == before

        code = run_daily("2026-01-12", base_url, home, after=start_another)
        print(f"   the second program: exit code {second[0]}")
        show(home, "the first program", code)
        assert second == [BUSY] and code == GOOD
        assert read_status(home)["last_good_day"] == "2026-01-11"
        orders = json.loads((raw_folder("2026-01-08", home) / "manifest.json").read_text())["orders"]
        print(f"   8 January has {orders} orders, and the source said so: published as an empty day")
        assert orders == 0

        print("4. Tuesday 13 January: a raw page is cut after it landed")

        def cut_a_page(step, day):
            if step == "land":
                page = raw_folder(day, home) / "page-0001.json"
                page.write_bytes(page.read_bytes()[:-20])

        code = run_daily("2026-01-13", base_url, home, after=cut_a_page)
        show(home, "06:30", code)
        assert code == FAILED and read_status(home)["last_good_day"] == "2026-01-11"

    print("5. The API does not answer, which is not the same as zero orders")
    code = run_daily("2026-01-13", base_url, home)
    show(home, "07:00", code)
    assert code == FAILED and read_status(home)["last_good_day"] == "2026-01-11"

    with serve(order_documents(TINY)) as base_url:
        print("6. A killed run has left its lock, three hours ago")
        lock = home / "run.lock"
        started = (utc_now() - timedelta(hours=3)).isoformat()
        lock.write_text(json.dumps({"process": 4711, "started": started}), encoding="utf-8")
        code = run_daily("2026-01-13", base_url, home)
        print(f"   exit code {code}, lock still there: {lock.exists()}")
        assert code == BUSY and lock.exists()
        lock.unlink()                                       # a person looked, and decided
        code = run_daily("2026-01-13", base_url, home)
        show(home, "after a person removed it", code)
        assert code == GOOD and read_status(home)["last_good_day"] == "2026-01-12"

        print("7. One day again, and the page")
        code = run_daily("2026-01-13", base_url, home, only="2026-01-07")
        show(home, "7 January again", code)
        assert code == GOOD and read_status(home)["last_good_day"] == "2026-01-12"
    with connect(home) as db:
        assert db.execute("SELECT sum(sales_pence) FROM daily_sales").fetchone()[0] == 11600
    print((home / "page.txt").read_text(encoding="utf-8"))


def run_lab(folder):
    """The lab writes its log to run.log in its own folder, so that the screen stays readable."""
    handler = logging.FileHandler(folder / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_LINE))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        lab(folder)
    finally:
        log.removeHandler(handler)
        handler.close()


LOG_LINE = "%(asctime)s %(levelname)s %(message)s"


def shop_now():
    """The time on the shop's own clock (lesson 3.11)."""
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Europe/London")).replace(tzinfo=None)


def command_line(arguments):
    parser = argparse.ArgumentParser(description="The daily run of lesson 3.16.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="load every day that is due")
    run.add_argument("--url", default="http://127.0.0.1:8103", help="address of the API")
    run.add_argument("--home", required=True, help="folder for all results")
    run.add_argument("--today", help="default: today on the shop's clock")
    run.add_argument("--first-day", help="needed once, when there is no status file")
    run.add_argument("--day", help="load only this day again")
    late = commands.add_parser("late", help="exit code 1 if the page is late")
    late.add_argument("--home", required=True)
    late.add_argument("--now", help="for example 2026-01-13T08:00; default: the shop's clock")
    options = parser.parse_args(arguments)
    if options.command == "run":
        logging.basicConfig(level=logging.INFO, format=LOG_LINE)
        today = options.today or shop_now().date().isoformat()
        return run_daily(today, options.url, options.home, options.first_day, options.day)
    status = read_status(options.home)
    now = datetime.fromisoformat(options.now) if options.now else shop_now()
    late = is_late(status, now)
    print(f"{'LATE' if late else 'on time'}: complete up to "
          f"{status['last_good_day'] if status else 'nothing yet'}")
    return 1 if late else 0


def main():
    arguments = sys.argv[1:]
    if arguments and (arguments[0] in ("run", "late") or arguments[0].startswith("-")):
        return command_line(arguments)
    check_by_hand()
    if arguments:
        folder = Path(arguments[0])
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            print(f"{folder} is not empty. Give the lab a new folder.")
            return 1
        run_lab(folder)
        print(f"The files are in {folder}. Read status.json, page.txt and run.log.")
    else:
        with tempfile.TemporaryDirectory() as folder:
            run_lab(Path(folder))
    return 0


if __name__ == "__main__":
    sys.exit(main())
