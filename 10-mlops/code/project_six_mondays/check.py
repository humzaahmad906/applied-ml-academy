"""Project 2: tests your job.py. It plays the six Mondays in an empty folder, always with the invented shop.

Tried on the invented shop on 25 December 2026, with the solution and with broken copies of it.
From the course folder:

    python code/project_six_mondays/check.py
    python code/project_six_mondays/check.py --job code/project_six_mondays/solution/job.py

It takes about a minute. It does not look at your own six weeks in out/.
"""

import argparse
import json
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import feed                                        # also puts the folder code/ on the path
from every_monday import in_use, missing
from monday_list import load_saved, make_list
from shop_lab import predict, snapshot, toy_orders
from was_it_right import NUMBERS, bought, closes, score

SIZE = 20
DAYS = [f"{monday:%Y-%m-%d}" for monday in feed.MONDAYS]


class Tester:
    """Starts the job as a student would, and collects the results of the tests."""

    def __init__(self, job, folder):
        self.job, self.folder, self.home, self.failed = job, folder, folder / "out", 0
        self.last = ""                             # what the job said last, shown if a test fails

    def start(self, *words):
        words = [str(word) for word in (*words, "--home", self.home)]
        done = subprocess.run([sys.executable, str(self.job), *words], capture_output=True, text=True)
        self.last = f"job.py {' '.join(words)}\n{(done.stdout + done.stderr).strip()[-600:]}"
        return done

    def orders(self, day):
        return self.folder / "inbox" / day / "orders.parquet"

    def run(self, day, delivery, *more):
        return self.start("run", "--date", day, "--orders", self.orders(delivery), "--size", SIZE, *more)

    def test(self, name, passed, show_last=False):
        print(f"{'ok    ' if passed else 'FAILED'}  {name}")
        self.failed += not passed
        if show_last and not passed:
            print("        " + self.last.replace("\n", "\n        "))

    def files(self):
        return {str(p.relative_to(self.home)): p.read_bytes()
                for p in sorted(self.home.rglob("*")) if p.is_file()}

    def status(self, day):
        path = self.home / "status" / f"{day}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def table(self, folder, day):
        path = self.home / folder / f"{day}.csv"
        return pd.read_csv(path) if path.exists() else None


def right_list(orders, model, day):
    rows = snapshot(orders, day)
    return list(make_list(rows, predict(model, rows), SIZE)["customer"])


def play(t, seed):
    feed.start(t.folder, seed, toy=True)
    broken = feed.read_plan(t.folder)["broken"]
    orders, model = toy_orders(), load_saved(t.home / "models", "first")[0]

    done = t.start("use", "first", "--why", "the first model")
    t.test("`use` puts the first model into use", done.returncode == 0 and in_use_is(t, "first"), True)
    for day in DAYS:
        place = feed.deliver(t.folder, day)
        if (place / "new_model").exists():
            offered_model(t, place, day, orders)
        t.run(day, day)

    states = [t.status(day).get("state") for day in DAYS]
    t.test("every Monday has a status", not missing(t.home, DAYS[0], DAYS[-1]), True)
    t.test("five Mondays are sent and one is held", sorted(map(str, states)) == ["held"] + ["sent"] * 5)
    held = t.status(broken)
    t.test("no list was made from the broken delivery",
           held.get("state") == "held" and t.table("lists", broken) is None)
    t.test("the status of the held Monday says why", bool(held.get("problems")))
    t.test("no list was made with the offered model",
           all(t.status(day).get("model") == "first" for day in DAYS))

    repaired = DAYS[DAYS.index(broken) + 1]
    t.run(broken, repaired)
    t.test("the held Monday can be made from the next delivery", t.status(broken).get("state") == "sent", True)
    lists = {day: t.table("lists", day) for day in DAYS}
    t.test("each list holds the right names, in the right order",
           all(lists[day] is not None and list(lists[day]["customer"]) == right_list(orders, model, day)
               for day in DAYS))
    t.test("the chances of all customers are kept", all(all_chances(t, orders, day) for day in DAYS))

    before = t.files()
    for day in (DAYS[0], broken, DAYS[-1]):
        t.run(day, DAYS[-1])
    t.test("a second run changes no byte", t.files() == before)
    t.test("no unfinished file is left", not list(t.home.rglob("*.tmp")))
    the_sheet(t, orders)
    released(t, broken)


def released(t, broken):
    """In a second home: the broken delivery again, released with an empty reason and with a real one."""
    models, t.home = t.home / "models", t.folder / "out_release"
    shutil.copytree(models, t.home / "models")
    t.start("use", "first", "--why", "a test of --release")
    t.run(broken, broken, "--release", "")
    still_held = t.status(broken).get("state") == "held"
    t.run(broken, broken, "--release", "only a test")
    status = t.status(broken)
    t.test("`--release` needs a reason, and keeps it in the status",
           still_held and status.get("state") == "sent" and status.get("released_because") == "only a test", True)


def in_use_is(t, name):
    try:
        return in_use(t.home) == name
    except ValueError:
        return False


def offered_model(t, place, day, orders):
    """Look at the offered model, use it, and go back, all before the list of this Monday."""
    (place / "new_model").rename(t.home / "models" / "new_model")
    before = t.files()
    done = t.start("look", "new_model", "--date", day, "--orders", t.orders(day), "--size", SIZE)
    rows, names = snapshot(orders, day), []
    for name in ("first", "new_model"):
        p = predict(load_saved(t.home / "models", name)[0], rows)
        names.append(set(make_list(rows, p, SIZE)["customer"]))
    t.test("`look` prints the number of shared names",
           done.returncode == 0 and f"shared: {len(names[0] & names[1])}" in done.stdout.splitlines(), True)
    t.test("`look` writes nothing", t.files() == before)

    t.start("use", "new_model", "--why", "drill")
    there = in_use_is(t, "new_model")
    t.start("use", "first", "--why", "the drill is over")
    log = t.home / "in_use_log.txt"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    t.test("the way there and back works, and is in the log",
           there and in_use_is(t, "first") and len(lines) == 3
           and "drill" in lines[1] and "the drill is over" in lines[2], True)


def all_chances(t, orders, day):
    kept = t.table("chances", day)
    if kept is None or not {"customer", "chance", "base", "rank", "on_list"} <= set(kept.columns):
        return False
    return set(kept["customer"]) == set(snapshot(orders, day)["customer"]) and kept["on_list"].sum() == SIZE


def the_sheet(t, orders):
    today = f"{feed.LATER:%Y-%m-%d}"
    feed.deliver(t.folder, today)
    t.start("sheet", "--today", today, "--orders", t.orders(today))
    path = t.home / "sheet.csv"
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    whole = {"monday", "state", *NUMBERS} <= set(table.columns) and list(table["monday"]) == DAYS
    t.test("sheet.csv has one row for each Monday", whole, True)
    if not whole:
        return
    table = table.set_index("monday")
    is_open = [closes(day) > feed.LATER for day in DAYS]
    t.test("five rows are closed and one is open",
           list(table["state"]) == ["open" if o else "closed" for o in is_open])
    t.test("the open row has no numbers", table.loc[is_open, NUMBERS].isna().all(axis=None))
    right = True
    for day in table.index[[not o for o in is_open]]:
        chances = t.table("chances", day)
        if chances is None:
            right = False
            continue
        expected = score(chances, bought(orders, chances["customer"], day))
        found = pd.to_numeric(table.loc[day, NUMBERS], errors="coerce").astype(float)
        right &= np.allclose(found, [expected[name] for name in NUMBERS], atol=0.001)
    t.test("the numbers of the closed rows are right", right)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", type=Path, default=feed.HERE / "job.py")
    parser.add_argument("--seed", type=int, help="the same number hides the same things")
    args = parser.parse_args()
    if not args.job.exists():
        raise SystemExit(f"There is no {args.job}. Write it first (step 2 of the lesson).")
    seed = secrets.randbelow(10**9) if args.seed is None else args.seed
    with tempfile.TemporaryDirectory() as folder:
        t = Tester(args.job.resolve(), Path(folder))
        play(t, seed)
    print(f"\n{t.failed} tests failed. To play the same weeks again: --seed {seed}" if t.failed
          else "\nAll tests passed.")
    return 1 if t.failed else 0


if __name__ == "__main__":
    sys.exit(main())
