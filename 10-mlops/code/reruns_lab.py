"""Lesson 10.12: a weekly job that can be killed at any moment and started again.

Tried with --toy (an invented shop) only, never on the real workbook. The Prefect version in the lesson was written
from the docs and never executed.

Run from the course folder:
    python code/reruns_lab.py --toy     no data needed
    python code/reruns_lab.py           needs data/online_retail_II.xlsx
"""
import argparse
import os
import random
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd

from shop_lab import load_orders, make_rows, predict, snapshot, toy_orders, train_model

FIRST, LAST = pd.Timestamp("2011-05-02"), pd.Timestamp("2011-05-30")      # the validation Mondays
# Our invention: version 2 is promoted on a Monday morning, nine hours after a list was due.
HISTORY = [(pd.Timestamp("2011-04-28"), 1), (pd.Timestamp("2011-05-16 09:00"), 2)]


class Killed(BaseException):
    """The process is gone. Not an Exception, so that no `except Exception` can catch it."""


class Plug:
    """Counts the moments at which the job could die, and pulls the plug at the chosen ones."""
    def __init__(self, kill_at=()):
        self.kill_at, self.moment = set(kill_at), 0

    def __call__(self):
        self.moment += 1
        if self.moment in self.kill_at:
            raise Killed


# ---------- dates and versions ----------

def mondays(first, now):
    return pd.date_range(first, now, freq="7D")


def champion_at(history, when):
    """The version that was in use at `when`. `history` holds (time, version), oldest first."""
    return [version for time, version in history if time <= when][-1]


def last_closed_monday(as_of, days=30):
    """The newest snapshot whose label was over at `as_of`."""
    day = pd.Timestamp(as_of) - pd.Timedelta(days=days)
    return (day - pd.Timedelta(days=day.dayofweek)).normalize()


# ---------- three ways to write a list ----------

def list_path(folder, as_of):
    return Path(folder) / f"{as_of:%Y-%m-%d}.csv"


def write_append(folder, as_of, lines, plug):
    """All weeks in one file, and a mark when a week is finished."""
    with open(Path(folder) / "calls.csv", "a") as f:
        for line in lines:
            f.write(f"{as_of:%Y-%m-%d},{line}\n")
            plug()
    list_path(folder, as_of).with_suffix(".done").touch()


def write_direct(folder, as_of, lines, plug):
    """One file per week, written under its final name."""
    with open(list_path(folder, as_of), "w") as f:
        for line in lines:
            f.write(line + "\n")
            plug()


def write_rename(folder, as_of, lines, plug):
    """One file per week, written under another name and renamed when it is whole."""
    final = list_path(folder, as_of)
    part = final.with_suffix(f".{os.getpid()}.part")
    with open(part, "w") as f:
        for line in lines:
            f.write(line + "\n")
            plug()
        f.flush()
        os.fsync(f.fileno())
    plug()
    os.replace(part, final)
    plug()


WRITERS = {"append": write_append, "direct": write_direct, "rename": write_rename}


def is_done(way, folder, as_of):
    path = list_path(folder, as_of)
    return (path.with_suffix(".done") if way == "append" else path).exists()


def read_lists(way, folder):
    """{date as text: lines}, whichever way they were written."""
    if way != "append":
        return {p.stem: p.read_text().splitlines() for p in Path(folder).glob("*.csv")}
    lists = {}
    for line in (Path(folder) / "calls.csv").read_text().splitlines():
        day, rest = line.split(",", 1)
        lists.setdefault(day, []).append(rest)
    return lists


# ---------- the scheduler ----------

def fill(way, rule, make_list, folder, now, plug):
    """Make every list that is due at `now` and not finished, oldest first."""
    for as_of in mondays(FIRST, min(now, LAST)):
        if not is_done(way, folder, as_of):
            version = champion_at(HISTORY, as_of if rule == "at the date" else now)
            WRITERS[way](folder, as_of, make_list(as_of, version), plug)


def month(way, rule, make_list, kill_at=()):
    """Live through the weeks. After a kill, somebody starts the job again a day later."""
    plug, now = Plug(kill_at), FIRST
    with tempfile.TemporaryDirectory() as folder:
        while True:
            try:
                fill(way, rule, make_list, folder, now, plug)
            except Killed:
                now += pd.Timedelta(days=1)
                continue
            if now >= LAST:
                return read_lists(way, folder), plug.moment
            now = mondays(FIRST, now)[-1] + pd.Timedelta(days=7)


def to_call(folder, now, max_age_days=3):
    """The list the team should use at `now`, or None. An old list is never handed out."""
    due = mondays(FIRST, now)[-1]
    path = list_path(folder, due)
    return path if path.exists() and now - due <= pd.Timedelta(days=max_age_days) else None


# ---------- the experiment ----------

def faults(got, want):
    """What is wrong with each week that differs from the undisturbed month."""
    found = Counter()
    for day, lines in want.items():
        mine = got.get(day, [])
        if mine != lines:
            found["too long" if len(mine) > len(lines) else
                  "too short" if len(mine) < len(lines) else "other model"] += 1
    return found


def experiment(make_list, trials=300, kills=3, seed=0):
    want, _ = month("rename", "at the date", make_list)
    for way, rule in [("append", "now"), ("direct", "now"), ("rename", "now"), ("rename", "at the date")]:
        calm, moments = month(way, rule, make_list)
        assert calm == want, "the ways must agree when nothing goes wrong"
        rng = random.Random(seed)
        plans = {"every single moment": [[m] for m in range(1, moments + 1)],
                 f"{kills} random kills": [rng.sample(range(1, moments + 1), kills) for _ in range(trials)]}
        for name, plan in plans.items():
            results = [faults(month(way, rule, make_list, kill_at)[0], want) for kill_at in plan]
            broken = sum(bool(r) for r in results)
            print(f"{way:<7} model: {rule:<12} {name:<20} {broken}/{len(plan)} months damaged, "
                  f"wrong weeks: {dict(sum(results, Counter()))}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--toy", action="store_true", help="use an invented shop")
    args = parser.parse_args()
    orders = toy_orders() if args.toy else load_orders()
    rows = make_rows(orders, "train")
    models = {1: train_model(rows, "logistic"), 2: train_model(rows, "boosting")}

    @lru_cache(maxsize=None)
    def make_list(as_of, version):
        """The 100 customers with the lowest chance: customer, chance, version."""
        table = snapshot(orders, as_of)
        table["p"] = predict(models[version], table)
        lowest = table.sort_values(["p", "customer"]).head(100)
        return [f"{c},{p:.6f},{version}" for c, p in zip(lowest["customer"], lowest["p"])]

    experiment(make_list)


if __name__ == "__main__":
    main()
