"""Lesson 10.8: the job that makes the list every Monday, holds it, and can go back.

Not run on the real workbook. Tried on the invented shop on 24 December 2026.
The line for cron in the lesson was not tried.

    python code/every_monday.py hand                                 the sums of the lesson, no data needed
    python code/every_monday.py use first --why "the first model"    a model saved by monday_list.py
    python code/every_monday.py run --date 2011-05-02                one Monday
    python code/every_monday.py run --date 2011-05-16 --fault pence  the same with a planted fault
    python code/every_monday.py missing --from 2011-05-02 --until 2011-05-30
    python code/every_monday.py check                                the whole rehearsal on the invented shop

Add --toy to `use`, `run` and `missing` to work with the invented shop, in data/weekly_toy.
Without --date, `run` takes the newest Monday that has begun.
The exit code is 0 when all is well, and 1 when a person should look.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

from data_checks_lab import check_orders
from monday_list import (SIZE, TOY_SIZE, as_csv, base_chance, home_of, load_saved, make_list,
                         refuses, save_model, shared_options, the_monday)
from shop_lab import (break_orders, load_orders, make_rows, predict, snapshot, toy_orders,
                      train_model)

WEEK = pd.Timedelta(days=7)


# ---------- the Monday and its week ----------

def monday_of(moment):
    """The newest Monday, 00:00, that has begun at `moment`."""
    day = pd.Timestamp(moment).normalize()
    return day - pd.Timedelta(days=day.dayofweek)


def last_week(orders, monday):
    return orders[(orders["time"] >= monday - WEEK) & (orders["time"] < monday)]


def check_week(orders, monday, labels_closed):
    """Sentences about the week before `monday`, an empty list if it looks as usual.

    The reference is what the model learned from, but never the checked week itself.
    """
    end = min(monday - WEEK, pd.Timestamp(labels_closed))
    return check_orders(last_week(orders, monday), orders[orders["time"] < end], until=monday)


# ---------- files ----------

def write_whole(text, path):
    """The file has its real name only when it is complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text(text, encoding="utf-8")
    os.replace(unfinished, path)


def read_status(home, monday):
    path = Path(home) / "status" / f"{monday:%Y-%m-%d}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ---------- the model in use ----------

def in_use(home):
    path = Path(home) / "in_use.txt"
    if not path.exists():
        raise ValueError(f"No model is in use in {home}. Choose one with the command `use`.")
    return path.read_text(encoding="utf-8").strip()


def use(home, name, why):
    """Change the model in use, and write down when and why. Also the way back."""
    if not why.strip():
        raise ValueError("Say why.")
    home = Path(home)
    load_saved(home / "models", name)            # a model that cannot be loaded is never in use
    old = in_use(home) if (home / "in_use.txt").exists() else "nothing"
    write_whole(name + "\n", home / "in_use.txt")
    with open(home / "in_use_log.txt", "a", encoding="utf-8") as log:
        log.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}  {old} -> {name}  {why}\n")


# ---------- the job ----------

def run(orders, monday, home, size=SIZE, release=None):
    """Make or hold the list of one Monday. Returns the status, which is also saved."""
    home, day = Path(home), f"{monday:%Y-%m-%d}"
    before = read_status(home, monday)
    if before and before["state"] == "sent":
        return before                            # done already: change nothing

    orders = orders[orders["time"] < monday]     # nothing after this line can see the future
    name = in_use(home)
    model, card = load_saved(home / "models", name)
    problems = check_week(orders, monday, card["labels_closed"])
    held = bool(problems) and not release

    list_path, chances_path = home / "lists" / f"{day}.csv", home / "chances" / f"{day}.csv"
    if held:                                     # an older try may have left files behind
        list_path.unlink(missing_ok=True)
        chances_path.unlink(missing_ok=True)
        calls = []
    else:
        rows = snapshot(orders, monday)
        p = predict(model, rows)
        everyone = make_list(rows, p, len(rows)).merge(
            pd.DataFrame({"customer": rows["customer"], "base": base_chance(card, rows)}))
        everyone["on_list"] = (everyone["rank"] <= size).astype(int)
        calls = make_list(rows, p, size)
        write_whole(as_csv(everyone[["customer", "chance", "base", "rank", "on_list"]]),
                    chances_path)
        write_whole(as_csv(calls), list_path)

    status = {"monday": day, "state": "held" if held else "sent", "model": name,
              "names": len(calls), "problems": problems,
              "released_because": release if problems and not held else None,
              "finished": f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}"}
    write_whole(json.dumps(status, indent=2), home / "status" / f"{day}.json")      # always last
    return status


def missing(home, first, last):
    """The Mondays from `first` to `last` without a status: nothing ran, or it crashed."""
    return [f"{monday:%Y-%m-%d}" for monday in pd.date_range(first, last, freq="W-MON")
            if read_status(home, monday) is None]


# ---------- the commands ----------

def hand(show=False):
    """The tables of the lesson, computed by `snapshot`. Day 1 is a Tuesday, so day 91 is a Monday."""
    def on_day(number):
        return pd.Timestamp("2011-01-31") + pd.Timedelta(days=number)

    def features(order_days, today):
        times = [on_day(d) + pd.Timedelta(hours=12) for d in order_days]
        orders = pd.DataFrame({"invoice": [str(d) for d in order_days], "quantity": 1,
                               "time": times, "price": 1.0, "customer": 7,
                               "country": "United Kingdom", "cancelled": False})
        row = snapshot(orders, on_day(today)).iloc[0]
        return tuple(int(row[c]) for c in ("days_since_order", "orders_90d", "orders_30d"))

    lesson = {(91, "Monday"): (50, 2, 0), (94, "Thursday"): (53, 1, 0), (96, "Saturday"): (0, 2, 1)}
    for (today, weekday), expected in lesson.items():
        found = features([3, 40, 95], today)
        assert found == expected
        if show:
            print(f"day {today}, {weekday}: {found[0]} days since the order, "
                  f"{found[1]} orders in 90 days")
    assert features([10, 70, 97], 100) == (2, 3, 2)              # exercise 1
    assert features([10, 70, 97], 102) == (4, 2, 1)
    assert monday_of("2011-05-12 15:00") == pd.Timestamp("2011-05-09") == monday_of("2011-05-09")


def check():
    """The rehearsal of the lesson, on the invented shop and in a folder that disappears."""
    orders = toy_orders()
    train = make_rows(orders, "train")
    mondays = pd.date_range("2011-05-02", "2011-05-30", freq="7D")
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder)
        for name, kind in (("first", "logistic"), ("second", "boosting")):
            save_model(train_model(train, kind), train, home / "models", name)
        refuses(run, orders, mondays[0], home)                   # no model is in use yet
        use(home, "first", "the first model")

        for monday in mondays[[0, 1, 3]]:
            assert run(orders, monday, home, TOY_SIZE)["state"] == "sent"
        path = home / "lists" / "2011-05-02.csv"
        bytes_before, time_before = path.read_bytes(), path.stat().st_mtime_ns
        run(orders, mondays[0], home, TOY_SIZE)                  # twice is the same as once
        assert path.read_bytes() == bytes_before and path.stat().st_mtime_ns == time_before
        (home / "status" / "2011-05-02.json").unlink()           # as if it crashed before the status
        run(orders, mondays[0], home, TOY_SIZE)
        assert path.read_bytes() == bytes_before

        assert missing(home, mondays[0], mondays[-1]) == ["2011-05-16", "2011-05-30"]
        broken = break_orders(orders, "pence", mondays[2] - pd.Timedelta(days=4))
        list_path = home / "lists" / "2011-05-16.csv"
        list_path.write_text("left behind by an older try")
        status = run(broken, mondays[2], home, TOY_SIZE)
        assert status["state"] == "held" and status["problems"] and not list_path.exists()
        status = run(broken, mondays[2], home, TOY_SIZE, release="only a test")
        assert status["state"] == "sent" and status["released_because"] == "only a test"

        use(home, "second", "a trial")
        assert run(orders, mondays[4], home, TOY_SIZE)["model"] == "second"
        use(home, "first", "back again")
        assert in_use(home) == "first"
        assert len((home / "in_use_log.txt").read_text().splitlines()) == 3
        assert missing(home, mondays[0], mondays[-1]) == []

        chances = pd.read_csv(home / "chances" / "2011-05-09.csv")
        assert len(chances) == len(snapshot(orders, mondays[1]))
        assert chances["on_list"].sum() == TOY_SIZE
        assert not list(home.rglob("*.tmp"))
    print("All checks passed.")


def run_command(args, home):
    monday = the_monday(args.date) if args.date else monday_of(pd.Timestamp.now())
    before = read_status(home, monday)
    if before and before["state"] == "sent":
        print(f"{before['monday']}: sent already, on {before['finished']}. Nothing was changed.")
        return 0
    orders = toy_orders() if args.toy else load_orders()
    if args.fault:
        orders = break_orders(orders, args.fault, monday - pd.Timedelta(days=4))     # Thursday
    status = run(orders, monday, home, TOY_SIZE if args.toy else SIZE, args.release)
    print(f"{status['monday']}: {status['state']}, model {status['model']}, "
          f"{status['names']} names.")
    for sentence in status["problems"]:
        print(f"  {sentence}")
    return 0 if status["state"] == "sent" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hand")
    commands.add_parser("check")
    job = commands.add_parser("run", parents=[shared_options()])
    job.add_argument("--date", help="a Monday, for example 2011-05-02")
    job.add_argument("--release", metavar="WHY", help="send the list although the check rang")
    job.add_argument("--fault", choices=["pence", "late_day", "no_customer"],
                     help="break the orders from Thursday on")
    change = commands.add_parser("use", parents=[shared_options()])
    change.add_argument("name")
    change.add_argument("--why", required=True)
    ask = commands.add_parser("missing", parents=[shared_options()])
    ask.add_argument("--from", dest="first", required=True)
    ask.add_argument("--until", dest="last", required=True)
    args = parser.parse_args()

    hand(show=args.command == "hand")
    if args.command == "check":
        check()
    if args.command in ("hand", "check"):
        return 0

    home = home_of(args)
    try:
        if args.command == "run":
            return run_command(args, home)
        if args.command == "use":
            use(home, args.name, args.why)
            print(f"Now in use: {args.name}")
            return 0
    except ValueError as error:
        raise SystemExit(str(error)) from error
    without = missing(home, args.first, args.last)
    print("\n".join(without) if without else "Every Monday has a status.")
    return 1 if without else 0


if __name__ == "__main__":
    sys.exit(main())
