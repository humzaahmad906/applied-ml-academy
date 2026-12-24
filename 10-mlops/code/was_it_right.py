"""Lesson 10.9: a score sheet for the Monday lists, with one row for each Monday.

Not run on the real workbook. Tried on the invented shop on 24 December 2026.

    python code/was_it_right.py hand                       the sums of the lesson, no data needed
    python code/was_it_right.py sheet --today 2011-06-06   the lists of lesson 10.8, as judged on that day
    python code/was_it_right.py check                      a small test on the invented shop

Add --toy to `sheet` for the lists of the invented shop, in data/weekly_toy.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from every_monday import run, use
from monday_list import TOY_SIZE, home_of, make_list, refuses, save_model, shared_options
from shop_lab import HORIZON, _label, load_orders, make_rows, toy_orders, train_model

NUMBERS = ["list_rate", "all_rate", "base_rate", "mean_chance", "shared"]


# ---------- when, and who bought ----------

def closes(monday):
    """The moment at which the list of `monday` can be judged."""
    return pd.Timestamp(monday) + HORIZON


def can_judge(monday, today):
    return closes(monday) <= pd.Timestamp(today)


def bought(orders, customers, monday):
    """1 for each customer who bought in the 30 days from `monday` on. The rule of the training."""
    return _label(orders, pd.DataFrame({"customer": customers}), pd.Timestamp(monday)).to_numpy()


# ---------- how much is luck ----------

def luck(rate, n):
    """How far chance alone can move a rate among n names, either way (95%)."""
    return 1.96 * np.sqrt(rate * (1 - rate) / n)


def own_names(list_a, list_b):
    """The customers who are only on the first list, and those who are only on the second."""
    a, b = set(list_a), set(list_b)
    return a - b, b - a


def gap_luck(rate_a, rate_b, own, size):
    """The luck in the difference of two lists of `size` names, with `own` names of its own each."""
    return 1.96 * np.sqrt(own * rate_a * (1 - rate_a) + own * rate_b * (1 - rate_b)) / size


# ---------- the sheet ----------

def score(chances, answers):
    """The numbers of one closed Monday. `chances` is the file that the job has kept."""
    on_list = chances["on_list"] == 1
    base_list = make_list(chances, chances["base"], on_list.sum())["customer"]
    on_base = chances["customer"].isin(base_list)
    return {"list_rate": answers[on_list].mean(), "all_rate": answers.mean(),
            "base_rate": answers[on_base].mean(), "mean_chance": chances["chance"].mean(),
            "shared": int((on_list & on_base).sum())}


def sheet(home, orders, today):
    """One row for each Monday with a status. Only a closed list gets numbers."""
    orders = orders[orders["time"] < pd.Timestamp(today)]      # nothing below can see the future
    rows = []
    for path in sorted((Path(home) / "status").glob("*.json")):
        status = json.loads(path.read_text(encoding="utf-8"))
        monday = status["monday"]
        row = {"monday": monday, "closes": f"{closes(monday):%Y-%m-%d}", "model": status["model"]}
        if status["state"] == "held":
            row["state"] = "held"
        elif not can_judge(monday, today):
            row["state"] = "open"
        else:
            chances = pd.read_csv(Path(home) / "chances" / f"{monday}.csv")
            row |= {"state": "closed", **score(chances, bought(orders, chances["customer"], monday))}
        rows.append(row)
    if not rows:
        raise ValueError(f"There is no status in {home}. Run the job of lesson 10.8 first.")
    table = pd.DataFrame(rows, columns=["monday", "closes", "state", "model"] + NUMBERS)
    return table.astype({"shared": "Int64"})


# ---------- the commands ----------

def hand(show=False):
    """The sums of the lesson. Stops with an error if one of them is wrong."""
    chances = pd.DataFrame({
        "customer": range(1, 11),
        "chance": [0.15, 0.20, 0.25, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85],
        "base": [0.6, 0.3, 0.3, 0.6, 0.3, 0.6, 0.6, 0.6, 0.6, 0.6],
        "on_list": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]})
    row = score(chances, np.array([0, 0, 1, 0, 1, 0, 1, 1, 1, 1]))
    assert [round(row[name], 2) for name in NUMBERS] == [0.33, 0.60, 0.67, 0.48, 2]

    days = [f"{closes(monday):%d %b}" for monday in pd.date_range("2011-05-02", "2011-06-06", freq="7D")]
    assert days == ["01 Jun", "08 Jun", "15 Jun", "22 Jun", "29 Jun", "06 Jul"]
    assert [round(100 * luck(rate, 100), 1) for rate in (0.40, 0.24, 0.30)] == [9.6, 8.4, 9.0]
    assert round(100 * luck(0.41, 1000), 1) == 3.0
    assert round(100 * luck(0.40, 20)) == 21
    assert round(100 * gap_luck(9 / 30, 15 / 30, 30, 100), 1) == 7.3
    assert round(100 * gap_luck(9 / 30, 15 / 30, 30, 100) / np.sqrt(5), 1) == 3.3
    assert round(100 * gap_luck(2 / 10, 5 / 10, 10, 100), 1) == 4.0
    assert own_names([1, 2, 3], [2, 3, 5]) == ({1}, {5})
    if show:
        print("ten customers:", ", ".join(f"{name} {row[name]:.3g}" for name in NUMBERS))
        print(f"luck of 100 names at 40%: {100 * luck(0.40, 100):.1f} points either way")
        print(f"luck between two lists with 30 names of their own each: "
              f"{100 * gap_luck(0.30, 0.50, 30, 100):.1f} points either way")


def check():
    """Six Mondays of the invented shop, judged on two days."""
    orders = toy_orders()
    train = make_rows(orders, "train")
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder)
        refuses(sheet, home, orders, "2011-06-06")
        save_model(train_model(train, "logistic"), train, home / "models", "first")
        use(home, "first", "the first model")
        for monday in pd.date_range("2011-05-02", "2011-06-06", freq="7D"):
            run(orders, monday, home, TOY_SIZE)
        early, late = sheet(home, orders, "2011-06-06"), sheet(home, orders, "2011-07-04")
        refuses(sheet, home, orders[orders["time"] < "2011-06-06"], "2011-07-04")
    assert list(early["state"]) == ["closed"] + ["open"] * 5
    assert list(late["state"]) == ["closed"] * 5 + ["open"]
    assert early.iloc[0].equals(late.iloc[0])                  # an old row does not move
    assert early.loc[1:, NUMBERS].isna().all(axis=None) and late.loc[5, NUMBERS].isna().all()

    valid = make_rows(orders, "valid")                         # the same answers as in training
    rates = valid.groupby("as_of")["label"].mean().to_numpy()
    assert np.allclose(late.loc[:4, "all_rate"].astype(float), rates)
    print("All checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hand")
    commands.add_parser("check")
    judge = commands.add_parser("sheet", parents=[shared_options()])
    judge.add_argument("--today", required=True, help="the day on which you look, for example 2011-06-06")
    args = parser.parse_args()

    hand(show=args.command == "hand")
    if args.command == "check":
        check()
    if args.command == "sheet":
        try:
            table = sheet(home_of(args), toy_orders() if args.toy else load_orders(), args.today)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        shown = table.astype(object).where(table.notna(), "-")
        print(shown.to_string(index=False, float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
