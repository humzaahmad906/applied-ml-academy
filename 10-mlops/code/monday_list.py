"""Lesson 10.2: one command trains and saves a model, another one makes the list for one Monday.

Not run on the real workbook. Tried on the invented shop on 24 December 2026.

    python code/monday_list.py hand                                   the sums of the lesson, no data needed
    python code/monday_list.py train --name first                     needs data/online_retail_II.xlsx
    python code/monday_list.py list --model first --date 2011-05-02
    python code/monday_list.py check                                  a small test on the invented shop

Add --toy to `train` and `list` to use the invented shop. Its files go to data/weekly_toy,
those of the real shop to data/weekly.
"""

import argparse
import json
import platform
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from shop_lab import (BUCKET_EDGES, FEATURES, HORIZON, baseline, load_orders, make_rows, predict,
                      snapshot, toy_orders, train_model)

SIZE, TOY_SIZE = 100, 20          # the invented shop has only about 220 active customers


# ---------- a model and its card ----------

def base_rates(train_rows):
    """The baseline of lesson 10.1 as four numbers, one for each recency bucket."""
    one_of_each = pd.DataFrame({"days_since_order": [0] + BUCKET_EDGES})
    return [float(rate) for rate in baseline(train_rows, one_of_each)]


def base_chance(card, rows):
    """The chance that the four numbers give to each row."""
    bucket = np.searchsorted(BUCKET_EDGES, rows["days_since_order"], side="right")
    return np.array(card["base_rates"])[bucket]


def save_model(model, train_rows, folder, name):
    """Write folder/name/model.joblib and folder/name/model.json. A name is used only once."""
    place = Path(folder) / name
    if place.exists():
        raise ValueError(f"There is already a model called {name!r}. Choose a new name.")
    first, last = train_rows["as_of"].min(), train_rows["as_of"].max()
    card = {
        "name": name,
        "says": "chance to buy again within 30 days",
        "features": FEATURES,
        "trained_on": [f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}"],
        "labels_closed": f"{last + HORIZON:%Y-%m-%d}",
        "rows": len(train_rows),
        "packages": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "base_rates": base_rates(train_rows),
    }
    place.mkdir(parents=True)
    joblib.dump(model, place / "model.joblib")
    (place / "model.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


def load_saved(folder, name):
    """The model and its card. The card is read and checked before the model file is opened."""
    place = Path(folder) / name
    if not (place / "model.json").exists():
        raise ValueError(f"There is no finished model called {name!r} in {folder}.")
    card = json.loads((place / "model.json").read_text(encoding="utf-8"))
    if card["features"] != FEATURES:
        raise ValueError(f"Model {name!r} wants the columns {card['features']}, "
                         f"but this code makes {FEATURES}.")
    saved_with = card["packages"]["scikit-learn"]
    if saved_with != sklearn.__version__:
        raise ValueError(f"Model {name!r} was saved with scikit-learn {saved_with}, "
                         f"but {sklearn.__version__} is installed.")
    return joblib.load(place / "model.joblib"), card


# ---------- the list ----------

def the_monday(text):
    """A date as a Monday at 00:00. Every other moment is refused."""
    day = pd.Timestamp(text)
    if day.dayofweek != 0 or day != day.normalize():
        raise ValueError(f"{text} is a {day.day_name()}. The model learned from Mondays "
                         f"at 00:00, so give the date of a Monday.")
    return day


def make_list(rows, p, size=SIZE):
    """The `size` customers with the lowest chance. Equal chances go by customer number."""
    table = pd.DataFrame({"customer": rows["customer"].to_numpy(), "chance": np.asarray(p)})
    table = table.sort_values(["chance", "customer"], ignore_index=True).head(size)
    return table.assign(rank=range(1, len(table) + 1))


def as_csv(table):
    return table.to_csv(index=False, float_format="%.6f", lineterminator="\n")


# ---------- the commands ----------

def tiny_chance(days, orders):
    """The model with two inputs from the lesson. Its three weights are examples."""
    return 1 / (1 + np.exp(-(0.6 - 0.03 * days + 0.4 * orders)))


def hand(show=False):
    """The sums of the lesson. Stops with an error if one of them is wrong."""
    customers = {"A": (50, 2), "B": (5, 4), "C": (80, 1), "D": (20, 3)}
    right = {name: tiny_chance(days, orders) for name, (days, orders) in customers.items()}
    swapped = {name: tiny_chance(orders, days) for name, (days, orders) in customers.items()}
    assert [round(right[c], 3) for c in "ABCD"] == [0.475, 0.886, 0.198, 0.769]
    assert [round(swapped[c], 3) for c in "ABC"] == [1.000, 0.923, 1.000]
    assert sorted(right, key=right.get) == ["C", "A", "D", "B"]
    if show:
        for name, (days, orders) in customers.items():
            print(f"{name}: {days} days, {orders} orders   chance {right[name]:.3f}   "
                  f"columns swapped {swapped[name]:.3f}")


def check():
    """A model goes to a folder and comes back, on the invented shop."""
    orders = toy_orders()
    train, rows = make_rows(orders, "train"), snapshot(orders, "2011-05-02")
    model = train_model(train, "logistic")
    with tempfile.TemporaryDirectory() as folder:
        save_model(model, train, folder, "first")
        again, card = load_saved(folder, "first")
        assert (predict(again, rows) == predict(model, rows)).all()
        assert (base_chance(card, rows) == baseline(train, rows)).all()
        path = Path(folder) / "first" / "model.json"
        for change in ({"features": sorted(FEATURES)},
                       {"packages": {**card["packages"], "scikit-learn": "0.1"}}):
            path.write_text(json.dumps({**card, **change}), encoding="utf-8")
            refuses(load_saved, folder, "first")
        refuses(save_model, model, train, folder, "first")
    refuses(the_monday, "2011-05-03")
    known = orders[orders["time"] < "2011-05-02"]
    assert snapshot(known, "2011-05-02").equals(rows)
    print("All checks passed.")


def refuses(function, *arguments):
    try:
        function(*arguments)
    except ValueError:
        return
    raise AssertionError(f"{function.__name__} accepted something that it must refuse")


def home_of(args):
    """The folder of the invented shop is another one, so the two can never be mixed."""
    return Path(args.home or ("data/weekly_toy" if args.toy else "data/weekly"))


def shared_options():
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--toy", action="store_true", help="use the invented shop")
    options.add_argument("--home", help="folder for models and lists, usually data/weekly")
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hand")
    commands.add_parser("check")
    train = commands.add_parser("train", parents=[shared_options()])
    train.add_argument("--name", required=True)
    train.add_argument("--kind", choices=["logistic", "boosting"], default="logistic")
    make = commands.add_parser("list", parents=[shared_options()])
    make.add_argument("--model", required=True)
    make.add_argument("--date", required=True, help="a Monday, for example 2011-05-02")
    args = parser.parse_args()

    hand(show=args.command == "hand")
    if args.command == "check":
        check()
    if args.command in ("hand", "check"):
        return

    home = home_of(args)
    try:
        if args.command == "train":
            orders = toy_orders() if args.toy else load_orders()
            rows = make_rows(orders, "train")
            save_model(train_model(rows, args.kind), rows, home / "models", args.name)
            print(f"Saved in {home / 'models' / args.name}")
            return
        monday = the_monday(args.date)
        model, _ = load_saved(home / "models", args.model)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    orders = toy_orders() if args.toy else load_orders()
    rows = snapshot(orders[orders["time"] < monday], monday)
    calls = make_list(rows, predict(model, rows), TOY_SIZE if args.toy else SIZE)
    path = home / "lists" / f"{monday:%Y-%m-%d}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(as_csv(calls), encoding="utf-8")
    print(f"{len(calls)} of {len(rows)} customers are on the list {path}. The first five:")
    seen = rows[["customer", "days_since_order", "orders_90d"]]
    print(calls.head().merge(seen, on="customer").to_string(index=False))


if __name__ == "__main__":
    main()
