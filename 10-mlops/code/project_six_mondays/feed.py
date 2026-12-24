"""Project 2: brings the deliveries of six Mondays. One is broken, and one comes with an offered model.

Not run on the real workbook. Tried on the invented shop on 24 December 2026.
All commands run from the course folder:

    python code/project_six_mondays/feed.py start                      once, needs data/online_retail_II.xlsx
    python code/project_six_mondays/feed.py deliver --date 2011-05-02  the orders known on that Monday
    python code/project_six_mondays/feed.py later                      the orders known on Monday 4 July 2011
    python code/project_six_mondays/feed.py open                       what was hidden. Only at the very end

Add --toy to `start` to use the invented shop. Do not read the folder hidden/ before the end:
the plan in it is only scrambled, not protected.
"""

import argparse
import base64
import json
import random
import secrets
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from monday_list import save_model
from shop_lab import break_orders, load_orders, make_rows, toy_orders, train_model

WORKBOOK = HERE.parents[1] / "data" / "online_retail_II.xlsx"
MONDAYS = list(pd.date_range("2011-05-02", "2011-06-06", freq="7D"))
LATER = pd.Timestamp("2011-07-04")
OFFER = pd.Timestamp("2011-05-16")                 # the delivery that brings the offered model
CAN_BREAK = ("2011-05-09", "2011-05-23", "2011-05-30")
FAULTS = ("pence", "late_day")
NOTE = "More weeks, better score. Please use it from today.\n"


def draw(seed):
    """Which delivery is broken, and how."""
    rng = random.Random(seed)
    return {"seed": seed, "broken": rng.choice(CAN_BREAK), "fault": rng.choice(FAULTS)}


def shop(plan):
    return toy_orders() if plan["toy"] else load_orders(WORKBOOK)


def start(folder, seed=None, toy=False):
    """Train `first`, prepare the offered model, and hide the plan."""
    folder = Path(folder)
    for name in ("hidden", "inbox", "out"):
        if (folder / name).exists():
            raise ValueError(f"{folder / name} exists already. To begin again, delete the folders "
                             f"hidden, inbox and out by hand.")
    plan = {**draw(secrets.randbelow(10**9) if seed is None else seed), "toy": toy}
    rows = make_rows(shop(plan), "train")
    save_model(train_model(rows, "logistic"), rows, folder / "out" / "models", "first")
    turned = rows.assign(label=1 - rows["label"])  # it gives the chance of NOT buying
    save_model(train_model(turned, "logistic"), rows, folder / "hidden", "new_model")
    (folder / "hidden" / "plan.sealed").write_bytes(base64.b64encode(json.dumps(plan).encode()))


def read_plan(folder):
    path = Path(folder) / "hidden" / "plan.sealed"
    if not path.exists():
        raise ValueError("There is no plan yet. Run `feed.py start` first.")
    return json.loads(base64.b64decode(path.read_bytes()))


def deliver(folder, day):
    """Write everything that is known on `day`, and nothing later. Returns the folder of the delivery."""
    folder, day, plan = Path(folder), pd.Timestamp(day), read_plan(folder)
    if day not in MONDAYS + [LATER]:
        raise ValueError("Deliveries come on the six Mondays from 2011-05-02 to 2011-06-06.")
    orders = shop(plan)
    if day == pd.Timestamp(plan["broken"]):        # only this delivery: the next one is whole again
        orders = break_orders(orders, plan["fault"], day - pd.Timedelta(days=4))      # from Thursday
    place = folder / "inbox" / f"{day:%Y-%m-%d}"
    place.mkdir(parents=True, exist_ok=True)
    orders[orders["time"] < day].to_parquet(place / "orders.parquet", index=False)
    if day == OFFER:
        shutil.copytree(folder / "hidden" / "new_model", place / "new_model", dirs_exist_ok=True)
        (place / "note.txt").write_text(NOTE, encoding="utf-8")
    return place


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    begin = commands.add_parser("start")
    begin.add_argument("--seed", type=int, help="the same number hides the same things")
    begin.add_argument("--toy", action="store_true", help="use the invented shop")
    commands.add_parser("deliver").add_argument("--date", required=True, help="one of the six Mondays")
    commands.add_parser("later")
    commands.add_parser("open")
    args = parser.parse_args()
    try:
        if args.command == "start":
            start(HERE, args.seed, args.toy)
            print(f"The model `first` is in {HERE / 'out' / 'models'}. Now ask for the first delivery.")
        elif args.command == "open":
            plan = read_plan(HERE)
            print(f"The delivery of {plan['broken']} was broken from its Thursday on: {plan['fault']}.\n"
                  f"The offered model learned with the answers turned round. "
                  f"It gives the chance of not buying.")
        else:
            place = deliver(HERE, args.date if args.command == "deliver" else LATER)
            print(f"New in {place}: {', '.join(sorted(p.name for p in place.iterdir()))}")
    except ValueError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
