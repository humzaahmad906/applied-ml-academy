"""Project 2, one possible solution. Open it only after your own job.py passes check.py, or if you are stuck.

Not run on the real workbook. Tried on the invented shop on 24 December 2026.
From the course folder, with FOLDER = code/project_six_mondays/out:

    python code/project_six_mondays/solution/job.py run --date 2011-05-02 --orders FILE --home FOLDER
    python code/project_six_mondays/solution/job.py look NAME --date 2011-05-16 --orders FILE --home FOLDER
    python code/project_six_mondays/solution/job.py use NAME --why "..." --home FOLDER
    python code/project_six_mondays/solution/job.py sheet --today 2011-07-04 --orders FILE --home FOLDER

The functions come from the lessons. Only `look` and the command line are new.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # code/. In your job.py: parents[1]

from every_monday import in_use, run, use, write_whole
from monday_list import SIZE, load_saved, make_list, the_monday
from shop_lab import predict, snapshot
from was_it_right import sheet


def look(orders, monday, home, name, size):
    """Print the lists of the model in use and of `name` for one Monday. Writes nothing."""
    rows = snapshot(orders[orders["time"] < monday], monday)
    lists = []
    for model_name in (in_use(home), name):
        model, card = load_saved(Path(home) / "models", model_name)
        calls = make_list(rows, predict(model, rows), size).merge(rows, on="customer")
        lists.append(calls)
        print(f"{model_name}, trained on {card['trained_on'][0]} to {card['trained_on'][1]}: "
              f"{calls['days_since_order'].mean():.1f} days since the last order on average")
        print(calls[["rank", "customer", "chance", "days_since_order", "orders_90d"]]
              .head(10).to_string(index=False))
    print(f"shared: {len(set(lists[0]['customer']) & set(lists[1]['customer']))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    parsers = {name: commands.add_parser(name) for name in ("run", "look", "use", "sheet")}
    for name, command in parsers.items():
        command.add_argument("--home", required=True)
        if name != "use":
            command.add_argument("--orders", required=True, help="the file of one delivery")
        if name in ("run", "look"):
            command.add_argument("--date", required=True, help="the Monday of the list")
            command.add_argument("--size", type=int, default=SIZE)
        if name in ("look", "use"):
            command.add_argument("name")
    parsers["run"].add_argument("--release", metavar="WHY")
    parsers["use"].add_argument("--why", required=True)
    parsers["sheet"].add_argument("--today", required=True)
    args = parser.parse_args()

    try:
        if args.command == "use":
            use(args.home, args.name, args.why)
            print(f"Now in use: {args.name}")
            return 0
        orders = pd.read_parquet(args.orders)
        if args.command == "sheet":
            table = sheet(args.home, orders, args.today)
            write_whole(table.to_csv(index=False), Path(args.home) / "sheet.csv")
            print(table.to_string(index=False))
            return 0
        monday = the_monday(args.date)
        if args.command == "look":
            look(orders, monday, args.home, args.name, args.size)
            return 0
        status = run(orders, monday, args.home, args.size, args.release)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
    print(f"{status['monday']}: {status['state']}, model {status['model']}, {status['names']} names, "
          f"finished {status['finished']}")
    for sentence in status["problems"]:
        print(f"  {sentence}")
    return 0 if status["state"] == "sent" else 1


if __name__ == "__main__":
    sys.exit(main())
