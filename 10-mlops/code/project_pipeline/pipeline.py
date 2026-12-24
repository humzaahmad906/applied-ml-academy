"""One dated run: new orders -> checks -> features -> model -> gate -> registry.

Not run on the real workbook yet: every command was tried on an invented shop only (shop_lab.toy_orders).

python code/project_pipeline/pipeline.py run --date 2011-06-06                  # a Monday: the run knows only what was known then
python code/project_pipeline/pipeline.py run --date 2011-07-04 --fault pence    # spoil the newest week: must stop before training
python code/project_pipeline/pipeline.py run --date 2011-07-04 --spoil          # shuffle the labels: registered, not promoted
python code/project_pipeline/pipeline.py undo --who sam --why "list looks odd"  # back to the champion before
python code/project_pipeline/pipeline.py status
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))

from pipeline_lab import Step, file_hash, load, run
from registry_lab import Registry, make_record
from shop_lab import FEATURES

ORDERS = CODE.parent / "data" / "online_retail_II.xlsx"
FIRST_MONDAY = pd.Timestamp("2010-03-01")       # the first one with 90 full days behind it (lesson 10.1)
HORIZON = pd.Timedelta(days=30)
GATE_WEEKS = 5
LIBRARIES = {name: str(CODE / f"{name}.py") for name in ("shop_lab", "data_checks_lab", "gate_lab")}


# ---------- 1. Which Mondays may this run use? ----------
def last_closed(moment):
    """The newest Monday whose 30 days are over at `moment`."""
    day = moment - HORIZON
    return day - pd.Timedelta(days=day.dayofweek)


def calendar(date):
    """Mondays for training and for the gate, as text. No training label reaches into the gate weeks."""
    date = pd.Timestamp(date)
    if date.dayofweek != 0 or date != date.normalize():
        raise SystemExit(f"{date} is not a Monday at 00:00")
    gate_days = pd.date_range(end=last_closed(date), periods=GATE_WEEKS, freq="7D")
    train_days = pd.date_range(FIRST_MONDAY, last_closed(gate_days[0]), freq="7D")
    if len(train_days) == 0:
        raise SystemExit(f"{date.date()} is too early: no closed Monday is left for training")
    return [[str(d.date()) for d in days] for days in (train_days, gate_days)]


# ---------- 2. The steps. Each one writes one file and changes nothing else ----------
def check(orders, _shop, _checks, out, date, fault):
    import pandas as pd
    from data_checks_lab import check_orders
    from shop_lab import break_orders
    now, week = pd.Timestamp(date), pd.Timedelta(weeks=1)
    orders = pd.read_parquet(orders)
    orders = orders[orders["time"] < now]                               # nothing from after the run's date
    if fault:
        orders = break_orders(orders, fault, now - week)
    time, start = orders["time"], now - 4 * week
    problems = check_orders(orders[time >= start],
                            orders[(time >= start - 52 * week) & (time < start)], until=now)
    if problems:
        raise SystemExit("refused, nothing was trained:\n- " + "\n- ".join(problems))
    if fault:
        raise SystemExit(f"the checks MISSED the fault {fault}. Nothing was trained.")
    orders.to_parquet(out, index=False)


def features(orders, _shop, out, train_days, gate_days):
    import pandas as pd
    from shop_lab import _label, snapshot                               # _label refuses a label that is not closed
    orders = pd.read_parquet(orders)
    tables = []
    for part, days in (("train", train_days), ("gate", gate_days)):
        for day in days:
            rows = snapshot(orders, day)
            tables.append(rows.assign(label=_label(orders, rows, pd.Timestamp(day)), part=part))
    pd.concat(tables, ignore_index=True).to_parquet(out, index=False)


def train(rows, _shop, out, kind, seed, spoil):
    import joblib
    import numpy as np
    import pandas as pd
    from shop_lab import train_model
    rows = pd.read_parquet(rows)
    rows = rows[rows["part"] == "train"].reset_index(drop=True)
    if spoil:
        rows["label"] = np.random.default_rng(seed).permutation(rows["label"].to_numpy())
    joblib.dump(train_model(rows, kind=kind, seed=seed), out)


def judge(rows, model, _shop, _gate, *rest):
    import json
    from pathlib import Path
    import joblib
    import pandas as pd
    from gate_lab import gate
    from shop_lab import baseline
    *champion, out = rest                                               # no champion on the very first run
    rows = pd.read_parquet(rows)
    old_rows = rows[rows["part"] == "train"].reset_index(drop=True)
    new_rows = rows[rows["part"] == "gate"].reset_index(drop=True)
    new_rows["baseline"] = baseline(old_rows, new_rows)
    old = joblib.load(champion[0]) if champion else None                # our own registry only: this runs code
    Path(out).write_text(json.dumps(gate(old, joblib.load(model), new_rows), indent=2))


# ---------- 3. The registry: the only part that remembers ----------
def champion_now(registry):
    try:
        return registry.resolve("champion")
    except KeyError:
        return None


def pin_champion(registry, date, pins):
    """The champion that this date is judged against. Read once, then kept for every rerun."""
    file = pins / f"{date}.json"
    if not file.exists():
        pins.mkdir(parents=True, exist_ok=True)
        draft = file.with_suffix(".part")
        draft.write_text(json.dumps({"champion": champion_now(registry)}))
        os.replace(draft, file)
    pinned = json.loads(file.read_text())["champion"]
    if pinned is not None and registry.record(pinned)["run_date"] >= date:
        raise SystemExit(f"champion {pinned} comes from {registry.record(pinned)['run_date']} and may have learned "
                         f"from the gate weeks of {date}. This pipeline does not judge old dates.")
    return pinned


def find_version(registry, run_key):
    version = 1
    while True:
        try:
            if registry.record(version).get("run_key") == run_key:
                return version
        except KeyError:
            return None
        version += 1


def register(registry, files, date, pinned, settings, commit):
    """Add the model once, then promote it at most once. Safe to call again after a crash."""
    # Made from what went in, not from the model file: training again can give other bytes for the same model.
    run_key = f"{Path(files['train']).name}, champion {pinned}, gate {file_hash(LIBRARIES['gate_lab'])[:16]}"
    verdict = json.loads(Path(files["gate"]).read_text())
    version = find_version(registry, run_key)
    if version is None:
        rows = pd.read_parquet(files["features"])
        record = make_record(rows[rows["part"] == "train"], FEATURES, code=commit, data=file_hash(files["check"]),
                             run_date=date, run_key=run_key, settings=settings, judged_against=pinned, gate=verdict)
        version = registry.add(files["train"], record)                  # a crash after this line is repaired below
        print(f"registered version {version}")
    else:
        print(f"version {version} is already registered")

    was_champion = any(m["alias"] == "champion" and m["version"] == version and m["action"] == "point"
                       for m in registry.history())
    if not verdict["passed"]:
        print("not promoted:\n- " + "\n- ".join(verdict["reasons"]))
    elif settings["spoil"]:
        raise SystemExit("the gate MISSED a model with shuffled labels. Not promoted.")
    elif was_champion:
        print("it had its promotion before: nothing to do")
    elif champion_now(registry) != pinned:
        print(f"not promoted: it was judged against {pinned}, but the champion is now "
              f"{champion_now(registry)}. To judge again, delete pins/{date}.json")
    else:
        registry.point("champion", version, "pipeline", f"passed gate, run of {date}")
        print(f"version {version} is the champion")


# ---------- 4. The commands ----------
def current_commit():
    text = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
                          cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
    if text.endswith("-dirty"):
        raise SystemExit("commit your changes first: the record of a model must name its code")
    return text


def dated_run(date, orders, home, fault, spoil):
    date = str(pd.Timestamp(date).date())
    commit = current_commit()
    train_days, gate_days = calendar(date)
    registry = Registry(str(home / "registry"))
    pinned = pin_champion(registry, date, home / "pins")
    shop, checks, gate_code = (LIBRARIES[n] for n in ("shop_lab", "data_checks_lab", "gate_lab"))
    settings = {"kind": "boosting", "seed": 0, "spoil": spoil}
    champion = [] if pinned is None else [str(registry.path(pinned))]
    steps = [Step("load", load, [str(orders), shop]),
             Step("check", check, ["load", shop, checks], {"date": date, "fault": fault}),
             Step("features", features, ["check", shop], {"train_days": train_days, "gate_days": gate_days}),
             Step("train", train, ["features", shop], settings),
             Step("gate", judge, ["features", "train", shop, gate_code, *champion])]
    result = run(steps, str(home / "cache"))
    for name, item in result.items():
        print(f"{name:<9} {'skipped' if item['cached'] else 'ran'}")
    register(registry, {n: r["path"] for n, r in result.items()}, date, pinned, settings, commit)


def status(home):
    registry = Registry(str(home / "registry"))
    for move in registry.history():
        print(move)
    print("champion:", champion_now(registry))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--orders", type=Path, default=ORDERS)
    cli.add_argument("--home", type=Path, default=HERE / "work", help="cache, pins and registry")
    commands = cli.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("--date", required=True)
    one.add_argument("--fault", choices=["pence", "no_customer", "late_day"])
    one.add_argument("--spoil", action="store_true", help="shuffle the training labels")
    two = commands.add_parser("undo")
    two.add_argument("--who", required=True)
    two.add_argument("--why", required=True)
    commands.add_parser("status")
    args = cli.parse_args()
    if args.command == "run":
        dated_run(args.date, args.orders, args.home, args.fault, args.spoil)
    elif args.command == "undo":
        print("champion:", Registry(str(args.home / "registry")).undo("champion", args.who, args.why))
    else:
        status(args.home)
