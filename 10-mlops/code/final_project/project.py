"""Not run on the real shop data yet, only on a small invented shop. The final project, one command per step.

python code/final_project/project.py build --today 2011-07-04 --why "first try"           # development: as often as you like
python code/final_project/project.py build --today 2011-09-05 --why "release" --register   # opens the test weeks: ONCE
python code/final_project/project.py record 1 --today 2011-09-05                           # facts from the machine, words from code/final_project/statement.json
python code/final_project/project.py approve 1 --name "Sam" --role owner --today 2011-09-05
python code/final_project/project.py promote 1 --who you --why "passed" --today 2011-09-05
python code/final_project/project.py monday --date 2011-09-12                              # the weekly job
python code/final_project/project.py shadow --old 1 --new 2 --dates 2011-10-03 2011-10-10 --today 2011-10-10
python code/final_project/project.py monday --date 2011-10-17 --candidate 2 --share 0.2    # the canary, after record 2 and approve 2
python code/final_project/project.py undo --who you --why "practice" --today 2011-10-18
python code/final_project/project.py rebuild 1                                             # for the stranger
python code/final_project/project.py who --date 2011-10-17
python code/final_project/project.py surprise                                              # hides one fault; `surprise --open` shows it
"""
import argparse
import base64
import json
import os
import secrets
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path[:0] = [str(HERE), str(CODE), str(CODE / "project_bad_month")]

import task
from canary_lab import Sprt, in_canary
from data_checks_lab import check_orders
from data_store_lab import get, put
from faults import DATA_FAULTS, data_as_seen, draw_plan
from model_record_lab import approve, build_record, problems, promote
from prediction_log_lab import log_predictions, read_log
from registry_lab import Registry, changed_environment, make_record
from repeat_lab import code_version
from shop_lab import FEATURES, SPLITS, load_orders, snapshot
from tracker_lab import load_runs, log_run

WORK = HERE / "work"
RAW = CODE.parent / "data" / "online_retail_II.xlsx"
STORE, RUNS, LOG, HIDDEN = WORK / "store", WORK / "runs", WORK / "predictions.jsonl", WORK / "surprise.sealed"
SETTINGS, STATEMENT = HERE / "settings.json", HERE / "statement.json"
WEEK = pd.Timedelta(days=7)
GATE_WEEKS = 5
MAX_JUMP = 1.5                      # the total may not change by more than this factor from one Monday to the next
TOLERANCE = 1e-9                    # relative, for a rebuild on the same machine


def registry(today):
    return Registry(str(WORK / "registry"), now=lambda: pd.Timestamp(today).isoformat())


def write_whole(path, text):
    """The file appears only when it is complete (lesson 10.12)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(text)
    os.replace(part, path)


def monday_only(text):
    day = pd.Timestamp(text)
    if day.dayofweek != 0 or day != day.normalize():
        raise SystemExit(f"{text} is not a Monday")
    return day


def last_closed(moment):
    """The newest Monday whose 30 days are over at `moment`."""
    day = moment - task.HORIZON
    return (day - pd.Timedelta(days=day.dayofweek)).normalize()


def calendar(today):
    """Five gate Mondays, and training Mondays whose labels close before the first of them."""
    gate_days = pd.date_range(end=last_closed(today), periods=GATE_WEEKS, freq="7D")
    return pd.date_range(task.FIRST_MONDAY, last_closed(gate_days[0]), freq="7D"), gate_days


def broken_rules(orders, monday, reference_end):
    week = orders[(orders["time"] >= monday - WEEK) & (orders["time"] < monday)]
    usual = orders[(orders["time"] >= reference_end - 13 * WEEK) & (orders["time"] < reference_end)]
    return check_orders(week, usual, until=monday)


def champion(reg):
    try:
        return reg.resolve("champion")
    except KeyError:
        return None


def load(reg, version):
    """Only our own registry, with the hash checked: joblib runs code when it loads."""
    path = reg.path(version)
    differences = changed_environment(reg.record(version))
    if differences:
        raise SystemExit("other package versions than at training: " + "; ".join(differences))
    return joblib.load(path)


# ---------- build and rebuild ----------

def build(today, why, register):
    today = monday_only(today)
    raw = RAW if RAW.exists() else RAW.with_suffix(".parquet")
    key = put(raw, str(STORE))
    orders = load_orders(RAW)
    orders = orders[orders["time"] < today]
    broken = broken_rules(orders, today, today - WEEK)
    if broken:
        raise SystemExit("refused, nothing was trained:\n- " + "\n- ".join(broken))
    settings = json.loads(SETTINGS.read_text())
    train_days, gate_days = calendar(today)
    train_rows, gate_rows = task.make_rows(orders, train_days), task.make_rows(orders, gate_days)
    model = task.train(train_rows, **settings)

    reg = registry(today)
    current = champion(reg)
    old = task.baseline(train_rows, gate_rows) if current is None else task.predict(load(reg, current), gate_rows)
    result = task.gate(gate_rows, task.predict(model, gate_rows), old, first=current is None)
    code = code_version()
    tags = {"code": code, "data": key, "suffix": raw.suffix, "today": str(today.date()), "why": why,
            "trained_on": f"{train_days[0].date()} to {train_days[-1].date()}",
            "gate_weeks": f"{gate_days[0].date()} to {gate_days[-1].date()}",
            "labels_closed": str((gate_days[-1] + task.HORIZON).date())}
    earlier = [r for r in load_runs(str(RUNS)) if r["tags"]["gate_weeks"] == tags["gate_weeks"]] if RUNS.exists() else []
    metrics = {"deviance": result["scores"].get("all", {}).get("new"), "total": result["scores"].get("total")}
    metrics = {name: value for name, value in metrics.items() if value is not None}      # none if the answers are unusable
    run_id = log_run(settings, metrics, tags, folder=str(RUNS))
    print(json.dumps(result, indent=2, default=float))
    print(f"run {run_id}. These gate weeks were used by {len(earlier)} earlier runs.")
    if register:
        WORK.mkdir(exist_ok=True)
        joblib.dump(model, WORK / "model.joblib")
        groups = {name: score for name, score in result["scores"].items() if name in ("UK", "not UK")}
        version = reg.add(WORK / "model.joblib", make_record(train_rows, FEATURES, code=code, data=key, run_id=run_id,
                                                             today=str(today.date()), gate=result, groups=groups))
        print(f"registered as version {version}. It is not in use yet.")


def rebuild(version):
    """Everything comes from the version number: record -> run -> data, settings, dates."""
    record = registry("2011-01-01").record(version)
    run = next(r for r in load_runs(str(RUNS)) if r["id"] == record["run_id"])
    if run["tags"]["code"] != code_version():
        print(f"careful: the code differs. The model was made with {run['tags']['code']}")
    copy = WORK / "rebuild" / f"orders{run['tags']['suffix']}"
    copy.parent.mkdir(exist_ok=True)
    get(record["data"], str(copy), str(STORE))
    today = pd.Timestamp(run["tags"]["today"])
    orders = load_orders(copy)
    orders = orders[orders["time"] < today]
    train_days, gate_days = calendar(today)
    again = task.train(task.make_rows(orders, train_days), **run["params"])
    rows = task.make_rows(orders, gate_days)
    a, b = task.predict(load(registry(today), version), rows), task.predict(again, rows)
    gap = float(np.max(np.abs(a - b) / np.maximum(np.abs(a), task.MIN_POUNDS)))
    print(f"largest relative difference over {len(rows)} rows: {gap:.2e}. {'SAME MODEL' if gap <= TOLERANCE else 'NOT THE SAME'}")


# ---------- the record ----------

def record_path(version):
    return WORK / "records" / f"{version}.json"


def make_model_record(version, today):
    reg = registry(today)
    stored = reg.record(version)
    run = next(r for r in load_runs(str(RUNS)) if r["id"] == stored["run_id"])
    record = build_record(version, reg.path(version), json.loads(STATEMENT.read_text()), run, stored["gate"], stored["groups"], today)
    write_whole(record_path(version), json.dumps(record, indent=2))
    print(f"{record_path(version)} written. Still missing:")
    for sentence in problems(record, today, made_by=""):
        print("-", sentence)


def add_approval(version, name, role, today):
    record = json.loads(record_path(version).read_text())
    approve(record, name, role, today)
    write_whole(record_path(version), json.dumps(record, indent=2))


def move_champion(version, who, why, today):
    try:
        promote(registry(today), json.loads(record_path(version).read_text()), today, who, why)
    except PermissionError as error:
        raise SystemExit(str(error)) from None
    print(f"champion is version {version}")


def who_did(date):
    reg, end = registry(date), f"{date}T23:59:59"
    version = reg.resolve_at("champion", end)
    move = [m for m in reg.history() if m["alias"] == "champion" and m["time"] <= end][-1]
    print(f"champion on {date}: version {version}\nlast move: {move}")
    for a in json.loads(record_path(version).read_text())["approvals"]:
        print(f"approved by {a['name']} ({a['role']}) on {a['on']} {a['note']}")


# ---------- shadow, canary, the weekly job ----------

def seen_on(monday):
    orders = load_orders(RAW)
    plan = json.loads(base64.b64decode(HIDDEN.read_bytes())) if HIDDEN.exists() else []
    return data_as_seen(orders, plan, [], monday)


def shadow(old, new, dates, today):
    reg, today = registry(today), pd.Timestamp(today)
    models, orders = {v: load(reg, v) for v in (old, new)}, load_orders(RAW)
    closed = []
    for monday in map(monday_only, dates):
        rows = snapshot(orders, monday)
        a, b = (task.predict(models[v], rows) for v in (old, new))
        shared = len(set(task.top(rows, a)) & set(task.top(rows, b)))
        print(f"{monday.date()}  shared on the list {shared} of {task.LIST_SIZE}   total {a.sum():,.0f} against {b.sum():,.0f}"
              f"   unusable answers {int(task.invalid(b).sum())} of {len(rows)}")
        if monday + task.HORIZON <= today:
            closed.append(rows.assign(label=task.label(orders, rows, monday), a=a, b=b))
    if closed:
        rows = pd.concat(closed, ignore_index=True)
        print(f"{len(closed)} weeks have closed labels:")
        print(json.dumps(task.gate(rows, rows["b"].to_numpy(), rows["a"].to_numpy(), first=False), indent=2, default=float))


def weekly(date, candidate, share, release):
    monday = monday_only(date)
    target = WORK / "lists" / f"{monday.date()}.csv"
    if target.exists():
        raise SystemExit(f"{target} exists. A rerun changes nothing.")
    reg = registry(monday)
    version = champion(reg)
    if version is None:
        raise SystemExit("no champion yet")
    orders = seen_on(monday)
    rows = snapshot(orders, monday)
    estimate = task.predict(load(reg, version), rows)
    used = np.full(len(rows), version)
    if candidate:                                                    # real customers, so it needs its approval first
        file = record_path(candidate)
        found = problems(json.loads(file.read_text()), str(monday.date()), made_by="") if file.exists() else ["no record"]
        if found:
            raise SystemExit(f"version {candidate} may not serve customers: " + "; ".join(found))
        chosen = np.array([in_canary(c, share, salt=f"version-{candidate}") for c in rows["customer"]])
        estimate = np.where(chosen, task.predict(load(reg, candidate), rows), estimate)
        used[chosen] = candidate

    trained = pd.Timestamp(reg.record(version)["today"])            # the reference stays where the build accepted it
    alarms = broken_rules(orders, monday, min(trained, monday - WEEK))
    if task.invalid(estimate).any():
        alarms.append(f"{int(task.invalid(estimate).sum())} estimates cannot be used.")
    if LOG.exists():
        log = read_log(str(LOG))
        before = log[log["as_of"] == monday - WEEK]["p"].sum()
        if before > 0 and not 1 / MAX_JUMP <= estimate.sum() / before <= MAX_JUMP:
            alarms.append(f"The total is {estimate.sum() / before:.2f} times last Monday's.")
    if alarms and not release:
        raise SystemExit(f"HELD, no list for {monday.date()}:\n- " + "\n- ".join(alarms)
                         + '\nLook first. A person can send it with --release "name: reason".')

    for v in np.unique(used):
        log_predictions(rows[used == v], estimate[used == v], int(v), str(LOG))
    table = rows[["customer"]].assign(estimate=estimate, version=used).set_index("customer").loc[task.top(rows, estimate)]
    write_whole(target, table.round(2).to_csv())
    note = {"date": str(monday.date()), "total": float(estimate.sum()), "customers": len(rows), "alarms": alarms, "released": release}
    write_whole(target.with_suffix(".json"), json.dumps(note, indent=2))
    print(f"{target} written. Total for the next 30 days: {estimate.sum():,.0f} pounds, {len(rows)} customers.")
    if candidate:
        canary(candidate, monday, task.invalid(estimate[used == candidate]))


def canary(candidate, monday, failed):
    """Adds this Monday to the count and replays the stop rule of lesson 10.22 over all Mondays so far."""
    file = WORK / f"canary-{candidate}.json"
    weeks = json.loads(file.read_text()) if file.exists() else {}
    weeks[str(monday.date())] = [bool(f) for f in failed]
    write_whole(file, json.dumps(weeks))
    test, answer = Sprt(p_ok=0.01, p_bad=0.03), "go on"
    for day in sorted(weeks):
        for one in weeks[day]:
            answer = test.update(one)
    print(f"canary of version {candidate}: {sum(map(len, weeks.values()))} answers, {sum(map(sum, weeks.values()))} failed: {answer}")


def surprise(show, seed):
    if show:
        print(base64.b64decode(HIDDEN.read_bytes()).decode())
        return
    if HIDDEN.exists():
        raise SystemExit("a fault is hidden already")
    mondays = list(pd.date_range(*SPLITS["live"], freq="7D"))
    plan = draw_plan(mondays, secrets.randbelow(10**9) if seed is None else seed)
    event = next(e for e in plan if e["cause"] in DATA_FAULTS)
    aside = WORK / "before-the-drill"                                # the drill replays the ten Mondays from the start
    aside.mkdir(parents=True, exist_ok=True)
    for old in (WORK / "lists", LOG):
        if old.exists():
            old.rename(aside / old.name)
    HIDDEN.write_bytes(base64.b64encode(json.dumps([event]).encode()))
    print(f"One fault is hidden somewhere between {mondays[0].date()} and {mondays[-1].date()}.")


def main():
    parser = argparse.ArgumentParser(description="The final project of course 10")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, *options):
        p = commands.add_parser(name)
        for flag, settings in options:
            p.add_argument(flag, **settings)

    need, number = {"required": True}, {"type": int}
    add("build", ("--today", need), ("--why", need), ("--register", {"action": "store_true"}))
    add("rebuild", ("version", number))
    add("record", ("version", number), ("--today", need))
    add("approve", ("version", number), ("--name", need), ("--role", {"required": True, "choices": ["owner", "risk"]}), ("--today", need))
    add("promote", ("version", number), ("--who", need), ("--why", need), ("--today", need))
    add("undo", ("--who", need), ("--why", need), ("--today", need))
    add("who", ("--date", need))
    add("shadow", ("--old", {"type": int, "required": True}), ("--new", {"type": int, "required": True}),
        ("--dates", {"nargs": "+", "required": True}), ("--today", need))
    add("monday", ("--date", need), ("--candidate", number), ("--share", {"type": float, "default": 0.2}), ("--release", {}))
    add("surprise", ("--open", {"action": "store_true"}), ("--seed", number))
    a = parser.parse_args()
    if a.command == "build":
        build(a.today, a.why, a.register)
    elif a.command == "rebuild":
        rebuild(a.version)
    elif a.command == "record":
        make_model_record(a.version, a.today)
    elif a.command == "approve":
        add_approval(a.version, a.name, a.role, a.today)
    elif a.command == "promote":
        move_champion(a.version, a.who, a.why, a.today)
    elif a.command == "undo":
        print("champion is version", registry(a.today).undo("champion", a.who, a.why))
    elif a.command == "who":
        who_did(a.date)
    elif a.command == "shadow":
        shadow(a.old, a.new, a.dates, a.today)
    elif a.command == "monday":
        weekly(a.date, a.candidate, a.share, a.release)
    else:
        surprise(a.open, a.seed)


if __name__ == "__main__":
    main()
