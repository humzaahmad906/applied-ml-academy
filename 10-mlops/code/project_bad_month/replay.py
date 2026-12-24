"""Not run on the real shop data yet. Project 4: ten live Mondays, one at a time, with hidden faults.

Tried only on a small invented shop. Order of the commands, from the course folder:

python code/project_bad_month/replay.py quiet                          # numbers from quiet weeks; then fill in code/project_bad_month/limits.json
python code/project_bad_month/replay.py start                          # trains, freezes the limits, seals the faults
python code/project_bad_month/replay.py monday                         # this Monday's report; repeat as often as you like
python code/project_bad_month/replay.py decide send --note "all quiet"
python code/project_bad_month/replay.py decide baseline --cause pence --note "median price is 100 times last week's"
python code/project_bad_month/replay.py training --rebuild 2011-10-03 --leave-out 2011-10-10      # after the tenth decision
python code/project_bad_month/replay.py score
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from data_checks_lab import check_orders
from drift_lab import make_edges, psi
from faults import CAUSES, DATA_FAULTS, WEEK, data_as_seen, open_seal, seal
from late_labels_lab import add_labels, closed
from prediction_log_lab import log_predictions, read_log
from registry_lab import Registry
from shop_lab import FEATURES, SPLITS, baseline, load_orders, log_loss, make_rows, predict, snapshot, train_model

RUN = HERE / "run"
STATE, SEALED, LOG = RUN / "state.json", RUN / "plan.sealed", RUN / "predictions.jsonl"
WORKBOOK = HERE.parents[1] / "data" / "online_retail_II.xlsx"
LIMITS = HERE / "limits.json"
NOTES = HERE / "incidents"
DECISIONS = ("send", "hold", "last_week", "baseline")
LIST_SIZE = 100
MAX_FALSE_ALARMS = 2
MONDAYS = list(pd.date_range(*SPLITS["live"], freq="7D"))
YEAR = pd.Timedelta(days=364)                       # 52 weeks, so a Monday stays a Monday
LAST_LABEL_CLOSED = pd.Timestamp("2011-12-07")


# ---------- small helpers ----------

def call_list(rows, chance):
    """The customers with the lowest chance. Ties go to the longest silence, then the lowest number."""
    table = pd.DataFrame({"customer": rows["customer"].to_numpy(), "chance": np.asarray(chance),
                          "silence": -rows["days_since_order"].to_numpy()})
    table = table.sort_values(["chance", "silence", "customer"])
    return [int(c) for c in table["customer"].head(LIST_SIZE)]


def shift(reference, current):
    return psi(reference, current, make_edges(reference))


def week_facts(orders, monday):
    """Plain facts about the raw lines of the seven days before `monday`."""
    lines = orders[(orders["time"] >= monday - WEEK) & (orders["time"] < monday)]
    return {"lines": len(lines), "no_customer": lines["customer"].isna().mean(),
            "median_price": lines["price"].median(),
            "hours_since_line": (monday - lines["time"].max()).total_seconds() / 3600}


def broken_rules(orders, monday, reference_end):
    """The rules of lesson 10.6 for the last seven days, against the 13 weeks before `reference_end`."""
    week = orders[(orders["time"] >= monday - WEEK) & (orders["time"] < monday)]
    usual = orders[(orders["time"] >= reference_end - 13 * WEEK) & (orders["time"] < reference_end)]
    return check_orders(week, usual, until=monday)


def signals(orders, model, monday, served=None):
    """The numbers that can ring, and the PSI of each feature to last week and to the same week a year ago.

    served: last week's lines of the prediction log. Chances are compared with those, so a new model shows.
    """
    rows, before, year_ago = (snapshot(orders, day) for day in (monday, monday - WEEK, monday - YEAR))
    p = predict(model, rows)
    last = before.assign(p=predict(model, before)) if served is None else served
    detail = pd.DataFrame({"last_week": {f: shift(before[f], rows[f]) for f in FEATURES},
                           "last_year": {f: shift(year_ago[f], rows[f]) for f in FEATURES}})
    numbers = {**week_facts(orders, monday), "psi_week": detail["last_week"].max(),
               "psi_year": detail["last_year"].max(), "psi_chance": shift(last["p"], p),
               "names_kept": len(set(call_list(rows, p)) & set(call_list(last, last["p"])))}
    return {name: float(value) for name, value in numbers.items()}, detail


def ringing(numbers, limits):
    """One sentence for each number outside its limits. A missing number rings too."""
    return [f"{name} is {numbers[name]:.4g}, allowed {low} to {high}"
            for name, (low, high) in limits.items() if not low <= numbers[name] <= high]


def load_state():
    if not STATE.exists():
        raise SystemExit("run `python code/project_bad_month/replay.py start` first")
    return json.loads(STATE.read_text())


def save_state(state):
    STATE.write_text(json.dumps(state, indent=1))


def registry(day=None):
    """`day` is the date in the replay. It goes into the history instead of today's date."""
    return Registry(str(RUN / "registry"), now=lambda: pd.Timestamp(day).isoformat())


def champion():
    reg = registry()
    version = reg.resolve("champion")
    return version, joblib.load(reg.path(version))


# ---------- the commands ----------

def quiet():
    orders = load_orders(WORKBOOK)
    model = train_model(make_rows(orders, "train"))
    table = {}
    for split in ("valid", "test"):
        for monday in pd.date_range(*SPLITS[split], freq="7D"):
            table[monday.date()] = signals(orders[orders["time"] < monday], model, monday)[0]
            for sentence in broken_rules(orders, monday, monday - WEEK):
                print(monday.date(), "check:", sentence)
    print(pd.DataFrame(table).T.round(4).to_string())


def start(seed):
    if RUN.exists():
        raise SystemExit("a replay already exists. Delete the folder run/ by hand to begin a new one.")
    limits = json.loads(LIMITS.read_text())
    if any(value is None for pair in limits.values() for value in pair):
        raise SystemExit("fill in every limit in limits.json first (use `quiet`)")
    (RUN / "rows").mkdir(parents=True)
    orders = load_orders(WORKBOOK)
    train = make_rows(orders, "train")
    train.to_parquet(RUN / "train_rows.parquet")
    first = train_model(train)

    # Two models wait for a night job. One is honest. The other was trained on labels joined to the wrong customers.
    more = pd.concat([train, make_rows(orders, "valid")], ignore_index=True)
    mixed = more.assign(label=np.random.default_rng(0).permutation(more["label"].to_numpy()))
    joblib.dump(first, RUN / "first.joblib")
    joblib.dump(train_model(more), RUN / "harmless_model.joblib")
    joblib.dump(train_model(mixed), RUN / "wrong_model.joblib")

    reg = registry(MONDAYS[0])
    version = reg.add(str(RUN / "first.joblib"), {"made_by": "you", "rows": "train"})
    reg.point("champion", version, "you", "first release")
    for monday in pd.date_range(SPLITS["test"][0], MONDAYS[0] - WEEK, freq="7D"):     # trial weeks before the start
        rows = snapshot(orders, monday)
        log_predictions(rows, predict(first, rows), version, str(LOG))
    save_state({"seal": seal(MONDAYS, SEALED, seed), "limits": limits, "next": 0, "repaired": [],
                "moves": [], "rolled_back": False, "decisions": []})
    print("Ready. The faults are sealed and the limits are frozen. Next: python code/project_bad_month/replay.py monday")


def current(state, orders):
    """Today's Monday, the data as the shop sees it, and the night job if it ran last night."""
    if state["next"] >= len(MONDAYS):
        raise SystemExit("all ten Mondays are decided. Next: training, then score.")
    plan, i = open_seal(SEALED, state["seal"]), state["next"]
    for event in plan:
        if event["cause"] not in DATA_FAULTS and event["first_list"] == i and not state["moves"]:
            reg = registry(MONDAYS[i])
            version = reg.add(str(RUN / f"{event['cause']}.joblib"), {"made_by": "night job", "rows": "train + valid"})
            reg.point("champion", version, "night job", "weekly retrain")
            state["moves"].append(version)
            save_state(state)
    return MONDAYS[i], data_as_seen(orders, plan, state["repaired"], MONDAYS[i]), plan


def monday():
    state = load_state()
    orders = load_orders(WORKBOOK)
    now, seen, _ = current(state, orders)
    reg = registry()
    version, model = champion()
    print(f"\nMonday {now.date()}, list {state['next'] + 1} of {len(MONDAYS)}")

    print("\n1. The raw lines of the last seven days")
    for name, day in [("this week", now), ("a week ago", now - WEEK), ("a year ago", now - YEAR)]:
        facts = week_facts(seen, day)
        print(f"  {name:<11} lines {facts['lines']:>6}  without customer {facts['no_customer']:.1%}"
              f"  median price {facts['median_price']:.2f}  newest line {facts['hours_since_line']:.0f} hours old")
    # The reference stays fixed: these weeks were accepted before the start, and no injected fault touches them.
    for sentence in broken_rules(seen, now, MONDAYS[0] - WEEK) or ["no rule broken"]:
        print("  check:", sentence)

    print("\n2. The model")
    last = reg.history()[-1]
    print(f"  champion is version {version}, {last['action']} on {last['time'][:10]} by {last['who']}: {last['why']}")

    print("\n3. What moved (PSI)")
    log = read_log(str(LOG))
    numbers, detail = signals(seen, model, now, served=log[log["as_of"] == now - WEEK])
    print(detail.round(3).to_string())
    print(f"  chance to last week {numbers['psi_chance']:.3f}, names kept on the list {numbers['names_kept']:.0f}")
    for sentence in ringing(numbers, state["limits"]) or ["nothing outside its limits"]:
        print("  alarms:", sentence)

    print("\n4. The newest week with closed labels")
    done = closed(log, now)
    week = add_labels(done[done["as_of"] == done["as_of"].max()], seen)
    train = pd.read_parquet(RUN / "train_rows.parquet")
    print(f"  snapshot of {week['as_of'].iloc[0].date()}, log loss:"
          f" as logged {log_loss(week['label'], week['p']):.4f}, baseline {log_loss(week['label'], baseline(train, week)):.4f}")
    for v in range(1, len(state["moves"]) + 2):
        p = predict(joblib.load(reg.path(v)), week)
        print(f"  version {v} on the same rows: {log_loss(week['label'], p):.4f}")
    seen.to_parquet(RUN / "seen.parquet")
    print("\nThe data as you see it today is in run/seen.parquet. Look for yourself, then decide.")


def decide(decision, causes, note):
    state = load_state()
    orders = load_orders(WORKBOOK)
    now, seen, plan = current(state, orders)
    i = state["next"]
    if decision == "last_week" and not any(d["customers"] for d in state["decisions"]):
        raise SystemExit("there is no earlier list to send again")

    if "wrong_model" in causes:                     # an alias moves back at once
        if state["moves"] and not state["rolled_back"]:
            registry(now).undo("champion", "you", note)
            state["rolled_back"] = True
            print("The champion was moved back.")
        else:
            print("There is no newer model to roll back.")

    version, model = champion()
    rows = snapshot(seen, now)
    p = predict(model, rows)
    log_predictions(rows, p, version, str(LOG))
    rows.to_parquet(RUN / "rows" / f"{now.date()}.parquet")

    customers, origin = [], i
    if decision == "send":
        customers = call_list(rows, p)
    elif decision == "baseline":
        customers = call_list(rows, baseline(pd.read_parquet(RUN / "train_rows.parquet"), rows))
    elif decision == "last_week":
        earlier = [d for d in state["decisions"] if d["customers"]][-1]
        customers, origin = earlier["customers"], earlier["origin"]

    for cause in set(causes) & set(DATA_FAULTS):    # data is repaired after today's list
        real = any(e["cause"] == cause and e["first_list"] <= i for e in plan) and cause not in state["repaired"]
        if real:
            state["repaired"].append(cause)
        print(f"The data team looked for '{cause}':", "found, repaired before next Monday." if real else "not there.")
    state["decisions"].append({"list": i, "decision": decision, "causes": sorted(set(causes)), "note": note,
                               "version": version, "customers": customers, "origin": origin})
    state["next"] = i + 1
    save_state(state)
    print(f"Decision for {now.date()} saved. It cannot be changed.")


def with_labels(rows, orders):
    table = add_labels(rows, orders)[["customer", *FEATURES, "label"]]
    return table.astype(float).sort_values("customer").reset_index(drop=True)


def training(leave_out, rebuild):
    """Which of the ten live weeks may a retrain use? Compares them with the clean data only in `score`."""
    state = load_state()
    if state["next"] < len(MONDAYS):
        raise SystemExit("decide all ten Mondays first")
    wrong = set(leave_out + rebuild) - {str(m.date()) for m in MONDAYS}
    if wrong or set(leave_out) & set(rebuild):
        raise SystemExit("give live Mondays only, and each date once")
    seen = data_as_seen(load_orders(WORKBOOK), open_seal(SEALED, state["seal"]), state["repaired"], LAST_LABEL_CLOSED)
    (RUN / "training").mkdir(exist_ok=True)
    for old in (RUN / "training").glob("*.parquet"):
        old.unlink()
    for day in (str(m.date()) for m in MONDAYS):
        if day not in leave_out:
            rows = snapshot(seen, pd.Timestamp(day)) if day in rebuild else pd.read_parquet(RUN / "rows" / f"{day}.parquet")
            with_labels(rows, seen).to_parquet(RUN / "training" / f"{day}.parquet")
    print("Rows for a retrain are in run/training/. Next: python code/project_bad_month/replay.py score")


def judge_decisions(decisions, plan):
    """Pure bookkeeping: how many lists late each fault was named, and how many alarms were false."""
    first = {e["cause"]: e["first_list"] for e in plan if e["cause"] in CAUSES}
    late, false_alarms = {}, 0
    for d in decisions:
        active = {c for c, start in first.items() if start <= d["list"] and c not in late}
        for cause in d["causes"]:
            if cause in active:
                late[cause] = d["list"] - first[cause]
            else:
                false_alarms += 1
        if d["decision"] != "send" and not d["causes"] and not active:
            false_alarms += 1
    return {cause: late.get(cause) for cause in first}, false_alarms


def wrong_calls(decision, plan, orders, train):
    """How many customers on the list would not be there with clean data and an honest model."""
    if not decision["customers"]:
        return 0
    now, version = MONDAYS[decision["list"]], decision["version"]
    rows = snapshot(orders, now)
    if decision["decision"] == "baseline":
        clean = call_list(rows, baseline(train, rows))
    else:
        bad = version > 1 and any(e["cause"] == "wrong_model" for e in plan)
        clean = call_list(rows, predict(joblib.load(registry().path(1 if bad else version)), rows))
    return len(set(decision["customers"]) - set(clean))


def note_is_complete(cause):
    path = NOTES / f"{cause}.md"
    return path.exists() and "fill in" not in path.read_text().lower()


def score():
    state = load_state()
    if state["next"] < len(MONDAYS) or not (RUN / "training").exists():
        raise SystemExit("decide all ten Mondays and run `training` first")
    plan = open_seal(SEALED, state["seal"])
    orders = load_orders(WORKBOOK)
    train = pd.read_parquet(RUN / "train_rows.parquet")

    print("The sealed plan:")
    for event in plan:
        print(f"  {event['cause']:<15} from {event['start']}, first list {MONDAYS[event['first_list']].date()}")
    late, false_alarms = judge_decisions(state["decisions"], plan)

    print("\nThe lists:")
    calls = {}
    for d in state["decisions"]:
        calls[d["list"]] = calls[d["origin"]] if d["decision"] == "last_week" else wrong_calls(d, plan, orders, train)
        print(f"  {MONDAYS[d['list']].date()}  {d['decision']:<10} {','.join(d['causes']) or '-':<24} wrong names: {calls[d['list']]}")
    print(f"  wrong names in total: {sum(calls.values())}, lists not sent: {sum(not d['customers'] for d in state['decisions'])}")

    broken, lost = [], []
    seen = data_as_seen(orders, plan, state["repaired"], LAST_LABEL_CLOSED)
    for day in MONDAYS:
        path, clean = RUN / "training" / f"{day.date()}.parquet", with_labels(snapshot(orders, day), orders)
        served = with_labels(pd.read_parquet(RUN / "rows" / f"{day.date()}.parquet"), seen)
        if path.exists() and not same(pd.read_parquet(path), clean):
            broken.append(str(day.date()))
        if not path.exists() and same(served, clean):
            lost.append(str(day.date()))
    print(f"\nTraining weeks: broken {broken or 'none'}, clean but left out {lost or 'none'}")

    missing = [cause for cause in late if not note_is_complete(cause)]
    lines = [("every fault named by its second list", all(v is not None and v <= 1 for v in late.values()), late),
             (f"at most {MAX_FALSE_ALARMS} false alarms", false_alarms <= MAX_FALSE_ALARMS, false_alarms),
             ("no broken week in training", not broken, broken),
             ("a complete incident note for each fault", not missing, {"missing": missing})]
    print("\nPass mark:")
    for name, passed, detail in lines:
        print(f"  {'pass' if passed else 'FAIL'}  {name}: {detail}")


def same(a, b):
    return a.shape == b.shape and np.allclose(a.to_numpy(float), b.to_numpy(float), atol=1e-6, equal_nan=True)


def main():
    parser = argparse.ArgumentParser(description="Project 4: replay the bad month")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("quiet")
    commands.add_parser("start").add_argument("--seed", type=int, help="leave it out, so that you cannot know the faults")
    commands.add_parser("monday")
    p = commands.add_parser("decide")
    p.add_argument("decision", choices=DECISIONS)
    p.add_argument("--cause", nargs="*", default=[], choices=CAUSES)
    p.add_argument("--note", required=True)
    p = commands.add_parser("training")
    p.add_argument("--leave-out", nargs="*", default=[])
    p.add_argument("--rebuild", nargs="*", default=[])
    commands.add_parser("score")
    args = parser.parse_args()
    if args.command == "start":
        start(args.seed)
    elif args.command == "decide":
        decide(args.decision, args.cause, args.note)
    elif args.command == "training":
        training(args.leave_out, args.rebuild)
    else:
        {"quiet": quiet, "monday": monday, "score": score}[args.command]()


if __name__ == "__main__":
    main()
