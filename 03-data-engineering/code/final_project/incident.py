"""Final project, section 11: an incident to find and repair.

STUDENTS: close this file and use the commands. The lower half holds the answers.
A text search over code/ shows them too, so search only in incident/shop/.

    python code/final_project/incident.py calm
    python code/final_project/incident.py plant --seed 1
    python code/final_project/incident.py resend --first DAY --last DAY
    python code/final_project/incident.py score --help

Tried on 24 December 2026: each fault with five start days and three seeds. Each
was seen on its first day by a rule that reads only the pipeline's results, and
each repair, one day at a time, gave the fingerprint of the calm run.
"""
import argparse
import json
import random
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

import project                         # also makes the labs in code/ importable
from checks import check
from dag_lab import run_dag
from shop_pipeline import DEPS, load_source, make_tasks, write_json

SOURCES = ("customers", "customer_changes", "orders", "order_items", "events")


# ---------- the source system ----------

def write_events(work, events):
    """The log is in order of arrival. sorted() keeps the order of equal times."""
    with open(work / "source" / "events.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e) + "\n"
                     for e in sorted(events, key=lambda e: e["arrival_time"]))


def resend(shop, first, last):
    """The sender delivers these days again: orders, their lines, and scans that arrived."""
    wanted = set(project.days(first, last))
    with tempfile.TemporaryDirectory() as folder:
        project.make(Path(folder))
        good = load_source(Path(folder))
    ids = [o["order_id"] for o in good["orders"] if o["ordered_on"] in wanted]
    with closing(sqlite3.connect(shop / "source" / "shop.db")) as db, db:
        for table in ("orders", "order_items"):
            rows = [r for r in good[table] if r["order_id"] in set(ids)]
            db.executemany(f"DELETE FROM {table} WHERE order_id = ?", [(i,) for i in ids])
            if rows:
                slots = ", ".join(f":{c}" for c in rows[0])
                db.executemany(f"INSERT INTO {table} VALUES ({slots})", rows)
    now = load_source(shop)["events"]
    write_events(shop, [e for e in now if e["arrival_time"][:10] not in wanted]
                 + [e for e in good["events"] if e["arrival_time"][:10] in wanted])


# ---------- the nights ----------

def run_nights(work):
    """Run every day once, as project.py does, and call check() after each one."""
    done, alarms = set(), []
    tasks = make_tasks(work, load_source(work), done, lambda point, day: None)
    for day in project.days(project.FIRST, project.LAST):
        status = run_dag(tasks, DEPS, day, done)
        write_json(work / "derived" / "done.json", sorted(done))
        if set(status.values()) != {"ok"}:
            raise SystemExit(f"{day} {status}: the pipeline itself fails, repair it first")
        alarms += [(day, text) for text in check(day, work)]
    return alarms


def show(alarms):
    for day, text in alarms:
        print(f"  {day}  {text}")
    print(f"{len(alarms)} alarms from checks.py")


def calm(folder):
    """All days without a fault. Keep the fingerprint, throw the shop away."""
    work = folder / "calm"
    project.make(work)
    alarms = run_nights(work)
    write_json(folder / "calm.json", {"fingerprint": project.fingerprint(work)})
    shutil.rmtree(work)
    show(alarms)
    if len(alarms) > 2:
        print("More than two on calm days. Nobody will read them: change the rules now.")


def plant(folder, seed):
    """A new shop with one fault of three days. Every task ends green."""
    if not (folder / "calm.json").exists():
        raise SystemExit("run `calm` first")
    shop, game, tries = folder / "shop", folder / "game.json", []
    if game.exists():                  # the same seed again, for the review: keep the tries
        old = json.loads(game.read_text(encoding="utf-8"))
        tries = old["tries"] if old["seed"] == seed else []
    project.make(shop)
    change_source(shop, seed)
    alarms = run_nights(shop)
    write_json(game, {"seed": seed, "tries": tries})
    print(f"All {len(list(project.days(project.FIRST, project.LAST)))} nights are green.")
    show(alarms)
    print(f"The shop is in {shop}")


def score(folder, answer):
    """Compare an answer with the truth, and the shop with the calm run."""
    game = json.loads((folder / "game.json").read_text(encoding="utf-8"))
    truth = the_answer(game["seed"])
    if truth["rows"] != "changed":
        answer = {**answer, "column": None}
    parts = {"what": ("source", "rows", "column"), "first day": ("first",),
             "last day": ("last",)}
    result = {name: all(answer[k] == truth[k] for k in keys) for name, keys in parts.items()}
    wanted = json.loads((folder / "calm.json").read_text(encoding="utf-8"))["fingerprint"]
    result["repaired"] = project.fingerprint(folder / "shop") == wanted
    game["tries"].append({**answer, **result})
    write_json(folder / "game.json", game)
    for name, right in result.items():
        print(f"{name:10} {'right' if right else 'not right'}")
    print(f"This was try {len(game['tries'])}. Write that number in the report.")
    return all(result.values())


def a_day(text):
    """Check a date such as 2026-01-31. argparse uses this name in its error message."""
    return date.fromisoformat(text).isoformat()


def main():
    p = argparse.ArgumentParser(description="An incident to find and repair (section 11).")
    p.add_argument("--work", type=Path, default=project.HERE / "incident")
    sub = p.add_subparsers(dest="step", required=True)
    sub.add_parser("calm", help="all days without a fault; counts your alarms")
    planted = sub.add_parser("plant", help="a new shop with a fault; replaces the last one")
    planted.add_argument("--seed", type=int, required=True)
    again = sub.add_parser("resend", help="the sender delivers these days again")
    scored = sub.add_parser("score", help="compare your answer with the truth")
    scored.add_argument("--source", choices=SOURCES, required=True,
                        help="where in the source the fault is")
    scored.add_argument("--rows", choices=("changed", "missing", "extra"), required=True)
    scored.add_argument("--column", help="only for changed rows: which column")
    scored.add_argument("--cause", required=True, help="one sentence, for the person who marks")
    for parser in (again, scored):
        parser.add_argument("--first", required=True, type=a_day,
                            help="for scans the day of arrival, for the rest the day of the order")
        parser.add_argument("--last", required=True, type=a_day)
    marker = sub.add_parser("answer", help="only for the person who marks: prints the answer")
    marker.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    if a.step == "calm":
        calm(a.work)
    elif a.step == "plant":
        plant(a.work, a.seed)
    elif a.step == "resend":
        resend(a.work / "shop", a.first, a.last)
        print(f"The source now holds a new delivery of {a.first} to {a.last}. "
              "The pipeline has not read it yet.")
    elif a.step == "score":
        keys = ("source", "rows", "column", "first", "last", "cause")
        sys.exit(0 if score(a.work, {k: getattr(a, k) for k in keys}) else 1)
    else:
        print(json.dumps(the_answer(a.seed), indent=1))


# =====================================================================
#
#   STOP. The answers start here.
#   Read on only if you mark the work, or have finished your review.
#
# =====================================================================


























FAULTS = {
    "clock": {
        "source": "events", "rows": "changed", "column": "event_time",
        "cause": "The clock of some phones is one hour slow, so event_time is too early.",
        "evidence": "The gap between event_time and arrival_time is an hour longer for many "
                    "scans. Some parcels are packed before 08:00. Many more scans are late.",
        "wrong": "fct_scans by hour, the board, and the late list. Orders and money are right."},
    "lost": {
        "source": "events", "rows": "missing", "column": None,
        "cause": "Shipped scans that arrive after a certain hour are missing.",
        "evidence": "Parcels are packed, and later delivered, but never shipped. On the bad "
                    "days no shipped scan arrives after that hour.",
        "wrong": "Shipped scans in fct_scans and on the board. The number of delivered "
                 "parcels, orders and money are right."},
    "twice": {
        "source": "events", "rows": "extra", "column": None,
        "cause": "Some delivered scans are sent again with a new event_id.",
        "evidence": "Some orders have two delivered scans with the same event_time. The "
                    "duplicate check looks only at event_id.",
        "wrong": "Delivered parcels per hour, in the warehouse and on the board alike. "
                 "Orders, money and the rows for the model are right."},
    "pounds": {
        "source": "order_items", "rows": "changed", "column": "unit_price_pence",
        "cause": "For some orders the price is in pounds and not in pence.",
        "evidence": "Some orders are worth less than the cheapest plant. The control total "
                    "agrees, because it reads the same wrong source.",
        "wrong": "value_pence in fct_orders and order_rows.json, so also money by city. "
                 "All scans and both parcel counts are right."},
}


def draw(seed):
    """Fault, first day (12 January to 10 February), and how strong it is (0 to 1)."""
    rng = random.Random(seed)
    first = date(2026, 1, 12) + timedelta(days=rng.randrange(30))
    return rng.choice(sorted(FAULTS)), first, rng.random()


def the_answer(seed):
    name, first, _ = draw(seed)
    return {**FAULTS[name], "first": first.isoformat(),
            "last": (first + timedelta(days=2)).isoformat()}


def moved(stamp, **change):
    form = "%Y-%m-%dT%H:%M:%SZ"
    return (datetime.strptime(stamp, form) + timedelta(**change)).strftime(form)


def change_source(shop, seed):
    """Plant the fault: 30% to 50% of the rows, or the scans after 14:00 to 16:00."""
    name, first, strength = draw(seed)
    share, hour = 0.3 + 0.2 * strength, 14 + int(3 * strength)
    bad_days = {(first + timedelta(days=n)).isoformat() for n in range(3)}
    rng = random.Random(seed + 1)
    if name == "pounds":
        with closing(sqlite3.connect(shop / "source" / "shop.db")) as db, db:
            ids = [i for i, day in db.execute("SELECT order_id, ordered_on FROM orders")
                   if day in bad_days and rng.random() < share]
            db.executemany("UPDATE order_items SET unit_price_pence = "
                           "CAST(ROUND(unit_price_pence / 100.0) AS INTEGER) "
                           "WHERE order_id = ?", [(i,) for i in ids])
        return
    events, extra = [], []
    for e in load_source(shop)["events"]:
        if e["arrival_time"][:10] in bad_days:
            if name == "clock" and rng.random() < share:
                e = {**e, "event_time": moved(e["event_time"], hours=-1)}
            elif name == "lost" and e["kind"] == "shipped" and int(e["arrival_time"][11:13]) >= hour:
                continue
            elif name == "twice" and e["kind"] == "delivered" and rng.random() < share:
                later = moved(e["arrival_time"], seconds=rng.randrange(20, 300))
                end_of_day = e["arrival_time"][:10] + "T23:59:59Z"
                extra.append({**e, "event_id": 900000 + len(extra),
                              "arrival_time": min(later, end_of_day)})
        events.append(e)
    write_events(shop, events + extra)


if __name__ == "__main__":
    main()
