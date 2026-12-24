"""Lesson 3.40: promises, blast radius and a game of finding faults. Run on 24 December 2026 with Python 3.13; the lesson quotes no results.

The orders, faults and incidents are invented. Needs only Python.

    python code/incident_lab.py promise
    python code/incident_lab.py reach
    python code/incident_lab.py play --seed 1
    python code/incident_lab.py play --seed 1 --look rows
    python code/incident_lab.py play --seed 1 --answer pounds --since 2026-01-10
    python code/incident_lab.py year
"""
import argparse
import json
import random
import tempfile
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

# Each table, and the tables that read it. Lesson 3.41 uses the same six.
LINEAGE = {
    "orders": ["clean_orders"],
    "clean_orders": ["daily_sales", "customer_ltv"],
    "daily_sales": ["finance_page"],
    "customer_ltv": ["marketing_list"],
    "finance_page": [],
    "marketing_list": [],
}
NIGHTLY = [f"2026-01-{day:02}" for day in range(5, 14)]     # each build holds data up to the day before
RUNS = {
    "orders": NIGHTLY, "clean_orders": NIGHTLY, "daily_sales": NIGHTLY, "finance_page": NIGHTLY,
    "customer_ltv": ["2026-01-04", "2026-01-11"],            # Sundays
    "marketing_list": ["2026-01-05", "2026-01-12"],          # Mondays
}


# ---------- 1. Promises ----------
def slo_report(days):
    """Share of days on time and share of days right. A day is {"on_time": bool, "right": bool}."""
    return {promise: sum(day[promise] for day in days) / len(days) for promise in ("on_time", "right")}


def budget(target, days):
    """How many bad days a promise leaves."""
    return (1 - target) * days


def chain(p, n):
    """The chance that n steps are all good, if they fail independently."""
    return p ** n


# ---------- 2. How far does it reach? ----------
def blast_radius(lineage, table):
    """The table and everything after it, nearest first."""
    found = [table]
    for name in found:                                       # the list grows while we walk it
        found += [reader for reader in lineage[name] if reader not in found]
    return found


def built_after(lineage, runs, table, first_bad_day):
    """For each table, the builds that can hold the fault. A build holds data up to the day before.

    A later table is touched only from the first touched build of a table that it reads.
    """
    touched = {table: [day for day in runs[table] if day > first_bad_day]}
    for name in blast_radius(lineage, table)[1:]:
        starts = [days[0] for source, days in touched.items() if days and name in lineage[source]]
        touched[name] = [day for day in runs[name] if starts and day >= min(starts)]
    return {name: days for name, days in touched.items() if days}


# ---------- 3. The game ----------
FAULTS = {
    "late": "the shop's export comes one day late",
    "lost": "clean_orders loses the orders of one city",
    "pounds": "the shop sends prices in pounds",
    "repeats": "a join in daily_sales repeats orders that have two payments",
}
LOOKS = ["freshness", "rows", "totals", "lineage", "changes"]
MINUTES_PER_LOOK = 5
CITIES = ["London", "Leeds", "York"]


def play(seed):
    """Two weeks of small tables with one fault. The fault starts on case["since"]."""
    rng = random.Random(seed)
    fault = rng.choice(list(FAULTS))
    days = [(date(2026, 1, 5) + timedelta(days=n)).isoformat() for n in range(14)]
    start = rng.randrange(4, 11)
    since, lost_city = days[start], rng.choice(CITIES)

    table = {name: {} for name in ("arrival", "orders", "clean_orders", "daily_sales", "provider")}
    for n, day in enumerate(days):
        broken = n >= start
        orders = [{"city": city, "pence": 100 * rng.randrange(5, 60), "payments": 1}
                  for city in CITIES + rng.choices(CITIES, k=rng.randrange(5, 12))]
        for order in rng.sample(orders, 2):                  # every day has two orders with two payments
            order["payments"] = 2
        table["provider"][day] = (len(orders), sum(o["pence"] for o in orders))
        table["arrival"][day] = 2 if broken and fault == "late" else 1
        if n + table["arrival"][day] > len(days):            # not here yet on the morning we look
            orders = []
        if broken and fault == "pounds":
            orders = [{**o, "pence": o["pence"] // 100} for o in orders]
        clean = [o for o in orders if not (broken and fault == "lost" and o["city"] == lost_city)]
        sales = [o for o in clean for _ in range(o["payments"] if broken and fault == "repeats" else 1)]
        for name, rows in [("orders", orders), ("clean_orders", clean), ("daily_sales", sales)]:
            table[name][day] = (len(rows), sum(o["pence"] for o in rows))

    # Three harmless releases. Our own faults are in the list too. A sender's change is not.
    changes = [(rng.choice(days[1:]), text) for text in (
        "customer_ltv: a new comment in the header", "clean_orders: columns in another order",
        "daily_sales: a faster server")]
    if fault == "lost":
        changes.append((since, "clean_orders: a new list of cities we deliver to"))
    if fault == "repeats":
        changes.append((since, "daily_sales: now shows the payment method"))
    return {"seed": seed, "fault": fault, "since": since, "days": days,
            "table": table, "changes": sorted(changes)}


def look(case, what):
    """The lines that one look shows. It never names the fault."""
    table, steps = case["table"], ["orders", "clean_orders", "daily_sales"]
    if what == "freshness":
        return ["data day     days until it arrived"] + [
            f"{day}   {n if table['orders'][day][0] else 'not here yet'}"
            for day, n in table["arrival"].items()]
    if what in ("rows", "totals"):
        part = 0 if what == "rows" else 1
        head = "paid orders" if what == "rows" else "paid pence"
        columns = steps + ["provider"]
        lines = [f"{head:12}" + "".join(f"{name:>14}" for name in columns)]
        return lines + [f"{day:12}" + "".join(f"{table[name][day][part]:>14}" for name in columns)
                        for day in case["days"]]
    if what == "lineage":
        return [f"{name} -> {', '.join(after) or 'people'}" for name, after in LINEAGE.items()]
    return [f"{day}  {text}" for day, text in case["changes"]]


def first_difference(case, left, right, part):
    """First day on which two steps disagree about rows (part 0) or pence (part 1)."""
    table = case["table"]
    return next((d for d in case["days"] if table[left][d][part] != table[right][d][part]), None)


def solve(case):
    """The answer from the looks alone. It proves that each game can be won."""
    late = next((d for d, n in case["table"]["arrival"].items() if n > 1), None)
    if late:
        return "late", late
    for fault, left, right, part in [("lost", "orders", "clean_orders", 0),
                                     ("repeats", "clean_orders", "daily_sales", 0),
                                     ("pounds", "provider", "orders", 1)]:
        day = first_difference(case, left, right, part)
        if day:
            return fault, day


# ---------- 4. A year of incidents ----------
def _year():
    """24 invented incidents: (cause, hours a reader had a wrong or missing table)."""
    return ([("late source", 3)] * 9 + [("wrong password", 2)] * 8
            + [("our own release", 20)] * 4 + [("sender changed something", 40)] * 3)


def group_incidents(log):
    """[(cause, incidents, hours)], most hours first."""
    hours = defaultdict(list)
    for cause, lost in log:
        hours[cause].append(lost)
    return sorted(((cause, len(h), sum(h)) for cause, h in hours.items()), key=lambda row: -row[2])


# ---------- Checks of the hand sums ----------
def check():
    days = [{"on_time": n >= 6, "right": n >= 1} for n in range(90)]
    report = slo_report(days)
    assert round(report["on_time"], 3) == 0.933 and round(report["right"], 3) == 0.989
    assert round(budget(0.95, 90), 6) == 4.5 and round(budget(0.99, 90), 6) == 0.9
    assert round(budget(0.97, 60), 6) == 1.8
    assert round(chain(0.99, 3), 3) == 0.970 and round(chain(0.99, 10), 3) == 0.904
    assert round(chain(0.98, 5), 3) == 0.904 and round(chain(0.995, 10), 3) == 0.951

    after = blast_radius(LINEAGE, "clean_orders")
    assert after == ["clean_orders", "daily_sales", "customer_ltv", "finance_page", "marketing_list"]
    touched = built_after(LINEAGE, RUNS, "clean_orders", "2026-01-07")
    assert touched["daily_sales"][0] == "2026-01-08" and len(touched["daily_sales"]) == 6
    assert touched["customer_ltv"] == ["2026-01-11"] and touched["marketing_list"] == ["2026-01-12"]
    # Sunday's table ends with the 10th, so Monday's list, which reads only that one, is clean too.
    assert list(built_after(LINEAGE, RUNS, "clean_orders", "2026-01-11")) == [
        "clean_orders", "daily_sales", "finance_page"]

    for seed in range(200):
        case = play(seed)
        assert solve(case) == (case["fault"], case["since"]), seed
    assert [row[1:] for row in group_incidents(_year())] == [(3, 120), (4, 80), (9, 27), (8, 16)]


# ---------- Commands ----------
def show_promise():
    print("One quarter of 90 days, example: 6 days late, 1 day wrong")
    for promise, share in slo_report([{"on_time": n >= 6, "right": n >= 1} for n in range(90)]).items():
        print(f"  {promise}: {share:.1%}")
    for target in (0.95, 0.99, 0.999):
        print(f"  a promise of {target:.1%} leaves {budget(target, 90):.2f} bad days")
    for steps in (1, 3, 10):
        print(f"  {steps} steps at 99% each: {chain(0.99, steps):.1%}")


def show_reach(table, first_bad_day):
    touched = built_after(LINEAGE, RUNS, table, first_bad_day)
    for name, days in touched.items():
        print(f"{name:15} {len(days)} builds touched, the first on {days[0]}, the last on {days[-1]}")


def show_play(args):
    case = play(args.seed)
    clock = Path(tempfile.gettempdir()) / f"incident_lab_{args.seed}.json"
    looks = json.loads(clock.read_text()) if clock.exists() and not args.restart else []
    if args.look:
        looks.append(args.look)
        print("\n".join(look(case, args.look)))
    elif args.answer:
        right = [args.answer == case["fault"], args.since == case["since"]]
        print("fault:", "right" if right[0] else "wrong", "| first day:", "right" if right[1] else "wrong")
        if not all(right):
            print("Look again. The clock goes on.")
    else:
        print("It is Monday 19 January 2026. Finance writes: 'The page looks wrong. Can we trust it?'")
        print("All tasks are green. One of these happened:")
        for name, text in FAULTS.items():
            print(f"  {name:9}{text}")
        print("Look with --look " + "|".join(LOOKS))
        print("Answer with --answer FAULT --since YYYY-MM-DD. Start again with --restart")
    clock.write_text(json.dumps(looks))
    print(f"\nclock: {MINUTES_PER_LOOK * len(looks)} minutes. Looks so far: {', '.join(looks) or 'none'}")


def show_year():
    rows = group_incidents(_year())
    total = sum(hours for _, _, hours in rows)
    for cause, count, hours in rows:
        print(f"{cause:26}{count:>3} incidents {hours:>4} hours {hours / total:>5.0%}")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("promise")
    reach = commands.add_parser("reach")
    reach.add_argument("--table", default="clean_orders", choices=list(LINEAGE))
    reach.add_argument("--since", default="2026-01-07", type=lambda text: date.fromisoformat(text).isoformat())
    game = commands.add_parser("play")
    game.add_argument("--seed", type=int, required=True)
    game.add_argument("--look", choices=LOOKS)
    game.add_argument("--answer", choices=list(FAULTS))
    game.add_argument("--since")
    game.add_argument("--restart", action="store_true")
    commands.add_parser("year")
    args = parser.parse_args()
    if args.command == "play" and args.answer and not args.since:
        parser.error("--answer needs --since YYYY-MM-DD")

    check()
    if args.command == "promise":
        show_promise()
    elif args.command == "reach":
        show_reach(args.table, args.since)
    elif args.command == "play":
        show_play(args)
    else:
        show_year()


if __name__ == "__main__":
    main()
