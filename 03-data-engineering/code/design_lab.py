"""Lab for lesson 3.35: facts and sums for a data design. Run from start to end on 24 December 2026; the lesson quotes no results.

Looks at a source before anybody designs on it, and compares ways to load it.
All sales profiles are invented. Needs only Python and shop_data.py.

    python code/design_lab.py               facts, options, choice hidden
    python code/design_lab.py --answer      the same, with the choice for each case
"""
import argparse

from shop_data import TINY, load_sqlite, make_dirty, make_shop


# ---------- 1. Facts about a source ----------
def source_facts(db, table, key):
    """Rows, different keys, repeated keys, share of NULL per column, newest value of time columns.

    `key` is one column name or a list. Rows with NULL in the key are counted apart.
    Names of tables and columns go into the SQL as text, so pass only names that you typed.
    """
    keys = [key] if isinstance(key, str) else list(key)
    columns = [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
    if not columns:
        raise ValueError(f"no table {table}")
    missing = [k for k in keys if k not in columns]
    if missing:
        raise ValueError(f"{table} has no column {missing}")
    names = ", ".join(keys)
    filled = " AND ".join(f"{k} IS NOT NULL" for k in keys)
    groups = f"SELECT count(*) AS n FROM {table} WHERE {filled} GROUP BY {names}"

    rows = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    with_key = db.execute(f"SELECT count(*) FROM {table} WHERE {filled}").fetchone()[0]
    different, repeated = db.execute(
        f"SELECT count(*), coalesce(sum(n > 1), 0) FROM ({groups})").fetchone()
    nulls = {c: db.execute(f"SELECT count(*) FROM {table} WHERE {c} IS NULL").fetchone()[0]
             / rows if rows else 0.0 for c in columns}
    newest = {c: db.execute(f"SELECT max({c}) FROM {table}").fetchone()[0]
              for c in columns if c.endswith(("_on", "_at"))}
    return {"rows": rows, "different_keys": different, "repeated_keys": repeated,
            "rows_without_key": rows - with_key, "null_share": nulls, "newest": newest}


# ---------- 2. Age and missed sales. Hours are numbers: 14.5 is 14:30 ----------
def last_load(decision, loads, takes=0.0):
    """The moment at which the newest usable load read the source. Below 0 means yesterday.

    A load that starts at 14:00 and takes 0.75 hours cannot help anybody at 14:30.
    """
    if not loads:
        raise ValueError("no loads")
    moments = [hour + day for hour in loads for day in (0, -24)]
    done = [moment for moment in moments if moment + takes <= decision]
    if not done:
        raise ValueError("no load of today or yesterday has finished")
    return max(done)


def age_at(decision, loads, takes=0.0):
    """Hours between the moment of the last finished load and the decision."""
    return decision - last_load(decision, loads, takes)


def sales_missed(profile, loaded, decision):
    """Sales between two moments. `profile` holds the sales per hour for each of 24 hours."""
    if len(profile) != 24:
        raise ValueError("a profile needs 24 numbers")
    if loaded > decision:
        raise ValueError("the load is later than the decision")
    total, now = 0.0, loaded
    while now < decision:
        hour = int(now // 1)                              # rounds down, also below 0
        end = min(hour + 1, decision)
        total += (end - now) * profile[hour % 24]
        now = end
    return total


def worst_case(profile, decisions, option):
    """The largest age and the largest number of missed sales over all decisions of a day."""
    ages, missed = [], []
    for decision in decisions:
        if "every" in option:                             # repeats all day: take its worst moment
            loaded = decision - option["every"] - option.get("takes", 0.0)
        else:
            loaded = last_load(decision, option["loads"], option.get("takes", 0.0))
        ages.append(decision - loaded)
        missed.append(sales_missed(profile, loaded, decision))
    return max(ages), max(missed)


def options_table(profile, decision, options):
    """One row per option: name, worst age in hours, worst missed sales.

    `decision` is one hour, or a list of hours for a decision that repeats.
    """
    decisions = [decision] if isinstance(decision, (int, float)) else list(decision)
    rows = []
    for option in options:
        age, missed = worst_case(profile, decisions, option)
        rows.append({"name": option["name"], "age": age, "missed": missed})
    return rows


def choose(rows, accepted):
    """The first option that misses no more than the reader accepts. Order them cheapest first."""
    return next((row["name"] for row in rows if row["missed"] <= accepted + 1e-9), None)


def switch_point(accepted, loaded, decision):
    """Sales per hour above which a load at `loaded` misses more than the reader accepts."""
    if decision <= loaded:
        raise ValueError("the decision must be later than the load")
    return accepted / (decision - loaded)


# ---------- 3. Does the time saved pay for it? ----------
def plants_to_pay(build, upkeep, time_saved, margin, years=1):
    """Lost sales the project must prevent in a year, so that it is paid back after `years`."""
    return max(0.0, (build / years + upkeep - time_saved) / margin)


# ---------- 4. The cases of the lesson ----------
def day(*parts):
    """day((8, 18, 4)) is 4 sales an hour from 08:00 to 18:00, and nothing else."""
    profile = [0] * 24
    for first, last, rate in parts:
        for hour in range(first, last):
            profile[hour] = rate
    return profile


STEADY = day((8, 18, 4))
PROFILES = {
    "steady": STEADY,
    "morning peak": day((8, 11, 10), (11, 18, 1)),
    "sale day": day((8, 12, 4), (12, 18, 24)),
}
OPTIONS = [                                               # cheapest to run comes first
    {"name": "nightly", "loads": [2]},
    {"name": "nightly and 14:00", "loads": [2, 14]},
    {"name": "count every 10 minutes", "every": 10 / 60},
    {"name": "stream", "every": 1 / 60},
]
DECISIONS = {
    "once a day, at 14:30": [14.5],
    "every 15 minutes, 08:15 to 18:00": [8.25 + i / 4 for i in range(40)],
}
ACCEPTED = 5


def close(a, b):
    return abs(a - b) < 1e-9


def check_hand_sums():
    """Every sum of the lesson. Stops the script if one is wrong."""
    assert 40 - 25 + 10 - 3 == 22 and 40 - 25 == 15
    assert close(age_at(14.5, [2]), 12.5)
    assert close(sales_missed(STEADY, 2, 14.5), 26)
    assert close(sales_missed(STEADY, 14, 14.5), 2)
    assert close(age_at(14.5, [2, 14], takes=0.75), 12.5)      # a slow load is no load
    assert close(age_at(1, [2]), 23)                           # yesterday's load
    assert close(sales_missed(STEADY, 14 - 24, 1), 16)         # over midnight: 14:00 to 18:00
    assert close(switch_point(5, 14, 14.5), 10)
    assert close(switch_point(5, 2, 8), 5 / 6)
    assert close(switch_point(5, 0, 10 / 60), 30)
    rows = options_table(STEADY, 14.5, OPTIONS)
    assert close(rows[2]["missed"], 4 / 6) and close(rows[3]["missed"], 4 / 60)
    assert close(sales_missed(PROFILES["sale day"], 14, 14.5), 12)
    assert close(sales_missed(PROFILES["sale day"], 14 + 20 / 60, 14.5), 4)
    # Exercise 1
    assert close(age_at(14.5, [2, 11]), 3.5) and close(sales_missed(STEADY, 11, 14.5), 14)
    # Does it pay?
    assert round(40 / 60 * 20 * 250) == 3333
    assert round(plants_to_pay(4000, 2400, 40 / 60 * 20 * 250, 5)) == 613
    assert plants_to_pay(0, 100, 200, 5) == 0
    assert round(4000 / (40 / 60 * 20 * 250 - 2400 + 250 * 5), 1) == 1.8    # one lost sale a day
    # Facts about the six orders
    db = load_sqlite(TINY)
    facts = source_facts(db, "orders", "order_id")
    assert (facts["rows"], facts["different_keys"], facts["repeated_keys"]) == (6, 6, 0)
    assert close(facts["null_share"]["customer_id"], 1 / 6)
    assert facts["newest"] == {"ordered_on": "2026-01-12"}
    items = source_facts(db, "order_items", "order_id")
    assert (items["rows"], items["different_keys"], items["repeated_keys"]) == (8, 6, 2)
    assert source_facts(db, "order_items", ["order_id", "line_no"])["repeated_keys"] == 0
    assert source_facts(db, "orders", "customer_id")["rows_without_key"] == 1


def show_facts(db, table, key):
    facts = source_facts(db, table, key)
    print(f"\n{table}, key {key}")
    for name in ("rows", "different_keys", "repeated_keys", "rows_without_key"):
        print(f"  {name:17} {facts[name]}")
    nulls = {c: f"{share:.1%}" for c, share in facts["null_share"].items() if share}
    print(f"  {'NULL':17} {nulls or 'none'}")
    print(f"  {'newest':17} {facts['newest'] or 'no time column'}")


def main():
    parser = argparse.ArgumentParser(description="Facts and options for a data design.")
    parser.add_argument("--answer", action="store_true", help="show the choice for each case")
    args = parser.parse_args()
    check_hand_sums()

    print("PART 1. Look at the source")
    dirty, _ = make_dirty(make_shop())
    db = load_sqlite(dirty)
    show_facts(db, "orders", "order_id")
    show_facts(db, "order_items", ["order_id", "line_no"])
    show_facts(db, "customers", "customer_id")
    show_facts(db, "products", "product_id")

    print(f"\nPART 2. Options. The buyer accepts {ACCEPTED} missed sales")
    for decision_name, decisions in DECISIONS.items():
        for profile_name, profile in PROFILES.items():
            rows = options_table(profile, decisions, OPTIONS)
            print(f"\n{profile_name}; decision {decision_name}")
            for row in rows:
                print(f"  {row['name']:24} worst age {row['age']:6.2f} h   missed {row['missed']:6.2f}")
            if args.answer:
                print(f"  first that is good enough: {choose(rows, ACCEPTED)}")
    if not args.answer:
        print("\nWrite down your six choices, then run again with --answer.")


if __name__ == "__main__":
    main()
