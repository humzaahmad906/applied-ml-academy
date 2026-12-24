"""Lesson 3.24: data checks and contracts. Run at full size on 23 December 2026; the lesson quotes no results.

split_rows is the row check that projects import. The lab plants one fault at a
time in the daily batches of a shop and counts what the checks notice.
Needs only Python and shop_data.py.

    python code/quality_lab.py hand
    python code/quality_lab.py lab
"""
import copy
import random
import sys
from collections import Counter, defaultdict
from statistics import median

# Column: (Python type, may it be missing?)
CONTRACT = {
    "orders": {"order_id": (int, False), "customer_id": (int, True),
               "ordered_on": (str, False), "status": (str, False)},
    "order_items": {"order_id": (int, False), "line_no": (int, False),
                    "product_id": (int, False), "qty": (int, False),
                    "unit_price_pence": (int, False)},
}


# ---------- 1. Checks on one row ----------
def split_rows(rows, rules):
    """Return good rows, bad rows with `failed_rules`, and the failures per rule.

    A rule that cannot be answered, such as None > 0, counts as failed. A missing
    column raises KeyError, because then the whole table is wrong and not one row.
    """
    good, bad, failures = [], [], dict.fromkeys(rules, 0)
    for row in rows:
        failed = []
        for name, rule in rules.items():
            try:
                passed = rule(row)
            except TypeError:
                passed = False
            if not passed:
                failed.append(name)
                failures[name] += 1
        if failed:
            bad.append({**row, "failed_rules": failed})
        else:
            good.append(row)
    return good, bad, failures


def hold_orders(orders, items, order_rules, item_rules):
    """Hold an order with all its lines if any part of it is bad."""
    _, bad_orders, _ = split_rows(orders, order_rules)
    _, bad_items, _ = split_rows(items, item_rules)
    held = {row["order_id"] for row in bad_orders + bad_items}
    return ([o for o in orders if o["order_id"] not in held],
            [i for i in items if i["order_id"] not in held], held)


# ---------- 2. Checks on a whole table ----------
def check_columns(rows, columns):
    """Compare rows with a contract. Returns problems as text."""
    seen = {name for row in rows for name in row}
    problems = [f"{c} is gone" for c in columns if c not in seen]
    problems += [f"{c} is new" for c in sorted(seen - set(columns))]
    for name, (kind, optional) in columns.items():
        values = [row.get(name) for row in rows] if name in seen else []
        if not optional and any(v is None for v in values):
            problems.append(f"{name} has missing values")
        if any(v is not None and not isinstance(v, kind) for v in values):
            problems.append(f"{name} is not always {kind.__name__}")
    return problems


def repeated_keys(rows, *key):
    counts = Counter(tuple(row[c] for c in key) for row in rows)
    return [k for k, n in counts.items() if n > 1]


def band(history, k=5, floor=1):
    """The usual range: median plus or minus k times the median distance from it."""
    middle = median(history)
    distance = max(median(abs(x - middle) for x in history), floor)
    return middle - k * distance, middle + k * distance


def breaking_changes(old, new):
    """What in a new contract can break a reader of the old one."""
    problems = []
    for name, (kind, optional) in old.items():
        if name not in new:
            problems.append(f"{name} was removed or renamed")
        elif new[name][0] is not kind:
            problems.append(f"{name} changed type")
        elif new[name][1] and not optional:
            problems.append(f"{name} may now be missing")
    return problems


# ---------- 3. All checks on one daily batch ----------
def missing_share(orders):
    return sum(o["customer_id"] is None for o in orders) / len(orders)


def check_batch(batch, day, list_price, history, k=5, max_held=0.05):
    """Return findings as {check: action}. `history` holds earlier clean (orders, share) pairs."""
    orders, items = batch["orders"], batch["order_items"]
    if not orders or not items:
        return {"empty": "stop"}
    for table, columns in CONTRACT.items():
        # A price in pounds may arrive as a float, so a changed type stops the batch too.
        if any(not p.endswith("is new") for p in check_columns(batch[table], columns)):
            return {"columns": "stop"}

    findings = {}
    if max(o["ordered_on"] for o in orders) != day:
        findings["freshness"] = "stop"
    if repeated_keys(orders, "order_id") or repeated_keys(items, "order_id", "line_no"):
        findings["repeated keys"] = "stop"

    order_ids, with_items = {o["order_id"] for o in orders}, {i["order_id"] for i in items}
    order_rules = {
        "known_status": lambda o: o["status"] in {"paid", "unpaid", "cancelled"},
        "has_items": lambda o: o["order_id"] in with_items,
    }
    item_rules = {
        "qty_positive": lambda i: i["qty"] > 0,
        "order_exists": lambda i: i["order_id"] in order_ids,
        "price_near_list": lambda i: 0.5 <= i["unit_price_pence"] / list_price.get(i["product_id"]) <= 2,
    }
    _, _, held = hold_orders(orders, items, order_rules, item_rules)
    if held:
        too_many = len(held) / len(order_ids | with_items) > max_held
        findings["row rules"] = "stop" if too_many else "hold"

    low, high = band([n for n, _ in history], k)
    if not low <= len(orders) <= high:
        findings["volume"] = "warn"
    low, high = band([share for _, share in history], k, floor=0.01)
    if not low <= missing_share(orders) <= high:
        findings["missing customers"] = "warn"
    return findings


# ---------- 4. Faults to plant. Each changes a private copy ----------
def in_pounds(items):
    for item in items:
        item["unit_price_pence"] = round(item["unit_price_pence"] / 100)


def pounds_everywhere(batch, before, rng):
    in_pounds(batch["order_items"])


def pounds_in_one(batch, before, rng):
    in_pounds([rng.choice(batch["order_items"])])


def negative_quantity(batch, before, rng):
    rng.choice(batch["order_items"])["qty"] *= -1


def one_order_lost(batch, before, rng):
    batch["orders"].remove(rng.choice(batch["orders"]))


def sent_twice(batch, before, rng):
    batch["orders"] += batch["orders"]
    batch["order_items"] += batch["order_items"]


def old_file(batch, before, rng):
    batch.update(copy.deepcopy(before))


def renamed_column(batch, before, rng):
    for order in batch["orders"]:
        order["customer"] = order.pop("customer_id")


def customers_lost(batch, before, rng):
    for order in batch["orders"]:
        if rng.random() < 0.4:
            order["customer_id"] = None


def keep_share(batch, rng, share):
    batch["orders"] = [o for o in batch["orders"] if rng.random() < share]
    kept = {o["order_id"] for o in batch["orders"]}
    batch["order_items"] = [i for i in batch["order_items"] if i["order_id"] in kept]


def half_lost(batch, before, rng):
    keep_share(batch, rng, 0.5)


def tenth_lost(batch, before, rng):
    keep_share(batch, rng, 0.9)


FAULTS = [pounds_everywhere, pounds_in_one, negative_quantity, one_order_lost, sent_twice,
          old_file, renamed_column, customers_lost, half_lost, tenth_lost]


# ---------- 5. The lab ----------
def daily_batches(shop):
    day_of = {o["order_id"]: o["ordered_on"] for o in shop["orders"]}
    batches = defaultdict(lambda: {"orders": [], "order_items": []})
    for table in ["orders", "order_items"]:
        for row in shop[table]:
            wanted = {c: row[c] for c in CONTRACT[table]}
            batches[day_of[row["order_id"]]][table].append(wanted)
    return dict(sorted(batches.items()))


def lab(window=28):
    from shop_data import make_shop

    shop = make_shop(n_orders=36_500)                     # about 100 orders a day
    list_price = {p["product_id"]: p["price_pence"] for p in shop["products"]}
    batches = daily_batches(shop)
    days = list(batches)
    numbers = [(len(b["orders"]), missing_share(b["orders"])) for b in batches.values()]

    def check(n, batch, k):
        return check_batch(batch, days[n], list_price, numbers[n - window:n], k)

    early, late = range(window, 181), range(181, len(days))

    def false_alarms(part, k):
        return Counter(name for n in part for name in check(n, batches[days[n]], k))

    options = [3, 4, 5, 6, 8, 10]
    for k in options:
        print(f"early days, k = {k}: false alarms", dict(false_alarms(early, k)))
    k = next((k for k in options if sum(false_alarms(early, k).values()) <= len(early) / 100),
             options[-1])
    print(f"\nchosen k = {k}. Late days: {len(late)}, false alarms", dict(false_alarms(late, k)))

    print(f"\n{'fault':20}{'row count only':>16}{'all checks':>12}   which checks rang")
    for fault in FAULTS:
        rng, rang, caught, by_count = random.Random(7), Counter(), 0, 0
        for n in late:
            batch = copy.deepcopy(batches[days[n]])
            fault(batch, batches[days[n - 1]], rng)
            # Only a check that is silent on the clean batch of the same day counts.
            new = check(n, batch, k).keys() - check(n, batches[days[n]], k).keys()
            rang.update(new)
            caught += bool(new)
            low, high = band([rows for rows, _ in numbers[n - window:n]], k)
            by_count += (low <= numbers[n][0] <= high) and not low <= len(batch["orders"]) <= high
        print(f"{fault.__name__:20}{by_count / len(late):>16.0%}{caught / len(late):>12.0%}  ",
              dict(rang))


# ---------- 6. The hand examples ----------
def hand():
    from shop_data import TINY

    print("usual range for a Monday:", band([96, 98, 100, 102, 104]))
    print("with a broken Monday in the history:", band([96, 98, 100, 102, 104, 10]))

    items = [dict(i) for i in TINY["order_items"] if i["order_id"] in (100, 101)]
    orders = [o for o in TINY["orders"] if o["order_id"] in (100, 101)]
    items[1]["qty"] = -1
    rules = {"qty_positive": lambda i: i["qty"] > 0}
    good, bad, failures = split_rows(items, rules)
    print("set aside:", bad, failures)

    def total(rows):
        return sum(i["qty"] * i["unit_price_pence"] for i in rows)

    print("total without the bad line:", total(good))
    kept_orders, kept_items, held = hold_orders(orders, items, {}, rules)
    print("total with the whole order held:", total(kept_items), "held orders:", held)

    new = {**CONTRACT["orders"], "status": (int, False), "coupon": (str, True)}
    del new["customer_id"]
    print("breaking changes:", breaking_changes(CONTRACT["orders"], new))


if __name__ == "__main__":
    commands = {"hand": hand, "lab": lab}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("usage: python quality_lab.py " + "|".join(commands))
    commands[sys.argv[1]]()
