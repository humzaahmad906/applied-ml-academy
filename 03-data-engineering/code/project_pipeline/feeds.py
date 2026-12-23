"""Fourteen daily exports of the plant shop, with planted trouble.

Used by check.py. pipeline.py never imports this file, because it also knows the right answers.
"""
import random
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the lab files live one folder up

from shop_data import CITIES, make_shop, write_csv  # noqa: E402

DAYS = [(date(2026, 3, 2) + timedelta(days=i)).isoformat() for i in range(14)]
MISSING, TWICE, BAD_ROW, RENAMED, IN_POUNDS = (DAYS[n - 1] for n in (4, 6, 8, 9, 11))
ITEM_COLUMNS = ["order_id", "line_no", "product_id", "qty", "unit_price_pence"]


def first(rows):
    for row in rows:
        return row
    raise ValueError("too few orders to plant all the trouble: use more, for example --orders 20000")


def make_batches(n_orders=20000, seed=7):
    """Return (start, batches, held_id).

    start: customers and products as they are before day 1.
    batches: day -> tables, as a careful sender would have sent them.
    held_id: the one order whose item has quantity 0, so it can never be loaded.
    """
    rng = random.Random(seed)
    shop = make_shop(n_orders=n_orders, seed=seed)
    cities = {c["customer_id"]: c["city"] for c in shop["customers"]}
    for change in shop["customer_changes"]:
        if change["changed_on"] < DAYS[0]:
            cities[change["customer_id"]] = change["city"]
    start = {"customers": [{"customer_id": i, "city": city} for i, city in cities.items()],
             "products": [{"product_id": p["product_id"], "name": p["name"], "price_pence": p["price_pence"]}
                          for p in shop["products"]]}

    lines = defaultdict(list)
    for item in shop["order_items"]:
        lines[item["order_id"]].append({c: item[c] for c in ITEM_COLUMNS})
    by_day = defaultdict(list)
    for o in shop["orders"]:
        if DAYS[0] <= o["ordered_on"] <= DAYS[-1]:
            by_day[o["ordered_on"]].append({
                "order_id": o["order_id"], "customer_id": o["customer_id"], "ordered_on": o["ordered_on"],
                "status": "cancelled" if o["status"] == "cancelled" else "paid", "updated_at": o["ordered_at"]})

    batches = {day: {"orders": [], "order_items": [], "customer_changes": []} for day in DAYS}

    def send(day, order):
        batches[day]["orders"].append(order)
        batches[day]["order_items"] += [dict(line) for line in lines[order["order_id"]]]

    def cancel(day, order):
        send(day, {**order, "status": "cancelled", "updated_at": f"{day}T12:00:00Z"})

    held = first(by_day[BAD_ROW])
    lines[held["order_id"]][0]["qty"] = 0
    first_paid = first(o for o in by_day[MISSING] if o["status"] == "paid")
    for n, day in enumerate(DAYS):
        for order in by_day[day]:
            if order is held:
                send(day, order)
            elif order is first_paid:                       # sent in the missing export, cancelled later
                send(day, order)
                cancel(TWICE, order)
            elif day == DAYS[1] and order is by_day[day][-1]:
                send(MISSING, order)                        # an old order inside the missing export
            elif n < 11 and rng.random() < 0.05:
                send(DAYS[n + rng.randrange(1, 4)], order)  # late
            else:
                send(day, order)
                if n < 11 and order["status"] == "paid" and rng.random() < 0.03:
                    cancel(DAYS[n + rng.randrange(1, 4)], order)

    movers = {c["customer_id"] for c in shop["customer_changes"]}
    for change in shop["customer_changes"]:
        if DAYS[0] <= change["changed_on"] <= DAYS[-1]:
            batches[change["changed_on"]]["customer_changes"].append(change)
    mover = first(o["customer_id"] for day in DAYS[6:] for o in by_day[day]
                  if o["customer_id"] and o["customer_id"] not in movers and o["status"] == "paid" and o is not held)
    batches[MISSING]["customer_changes"].append({
        "change_id": 900001, "customer_id": mover, "changed_on": MISSING,
        "city": next(c for c in CITIES if c != cities[mover])})
    return start, batches, held["order_id"]


def deliver(batches, inbox):
    """Write the exports as they arrive: inbox/<day>/<delivery>/<table>.csv, with the planted trouble."""
    for day, batch in batches.items():
        if day == MISSING:
            continue
        items = batch["order_items"]
        if day == RENAMED:
            items = [{("price_pence" if c == "unit_price_pence" else c): v for c, v in i.items()} for i in items]
        if day == IN_POUNDS:
            items = [{**i, "unit_price_pence": i["unit_price_pence"] / 100} for i in items]
        write_csv({**batch, "order_items": items}, Path(inbox) / day / "1")
        if day == TWICE:
            write_csv(batch, Path(inbox) / day / "2")


def repair(batches, inbox):
    """The sender delivers the missing day, and sends the day in pounds again."""
    write_csv(batches[MISSING], Path(inbox) / MISSING / "1")
    write_csv(batches[IN_POUNDS], Path(inbox) / IN_POUNDS / "2")


def expected(start, batches, held_id, skip=()):
    """The right report, worked out in another way: {(day, city): (paid orders, pence)}."""
    newest, value, moves = {}, {}, []
    for day, batch in batches.items():
        if day in skip:
            continue
        moves += [(c["changed_on"], c["change_id"], c["customer_id"], c["city"]) for c in batch["customer_changes"]]
        for order in batch["orders"]:
            old = newest.get(order["order_id"])
            if order["order_id"] != held_id and (old is None or order["updated_at"] > old["updated_at"]):
                newest[order["order_id"]] = order
        for order_id in {o["order_id"] for o in batch["orders"]}:
            value[order_id] = sum(i["qty"] * i["unit_price_pence"] for i in batch["order_items"]
                                  if i["order_id"] == order_id)
    result = defaultdict(lambda: (0, 0))
    city, moves = {c["customer_id"]: c["city"] for c in start["customers"]}, sorted(moves)
    for day in DAYS:
        while moves and moves[0][0] <= day:
            _, _, customer_id, new_city = moves.pop(0)
            city[customer_id] = new_city
        for order_id, order in newest.items():
            if order["ordered_on"] == day and order["status"] == "paid":
                where = "guest" if order["customer_id"] is None else city[order["customer_id"]]
                n, pence = result[day, where]
                result[day, where] = n + 1, pence + value[order_id]
    return dict(result)
