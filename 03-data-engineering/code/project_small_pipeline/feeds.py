"""Project 2 (lesson 3.17): two weeks of orders and payments, with six planted problems. Run on 24 December 2026.

check.py uses this file. Your pipeline must not import it, because it also knows the
right answers. All data is invented. You do not need to read it before you are finished.
"""
import sys
from collections import defaultdict
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the lab files live one folder up

import shop_api  # noqa: E402
from fetch_lab import write_drop  # noqa: E402
from shop_data import make_shop  # noqa: E402

DAYS = [f"2026-06-{n:02d}" for n in range(1, 15)]
TYPED = [("LEEDS ", "Leeds"), (" leeds", "Leeds"), ("Lodnon", "unknown")]   # on day 4
CITY_DAY, CUT_DAY, SENT_AGAIN = DAYS[3], DAYS[5], DAYS[8]


def next_day(day):
    return (date.fromisoformat(day) + timedelta(days=1)).isoformat()


# ---------- 1. The two weeks ----------
def make_month(seed=7):
    """Everything that the shop and the payments system know about 1 to 14 June 2026.

    orders: order_id -> day, status, city (the right one), value in pence, city as typed
    documents: what the API sends. payments: day -> rows of that day's file.
    """
    shop = make_shop(n_customers=400, n_orders=15000, seed=seed)
    shop["orders"] = [o for o in shop["orders"] if o["ordered_on"] in DAYS]
    paid = [o for o in shop["orders"] if o["status"] == "paid"]
    amounts = defaultdict(list)
    for payment in shop["payments"]:
        amounts[payment["order_id"]].append(payment["amount_pence"])
    value = defaultdict(int)
    for item in shop["order_items"]:
        value[item["order_id"]] += item["qty"] * item["unit_price_pence"]

    # One order of day 9 is always paid in part. Counted twice, its payment would cover everything.
    part_paid = next(o for o in paid if o["ordered_on"] == SENT_AGAIN)
    part_paid["status"] = "unpaid"
    for n, order in enumerate(o for o in shop["orders"] if o["status"] == "unpaid"):
        if order is part_paid or n % 2:
            amounts[order["order_id"]] = [value[order["order_id"]] * 6 // 10]

    # Two orders of day 2 keep the status 'paid'. One was paid in two equal halves, which DISTINCT
    # or a wrong key would melt into one. The other was paid only in part: the status is not the money.
    halves = next(o for o in paid if o["ordered_on"] == DAYS[1] and value[o["order_id"]] % 2 == 0)
    short = next(o for o in paid if o["ordered_on"] == DAYS[1] and o is not halves)
    amounts[halves["order_id"]] = [value[halves["order_id"]] // 2] * 2
    amounts[short["order_id"]] = [value[short["order_id"]] * 6 // 10]

    documents = shop_api.order_documents(shop)
    true_city = {d["order_id"]: d["customer"]["city"] if d["customer"] else "unknown" for d in documents}
    typed = {}
    known = [d for d in documents
             if d["ordered_on"] == CITY_DAY and d["status"] == "paid" and d["customer"]]
    for document, (text, right) in zip(known, TYPED):
        document["customer"]["city"] = typed[document["order_id"]] = text
        true_city[document["order_id"]] = right

    payments, number = {day: [] for day in DAYS}, 0
    for order in shop["orders"]:
        for amount in amounts[order["order_id"]]:
            number += 1
            payments[order["ordered_on"]].append({
                "payment_id": number, "order_id": order["order_id"],
                "amount_pence": amount, "paid_on": order["ordered_on"]})
    orders = {o["order_id"]: {"day": o["ordered_on"], "status": o["status"],
                              "city": true_city[o["order_id"]], "value": value[o["order_id"]],
                              "typed": typed.get(o["order_id"])} for o in shop["orders"]}
    return {"documents": documents, "payments": payments, "orders": orders,
            "part_paid": part_paid["order_id"]}


# ---------- 2. How the data arrives ----------
@contextmanager
def serve_month(month, on_first_call=None):
    """The shop's API, 20 orders per page. on_first_call runs once, before the first answer."""
    waiting = [on_first_call] if on_first_call else []
    answer = shop_api.one_page

    def one_page(*arguments):
        if waiting:
            waiting.pop()()
        return answer(*arguments)

    with patch.object(shop_api, "one_page", one_page):
        with shop_api.serve(month["documents"], page_size=20) as base_url:
            yield base_url


def drop_payments(month, folder, morning):
    """Put into the folder what the payments system sends on this morning."""
    day = (date.fromisoformat(morning) - timedelta(days=1)).isoformat()
    folder = Path(folder)
    path = folder / f"payments-{day}.csv"
    write_drop(path, month["payments"][day])
    if day == CUT_DAY:                                      # the manifest still promises all rows
        lines = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(lines[:len(lines) // 2]))
    if day == next_day(CUT_DAY):                            # one morning later: the whole file
        write_drop(folder / f"payments-{CUT_DAY}.csv", month["payments"][CUT_DAY])
    if day == next_day(SENT_AGAIN):                         # yesterday's rows under today's name
        write_drop(folder / f"payments-{day}-b.csv", month["payments"][SENT_AGAIN])


# ---------- 3. The right answers ----------
def expected(month, last_good_day, statuses=("paid",)):
    """The right results up to this day, worked out from the shop and not by a pipeline.

    Returns sales {(day, city): (orders, pence)}, unpaid {order_id: pence}, review {order_id: city as typed}.
    """
    sales, unpaid, review, received = defaultdict(lambda: (0, 0)), {}, {}, defaultdict(int)
    for day, rows in month["payments"].items():
        for row in rows:
            if day <= last_good_day:
                received[row["order_id"]] += row["amount_pence"]
    for order_id, order in month["orders"].items():
        if order["day"] > last_good_day:
            continue
        if order["status"] in statuses:
            n, pence = sales[order["day"], order["city"]]
            sales[order["day"], order["city"]] = n + 1, pence + order["value"]
        if order["status"] != "cancelled" and received[order_id] < order["value"]:
            unpaid[order_id] = order["value"] - received[order_id]
        if order["typed"] and order["city"] == "unknown":
            review[order_id] = order["typed"]
    return dict(sales), unpaid, review
