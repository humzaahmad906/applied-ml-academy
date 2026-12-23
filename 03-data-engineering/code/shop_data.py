"""Data for Mossgate Plants, the invented shop of course 3. Tested on small inputs only.

TINY is the hand-sized shop. make_shop builds a larger correct one, make_dirty
plants faults in a copy, and make_events makes delivery scans.

Money is integer pence. Timestamps are UTC text such as 2026-01-05T09:30:00Z.
"""
import copy
import csv
import random
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path


def _table(columns, *rows):
    names = columns.split()
    return [dict(zip(names, row, strict=True)) for row in rows]


TINY = {
    "customers": _table(
        "customer_id name city",
        (1, "Ada", "London"),
        (2, "Ben", "Leeds"),
        (3, "Chloe", "London"),
        (4, "Dev", None),
    ),
    "products": _table(
        "product_id name category price_pence",
        (10, "Fern", "indoor", 1200),
        (11, "Cactus", "indoor", 800),
        (12, "Rose", "outdoor", 1500),
        (13, "Pot", "supplies", 500),
    ),
    "orders": _table(
        "order_id customer_id ordered_on status",
        (100, 1, "2026-01-05", "paid"),
        (101, 1, "2026-01-07", "paid"),
        (102, 2, "2026-01-07", "paid"),
        (103, 3, "2026-01-09", "cancelled"),
        (104, 1, "2026-01-12", "paid"),
        (105, None, "2026-01-12", "paid"),
    ),
    "order_items": _table(
        "order_id line_no product_id qty unit_price_pence",
        (100, 1, 10, 2, 1200),
        (100, 2, 13, 1, 500),
        (101, 1, 11, 1, 800),
        (102, 1, 12, 1, 1500),
        (102, 2, 13, 2, 500),
        (103, 1, 10, 1, 1200),
        (104, 1, 12, 2, 1500),
        (105, 1, 11, 3, 800),
    ),
    "payments": _table(
        "payment_id order_id amount_pence",
        (1, 100, 2000),
        (2, 100, 900),
        (3, 101, 800),
        (4, 102, 2500),
        (5, 104, 3000),
        (6, 105, 2400),
    ),
}

# Used only when a table has no rows to take the column names from.
COLUMNS = {
    "customers": "customer_id name city email created_at updated_at",
    "products": "product_id name category price_pence",
    "orders": "order_id customer_id ordered_on status ordered_at updated_at",
    "order_items": "order_id line_no product_id qty unit_price_pence",
    "payments": "payment_id order_id amount_pence paid_at",
    "customer_changes": "change_id customer_id city changed_on",
}

CITIES = ["London", "Leeds", "Bristol", "Glasgow", "Cardiff", "York"]
CITY_WEIGHTS = [30, 20, 16, 14, 12, 8]
FIRST_NAMES = ["Ada", "Ben", "Chloe", "Dev", "Ella", "Femi", "Grace", "Hugo",
               "Isla", "Jon", "Kira", "Liam", "Mina", "Noor", "Omar", "Priya"]
LAST_NAMES = ["Ash", "Brook", "Clay", "Dale", "Elm", "Field", "Green", "Hill",
              "Ivy", "Lake", "Marsh", "Oak", "Reed", "Stone", "Thorn", "Wood"]
CATALOGUE = {
    "indoor": ["Fern", "Cactus", "Monstera", "Orchid", "Ficus", "Aloe",
               "Peace lily", "Palm", "Begonia", "Calathea"],
    "outdoor": ["Rose", "Lavender", "Hydrangea", "Holly", "Clematis",
                "Magnolia", "Camellia", "Jasmine", "Heather", "Hebe"],
    "supplies": ["Pot", "Compost", "Trowel", "Watering can", "Plant food",
                 "Gloves", "Mister", "Saucer", "Labels", "Twine"],
}
YEAR_START = datetime(2026, 1, 1)
YEAR_SECONDS = 365 * 24 * 60 * 60


def _stamp(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(stamp):
    return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")


def _pick(rng, items, share):
    """A random share of the items, at least one when there are any."""
    count = min(len(items), max(1, round(len(items) * share)))
    return rng.sample(items, count)


# ---------- 1. The correct shop ----------
def _make_customers(rng, n):
    rows = []
    for customer_id in range(1, n + 1):
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        created = YEAR_START - timedelta(seconds=rng.randrange(86400, 2 * YEAR_SECONDS))
        rows.append({
            "customer_id": customer_id,
            "name": f"{first} {last}",
            "city": rng.choices(CITIES, CITY_WEIGHTS)[0],
            "email": f"{first}.{last}.{customer_id}@example.com".lower(),
            "created_at": _stamp(created),
            "updated_at": _stamp(created),
        })
    return rows


def _make_changes(rng, customers):
    """Moves between cities. customers.city stays the city on 1 January 2026."""
    moves = []
    for customer in _pick(rng, customers, 0.15):
        city = customer["city"]
        days = sorted(rng.sample(range(1, 365), rng.choice([1, 1, 1, 2])))
        for day in days:
            city = rng.choice([c for c in CITIES if c != city])
            moved_on = (YEAR_START + timedelta(days=day)).date().isoformat()
            moves.append((moved_on, customer["customer_id"], city))
    return [{"change_id": i, "customer_id": customer_id, "city": city, "changed_on": day}
            for i, (day, customer_id, city) in enumerate(sorted(moves), start=1)]


def _make_products(rng):
    """Products with the price at the end of the year, and the price history behind it."""
    products, prices, trends = [], {}, {}
    names = [(name, category) for category in CATALOGUE for name in CATALOGUE[category]]
    for product_id, (name, category) in enumerate(names, start=10):
        low, high = (3, 20) if category == "supplies" else (8, 45)
        start_price = 100 * rng.randrange(low, high) - rng.choice([0, 1, 5, 50])
        prices[product_id] = [("0001-01-01", start_price)]
        products.append({"product_id": product_id, "name": name,
                         "category": category, "price_pence": start_price})
        trends[product_id] = rng.uniform(-0.9, 0.9)      # sales fall or grow over the year
    for product in _pick(rng, products, 0.3):
        day = (YEAR_START + timedelta(days=rng.randrange(60, 330))).date().isoformat()
        new_price = round(product["price_pence"] * rng.choice([0.9, 1.05, 1.1, 1.2]))
        prices[product["product_id"]].append((day, new_price))
        product["price_pence"] = new_price
    return products, prices, trends


def _price_on(history, day):
    return [price for start, price in history if start <= day][-1]


def make_shop(n_customers=500, n_orders=5000, seed=7):
    """A correct shop for 2026. Status is paid, unpaid or cancelled.

    Every paid order has payments that add up to its items. Other orders have none.
    products.price_pence is the price at the end of the year.
    """
    rng = random.Random(seed)
    customers = _make_customers(rng, n_customers)
    products, prices, trends = _make_products(rng)
    product_ids = list(trends)

    buyers = [c["customer_id"] for c in customers]
    # A few customers never order, and some order far more often than others.
    weights = [0 if rng.random() < 0.05 else rng.expovariate(1) for _ in buyers]
    if not any(weights):
        weights = [1] * len(buyers)

    orders, items, payments = [], [], []
    seconds = sorted(rng.randrange(YEAR_SECONDS) for _ in range(n_orders))
    for order_id, second in enumerate(seconds, start=1):
        ordered = YEAR_START + timedelta(seconds=second)
        day = ordered.date().isoformat()
        status = rng.choices(["paid", "unpaid", "cancelled"], [92, 3, 5])[0]
        guest = rng.random() < 0.05
        updated = ordered + timedelta(minutes=rng.randrange(1, 2880))

        year_part = second / YEAR_SECONDS - 0.5          # from -0.5 to 0.5
        demand = [1 + trends[p] * 2 * year_part for p in product_ids]
        chosen = []
        for product_id in rng.choices(product_ids, demand, k=rng.choice([1, 1, 2, 2, 3, 4])):
            if product_id not in chosen:
                chosen.append(product_id)
        total = 0
        for line_no, product_id in enumerate(chosen, start=1):
            qty = rng.choices([1, 2, 3], [70, 20, 10])[0]
            price = _price_on(prices[product_id], day)
            total += qty * price
            items.append({"order_id": order_id, "line_no": line_no, "product_id": product_id,
                          "qty": qty, "unit_price_pence": price})

        orders.append({
            "order_id": order_id,
            "customer_id": None if guest else rng.choices(buyers, weights)[0],
            "ordered_on": day, "status": status,
            "ordered_at": _stamp(ordered), "updated_at": _stamp(updated),
        })
        if status == "paid":
            first = rng.randrange(1, total) if rng.random() < 0.1 else total
            for amount in [first, total - first]:
                if amount:
                    payments.append({"payment_id": len(payments) + 1, "order_id": order_id,
                                     "amount_pence": amount, "paid_at": _stamp(updated)})

    return {"customers": customers, "products": products, "orders": orders,
            "order_items": items, "payments": payments,
            "customer_changes": _make_changes(rng, customers)}


# ---------- 2. The same shop with planted faults ----------
def make_dirty(shop, seed=7):
    """Return a dirty copy of a make_shop result, and a record of every planted fault."""
    rng = random.Random(seed)
    dirty = copy.deepcopy(shop)
    orders, items = dirty["orders"], dirty["order_items"]

    # Day-first dates. ordered_at stays correct, so there is evidence for the repair.
    bad_dates = _pick(rng, orders, 0.02)
    for order in bad_dates:
        year, month, day = order["ordered_on"].split("-")
        order["ordered_on"] = f"{day}/{month}/{year}"
    bad_date_ids = sorted(o["order_id"] for o in bad_dates)

    # Prices in pounds.
    bad_prices = _pick(rng, items, 0.02)
    for item in bad_prices:
        item["unit_price_pence"] = item["unit_price_pence"] / 100
    bad_price_keys = sorted((i["order_id"], i["line_no"]) for i in bad_prices)

    # Repeated orders: every second one is an older version, the others are exact copies.
    usable = [o for o in orders
              if o["order_id"] not in set(bad_date_ids) and o["status"] != "unpaid"]
    repeated = _pick(rng, usable, 0.02)
    for i, order in enumerate(repeated):
        extra = dict(order)
        if i % 2:
            extra.update(status="unpaid", updated_at=order["ordered_at"])
        orders.insert(rng.randrange(len(orders) + 1), extra)

    # Items whose order does not exist.
    next_id = max((o["order_id"] for o in orders), default=0) + 1
    orphans = []
    for i, item in enumerate(_pick(rng, shop["order_items"], 0.005)):
        orphans.append({**item, "order_id": next_id + i, "line_no": 1})
    for orphan in orphans:
        items.insert(rng.randrange(len(items) + 1), orphan)

    # City spellings, then missing cities, on different customers.
    touched = _pick(rng, dirty["customers"], 0.13)
    n_missing = max(1, len(touched) // 4)
    spellings = {}
    for i, customer in enumerate(touched[n_missing:]):
        city = customer["city"]
        customer["city"] = [city.upper() + " ", city.lower(), " " + city][i % 3]
        spellings[customer["city"]] = city
    for customer in touched[:n_missing]:
        customer["city"] = None

    return dirty, {
        "duplicate_order_ids": sorted(o["order_id"] for o in repeated),
        "orphan_item_keys": sorted((o["order_id"], o["line_no"]) for o in orphans),
        "bad_price_keys": bad_price_keys,
        "city_spellings": spellings,
        "missing_city_ids": sorted(c["customer_id"] for c in touched[:n_missing]),
        "bad_date_ids": bad_date_ids,
    }


# ---------- 3. Delivery scans ----------
def make_events(shop, seed=7):
    """Three scans for each paid order of a make_shop result, in order of arrival."""
    rng = random.Random(seed)
    scans = []
    for order in shop["orders"]:
        if order["status"] != "paid":
            continue
        packed_on = date.fromisoformat(order["ordered_on"]) + timedelta(days=1)
        delivered_on = packed_on + timedelta(days=rng.choice([1, 1, 2, 3]))
        for kind, day, start, end in [("packed", packed_on, 8, 12),
                                      ("shipped", packed_on, 13, 17),
                                      ("delivered", delivered_on, 9, 19)]:
            moment = datetime(day.year, day.month, day.day, start)
            moment += timedelta(seconds=rng.randrange((end - start) * 3600))
            scans.append((moment, order["order_id"], kind))
    scans.sort()

    events = []
    for event_id, (moment, order_id, kind) in enumerate(scans, start=1):
        luck = rng.random()
        if luck < 0.01:
            delay = rng.randrange(2 * 3600, 10 * 3600)   # a phone was offline
        elif luck < 0.15:
            delay = rng.randrange(5 * 60, 60 * 60)
        else:
            delay = rng.randrange(1, 20)
        arrival = moment + timedelta(seconds=delay)
        event = {"event_id": event_id, "order_id": order_id, "kind": kind,
                 "event_time": _stamp(moment), "arrival_time": _stamp(arrival), "value": 1}
        events.append(event)
        if rng.random() < 0.01:                          # sent twice
            again = arrival + timedelta(seconds=rng.randrange(1, 1800))
            events.append({**event, "arrival_time": _stamp(again)})
    return sorted(events, key=lambda e: (e["arrival_time"], e["event_id"]))


# ---------- 4. Loading and saving ----------
def _sql_type(column):
    whole = column.endswith(("_id", "_pence")) or column in ("qty", "line_no", "value")
    return "INTEGER" if whole else "TEXT"


def load_sqlite(shop, path=":memory:"):
    """Create and fill one table per key. No keys or checks, so dirty data loads too.

    Fails if the file already holds these tables.
    """
    db = sqlite3.connect(path)
    for table, rows in shop.items():
        columns = list(rows[0]) if rows else COLUMNS[table].split()
        declared = ", ".join(f"{c} {_sql_type(c)}" for c in columns)
        db.execute(f"CREATE TABLE {table} ({declared})")
        slots = ", ".join(f":{c}" for c in columns)
        db.executemany(f"INSERT INTO {table} VALUES ({slots})", rows)
    db.commit()
    return db


def write_csv(shop, folder):
    """Write one CSV file per table and return the paths. None becomes an empty field."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for table, rows in shop.items():
        path = folder / f"{table}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, list(rows[0]) if rows else COLUMNS[table].split())
            writer.writeheader()
            writer.writerows(rows)
        paths.append(str(path))
    return paths


if __name__ == "__main__":
    for table, rows in make_shop().items():
        print(table, len(rows))
