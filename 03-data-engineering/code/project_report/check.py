"""Not run yet on the full shop, tested on small inputs only. Plant faults, run report.py, and score it against the truth.

python check.py            # seed 7, for building
python check.py --seed 21  # a seed you have not used, for the final score
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                        # the lab files live one folder up

import report  # noqa: E402
from shop_data import make_dirty, make_shop, write_csv  # noqa: E402


def fingerprint(path):
    """All rows of all tables as one text. Two databases with the same content give the same text."""
    db = sqlite3.connect(path)
    text = "\n".join(db.iterdump())
    db.close()
    return text


def one_liners(folder):
    """The baseline: drop repeats, drop holes, merge, add up."""
    read = {t: pd.read_csv(Path(folder) / f"{t}.csv") for t in ("orders", "order_items")}
    orders = read["orders"].drop_duplicates().dropna()
    joined = orders.merge(read["order_items"], on="order_id")
    paid = joined[joined["status"] == "paid"]
    return round((paid["qty"] * paid["unit_price_pence"]).sum())


def score(shop, exported_ids, answers, db):
    """For each kind of fault: planted, now right, set aside with a reason, missed."""
    orders = {r[0]: r[1:] for r in db.execute("SELECT order_id, customer_id, ordered_on, status, updated_at FROM orders")}
    items = {r[:2]: r[2:] for r in db.execute("SELECT * FROM order_items")}
    cities = dict(db.execute("SELECT customer_id, city FROM customers"))
    aside = {int(r[0]) for r in db.execute("SELECT order_id FROM rejected WHERE order_id IS NOT NULL")}

    true_orders = {o["order_id"]: (o["customer_id"], o["ordered_on"], o["status"], o["updated_at"])
                   for o in shop["orders"] if o["order_id"] in exported_ids}
    true_items = {(i["order_id"], i["line_no"]): (i["product_id"], i["qty"], i["unit_price_pence"])
                  for i in shop["order_items"]}
    true_cities = {c["customer_id"]: c["city"] for c in shop["customers"]}
    missing = set(answers["missing_city_ids"])

    def order_ok(i):
        return orders.get(i) == true_orders[i]

    def item_ok(key):
        return items.get(key) == true_items[key]

    def count(keys, right, order_of):
        good = [k for k in keys if right(k)]
        listed = [k for k in keys if not right(k) and order_of(k) in aside and order_of(k) not in orders]
        return len(keys), len(good), len(listed), len(keys) - len(good) - len(listed)

    touched = set(answers["duplicate_order_ids"]) | set(answers["bad_date_ids"])
    touched |= {order_id for order_id, _ in answers["bad_price_keys"]}
    clean_ids = [i for i in true_orders if i not in touched]
    clean_keys = [k for k in true_items if k[0] in set(clean_ids)]

    def first(key):
        return key[0]

    def same(key):
        return key

    known = [c for c in cities if c not in missing]
    return {
        "repeated orders": count(answers["duplicate_order_ids"], order_ok, same),
        "day-first dates": count(answers["bad_date_ids"], order_ok, same),
        "prices in pounds": count(answers["bad_price_keys"], item_ok, first),
        "items with no order": count(answers["orphan_item_keys"], lambda k: False, first),
        "city spellings": count(known, lambda c: cities[c] == true_cities[c], lambda c: None),
        "missing cities": count(sorted(missing), lambda c: cities[c] is None, lambda c: None),
        "orders with no fault": count(clean_ids, order_ok, same),
        "items with no fault": count(clean_keys, item_ok, first),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--orders", type=int, default=5000)
    args = parser.parse_args()

    out = HERE / "out" / str(args.seed)
    shop = make_shop(n_orders=args.orders, seed=args.seed)
    dirty, answers = make_dirty(shop, seed=args.seed)
    write_csv(dirty, out / "exports")                       # report.py sees only these files

    totals = report.run(out / "exports", out / "shop.db", out / "report.md")
    before = fingerprint(out / "shop.db")
    report.run(out / "exports", out / "shop.db", out / "report.md")

    db = sqlite3.connect(out / "shop.db")
    for name, value in totals.items():
        print(f"{name:48}{value:>14,}")
    print(f"\n{'fault':24}{'checked':>9}{'right':>9}{'set aside':>11}{'missed':>9}")
    for name, numbers in score(shop, {o["order_id"] for o in dirty["orders"]}, answers, db).items():
        print(f"{name:24}" + "".join(f"{n:>{w}}" for n, w in zip(numbers, (9, 9, 11, 9))))

    paid = {o["order_id"] for o in shop["orders"] if o["status"] == "paid"}
    truth = sum(i["qty"] * i["unit_price_pence"] for i in shop["order_items"] if i["order_id"] in paid)
    ours = db.execute("SELECT SUM(value_pence) FROM order_value WHERE status = 'paid'").fetchone()[0]
    held = {int(r[0]) for r in db.execute("SELECT order_id FROM rejected WHERE source = 'orders'")}
    in_db = {r[0] for r in db.execute("SELECT order_id FROM orders")}
    gone = sum(i["qty"] * i["unit_price_pence"] for i in shop["order_items"]
               if i["order_id"] in paid & held - in_db)
    print(f"\n{'paid revenue, truth':32}{truth:>14,}\n{'paid revenue, database':32}{ours:>14,}"
          f"\n{'paid revenue, set aside':32}{gone:>14,}\n{'left unexplained':32}{truth - ours - gone:>14,}"
          f"\n{'paid revenue, one-liners':32}{one_liners(out / 'exports'):>14,}")
    print("same database after a second run:", before == fingerprint(out / "shop.db"))
    db.close()


if __name__ == "__main__":
    main()
