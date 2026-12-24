"""Not run on the real data yet. The functions were tried on the invented shop of shop_lab.py only.

What does an injected fault do to one Monday list, which stand-in is least bad, and can we restore the model?

uv pip install numpy pandas scikit-learn pyarrow openpyxl
python code/incident_lab.py lists          # needs data/online_retail_II.xlsx, see lesson 10.1
python code/incident_lab.py drill          # restore the champion from a copy, with a clock. Works in a temporary folder
Add --toy to either one to try the code on an invented shop.
"""
import shutil
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data_store_lab import get, put
from registry_lab import Registry, load_model, make_record
from shop_lab import (FEATURES, HORIZON, WINDOW, baseline, break_orders, load_orders, make_rows, predict, snapshot,
                      toy_orders, train_model)

LIST_SIZE = 100
FAULT_START, LIST_DAY = pd.Timestamp("2011-09-19"), pd.Timestamp("2011-10-03")


# ---------- 1. What did the fault touch? ----------
def touched(start, end, monday="2010-03-01", last="2012-03-05"):
    """Mondays whose features or labels use a line from [start, end), if nobody repairs the stored lines."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    days = pd.date_range(monday, last, freq="7D")
    return {"features": [d for d in days if d > start and d - WINDOW < end],
            "labels": [d for d in days if d < end and d + HORIZON > start]}


# ---------- 2. What goes out today? ----------
def first_move(data_ok, new_release, baseline_ok, days_since_good_list):
    """What to send today. It does not say how to repair. A release is the model and its code together."""
    if data_ok:
        return "list from the previous release" if new_release else "today's list, and ask what changed in the world"
    if baseline_ok:
        return "baseline list"
    if days_since_good_list <= 14:
        return "last good list, without the customers who ordered since"
    return "no list"


# ---------- 3. The lists ----------
def lowest(rows, p):
    return list(rows.assign(p=p).sort_values(["p", "customer"])["customer"].head(LIST_SIZE))


def baseline_list(train, rows):
    """Four chances for all customers give many ties. Among equals, take the longest silence."""
    order = rows.assign(p=baseline(train, rows)).sort_values(["p", "days_since_order", "customer"], ascending=[True, False, True])
    return list(order["customer"].head(LIST_SIZE))


def buyers(orders, start, end):
    """Customers with an uncancelled order in [start, end)."""
    part = orders[(orders["time"] >= start) & (orders["time"] < end) & ~orders["cancelled"] & orders["customer"].notna()]
    return set(part["customer"].astype("int64"))


def lists_experiment(orders):
    train = make_rows(orders, "train")
    models = {"champion": train_model(train), "previous model": train_model(train[train["as_of"] <= "2010-12-27"])}
    returned = buyers(orders, LIST_DAY, LIST_DAY + HORIZON)          # from the clean orders
    clean = snapshot(orders, LIST_DAY)
    right = {name: lowest(clean, predict(m, clean)) for name, m in models.items()}

    def show(name, names, reference):
        wrong = f"{len(set(names) - set(reference)):>12}" if reference else f"{'-':>12}"
        print(f"   {name:<34}{len(names):>6}{wrong}{np.mean([c in returned for c in names]):>14.2f}")

    print(f"The list of {LIST_DAY:%Y-%m-%d}. 'wrong names': not on the list that the same recipe makes from clean data")
    print(f"   {'':<34}{'names':>6}{'wrong names':>12}{'bought again':>14}")
    for name in models:
        show(f"clean data, {name}", right[name], right[name])
    show("clean data, baseline", baseline_list(train, clean), baseline_list(train, clean))
    for fault in ("pence", "no_customer", "late_day"):
        seen = break_orders(orders, fault, FAULT_START)              # what the shop's system shows us
        rows = snapshot(seen, LIST_DAY)
        print(f"\n{fault}, INJECTED from {FAULT_START:%Y-%m-%d}")
        for name, model in models.items():
            show(name, lowest(rows, predict(model, rows)), right[name])
        show("baseline", baseline_list(train, rows), baseline_list(train, clean))
        good = snapshot(orders, FAULT_START)                         # the last list made from clean lines
        since = buyers(seen, FAULT_START, LIST_DAY)
        old = lowest(good, predict(models["champion"], good))
        show("last good list, ordered since: out", [c for c in old if c not in since], None)


# ---------- 4. The drill ----------
def drill(orders):
    """Save a champion, copy everything away, and bring it back from the copy alone."""
    clock = time.perf_counter
    with tempfile.TemporaryDirectory() as folder:
        home, away, new = (Path(folder) / n for n in ("home", "away", "new"))
        home.mkdir()
        train, batch = make_rows(orders, "train"), make_rows(orders, "valid")
        train.to_parquet(home / "train.parquet")
        key = put(str(home / "train.parquet"), store=str(home / "store"))
        model = train_model(train)
        joblib.dump(model, home / "model.joblib")
        registry = Registry(home / "registry")
        version = registry.add(home / "model.joblib", make_record(train, FEATURES, code="drill", data=key))
        registry.point("champion", version, "drill", "restore test")
        expected = predict(model, batch)                             # a fixed batch with known answers
        shutil.copytree(home / "registry", away / "registry")
        shutil.copytree(home / "store", away / "store")
        shutil.rmtree(home)                                          # only our own temporary folder

        start = clock()
        shutil.copytree(away, new)
        copied = clock()
        found, restored = load_model(Registry(new / "registry"), "champion")   # checks the hash and the packages
        gap = np.abs(predict(restored, batch) - expected).max()
        loaded = clock()
        get(Registry(new / "registry").record(found)["data"], str(new / "train.parquet"), store=str(new / "store"))
        again = np.abs(predict(train_model(pd.read_parquet(new / "train.parquet")), batch) - expected).max()
        rebuilt = clock()
        print(f"copy back: {copied - start:.1f} s")
        print(f"route 1, load version {found}: {loaded - copied:.1f} s, largest difference {gap:.1e}")
        print(f"route 2, train again from the stored data: {rebuilt - loaded:.1f} s, largest difference {again:.1e}")
        print("PASS" if max(gap, again) <= 1e-9 else "FAIL: the restored model does not answer as before")


if __name__ == "__main__":
    toy = "--toy" in sys.argv
    parts = {"lists": lists_experiment, "drill": drill}
    chosen = [a for a in sys.argv[1:] if a != "--toy"]
    if len(chosen) != 1 or chosen[0] not in parts:
        sys.exit("usage: python code/incident_lab.py lists | drill [--toy]")
    if toy:
        print("INVENTED ORDERS: these numbers say nothing about any shop.\n")
    parts[chosen[0]](toy_orders(customers=1000) if toy else load_orders())
