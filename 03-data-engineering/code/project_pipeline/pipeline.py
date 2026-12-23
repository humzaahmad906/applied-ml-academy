"""Not run yet at full size, tested on small inputs only. A daily pipeline: land, check, load, history, facts, report.

Each task may be stopped at any point and run again. check.py tests that.
"""
import csv
import json
import os
import shutil
import sqlite3
import statistics
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the lab files live one folder up

from dag_lab import run_dag  # noqa: E402
from history_lab import as_of, build_history  # noqa: E402
from loading_lab import upsert_newer  # noqa: E402
from quality_lab import split_rows  # noqa: E402
from snapshots_lab import Table  # noqa: E402


def optional_int(text):
    return int(text) if text else None


CONTRACT = {                                                 # table -> column -> how to read the text
    "orders": {"order_id": int, "customer_id": optional_int, "ordered_on": str, "status": str, "updated_at": str},
    "order_items": {"order_id": int, "line_no": int, "product_id": int, "qty": int, "unit_price_pence": Decimal},
    "customer_changes": {"change_id": int, "customer_id": int, "city": str, "changed_on": str},
}

DEPS = {
    "land": [],
    "check": ["land"],
    "load_orders": ["check"],
    "load_changes": ["check"],
    "history": ["load_changes"],
    "facts": ["load_orders", "history"],
    "report": ["facts"],
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY, customer_id INTEGER, ordered_on TEXT, status TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS order_items (
    item_key TEXT PRIMARY KEY, order_id INTEGER, product_id INTEGER, qty INTEGER,
    unit_price_pence INTEGER, updated_at TEXT);
CREATE TABLE IF NOT EXISTS customer_changes (
    change_id INTEGER PRIMARY KEY, customer_id INTEGER, city TEXT, changed_on TEXT);
CREATE TABLE IF NOT EXISTS dim_customer (
    customer_key TEXT PRIMARY KEY, customer_id INTEGER, city TEXT, valid_from TEXT, valid_to TEXT);
CREATE TABLE IF NOT EXISTS dim_product (product_id INTEGER PRIMARY KEY, name TEXT, price_pence INTEGER);
CREATE TABLE IF NOT EXISTS fct_order_items (
    item_key TEXT PRIMARY KEY, order_id INTEGER, ordered_on TEXT, customer_key TEXT, product_id INTEGER,
    status TEXT, qty INTEGER, value_pence INTEGER);
"""

REPORT = """
SELECT f.ordered_on AS day, c.city, COUNT(DISTINCT f.order_id) AS orders, SUM(f.value_pence) AS revenue_pence
FROM fct_order_items f JOIN dim_customer c USING (customer_key)
WHERE f.status = 'paid' AND f.ordered_on = ?
GROUP BY 1, 2 ORDER BY 1, 2"""


def pause():
    """Does nothing. The crash test replaces it with a function that stops the program."""


def write_json(path, value):
    """Write next to the target, then swap, so nobody ever sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".new")
    new.write_text(json.dumps(value), encoding="utf-8")
    pause()
    os.replace(new, path)


def fetch(db, sql, args=()):
    cursor = db.execute(sql, args)
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor]


class Pipeline:
    def __init__(self, inbox, home, start, aliases=None):
        """start holds the customers and products before day 1. aliases maps new column names to agreed ones."""
        self.inbox, self.home, self.start = Path(inbox), Path(home), start
        self.aliases = aliases or {}
        self.home.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.home / "warehouse.db")
        self.db.executescript(SCHEMA)
        self.published = Table(self.home / "report")
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO dim_product VALUES (:product_id, :name, :price_pence)",
                                start["products"])
        marks = self.home / "done.json"
        self.done = {tuple(mark) for mark in json.loads(marks.read_text())} if marks.exists() else set()

    # ---------- tasks ----------
    def land(self, day):
        """Copy the last delivery of the day into raw/. A raw folder is never changed afterwards."""
        deliveries = sorted((self.inbox / day).glob("*"), key=lambda p: int(p.name))
        if not deliveries:
            raise FileNotFoundError(f"nothing was delivered for {day}")
        target = self.home / "raw" / day / deliveries[-1].name
        if not target.exists():
            half = target.with_suffix(".new")
            shutil.rmtree(half, ignore_errors=True)
            shutil.copytree(deliveries[-1], half)
            pause()
            os.rename(half, target)
        pause()

    def check(self, day):
        """Test the batch against the contract. Write the good orders to checked/, the bad ones to held/."""
        raw = max((p for p in (self.home / "raw" / day).iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
        batch = {table: self.read(raw / f"{table}.csv", columns) for table, columns in CONTRACT.items()}
        items, orders = batch["order_items"], batch["orders"]

        listed = dict(self.db.execute("SELECT product_id, price_pence FROM dim_product"))
        if items:
            ratio = statistics.median(float(i["unit_price_pence"]) / listed[i["product_id"]] for i in items)
            if not 0.5 <= ratio <= 2:
                raise ValueError(f"{day}: the median price is {ratio:.3f} times the catalogue price")

        in_batch = {o["order_id"] for o in orders}
        _, bad_orders, _ = split_rows(orders, {
            "status is known": lambda o: o["status"] in ("paid", "cancelled"),
            "not ordered after the export day": lambda o: o["ordered_on"] <= day,
        })
        _, bad_items, _ = split_rows(items, {
            "qty is positive": lambda i: i["qty"] > 0,
            "price is whole pence above 0": lambda i: i["unit_price_pence"] > 0 and i["unit_price_pence"] % 1 == 0,
            "order is in the batch": lambda i: i["order_id"] in in_batch,
        })
        held = {row["order_id"] for row in bad_orders + bad_items}      # one bad line holds the whole order
        write_json(self.home / "held" / f"{day}.json",
                   [{"order_id": r["order_id"], "failed_rules": r["failed_rules"]} for r in bad_orders + bad_items])
        write_json(self.home / "checked" / f"{day}.json", {
            "orders": [o for o in orders if o["order_id"] not in held],
            "order_items": [{**i, "unit_price_pence": int(i["unit_price_pence"])}
                            for i in items if i["order_id"] not in held],
            "customer_changes": batch["customer_changes"],
        })
        pause()

    def load_orders(self, day):
        batch = self.checked(day)
        version = {o["order_id"]: o["updated_at"] for o in batch["orders"]}
        upsert_newer(self.db, "orders", "order_id", batch["orders"])
        pause()
        upsert_newer(self.db, "order_items", "item_key", [
            {"item_key": f"{i['order_id']}-{i['line_no']}", "order_id": i["order_id"], "product_id": i["product_id"],
             "qty": i["qty"], "unit_price_pence": i["unit_price_pence"], "updated_at": version[i["order_id"]]}
            for i in batch["order_items"]])
        pause()

    def load_changes(self, day):
        upsert_newer(self.db, "customer_changes", "change_id", self.checked(day)["customer_changes"],
                     version="changed_on")
        pause()

    def history(self, day):
        """Rebuild the customer dimension from all changes that we know. It is small, so this is cheap."""
        rows = build_history(self.start["customers"], fetch(self.db, "SELECT * FROM customer_changes"))
        with self.db:
            self.db.execute("DELETE FROM dim_customer")
            pause()
            self.db.execute("INSERT INTO dim_customer VALUES ('guest', NULL, 'guest', '0001-01-01', NULL)")
            self.db.executemany(
                "INSERT INTO dim_customer VALUES (:customer_id || '@' || :valid_from, "
                ":customer_id, COALESCE(:city, 'unknown'), :valid_from, :valid_to)", rows)
        pause()

    def facts(self, day):
        """Replace every order day that this batch can change, all in one transaction."""
        history = defaultdict(list)
        for row in fetch(self.db, "SELECT * FROM dim_customer"):
            history[row["customer_id"]].append(row)
        with self.db:
            for ordered_on in sorted(self.affected(day)):
                self.db.execute("DELETE FROM fct_order_items WHERE ordered_on = ?", (ordered_on,))
                pause()
                rows = fetch(self.db, "SELECT i.item_key, o.order_id, o.customer_id, o.ordered_on, i.product_id, "
                                      "o.status, i.qty, i.qty * i.unit_price_pence AS value_pence "
                                      "FROM orders o JOIN order_items i USING (order_id) WHERE o.ordered_on = ?",
                             (ordered_on,))
                for row in rows:
                    who = row["customer_id"]
                    row["customer_key"] = as_of(history[who], who, ordered_on)["customer_key"]
                self.db.executemany(
                    "INSERT INTO fct_order_items VALUES (:item_key, :order_id, :ordered_on, :customer_key, "
                    ":product_id, :status, :qty, :value_pence)", rows)
        pause()

    def report(self, day):
        """Publish the changed days as one new snapshot. A reader sees the old report or the new one."""
        days = self.affected(day)
        rows = [row for d in sorted(days) for row in fetch(self.db, REPORT, (d,))]
        self.published.overwrite(rows, lambda row: row["day"] in days)
        pause()

    # ---------- helpers ----------
    def read(self, path, columns):
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            names = [self.aliases.get(name, name) for name in reader.fieldnames or []]
            if sorted(names) != sorted(columns):
                raise ValueError(f"{path}: columns {sorted(set(names) ^ set(columns))} do not match the contract")
            return [{name: columns[name](text) for name, text in zip(names, row.values())} for row in reader]

    def checked(self, day):
        return json.loads((self.home / "checked" / f"{day}.json").read_text(encoding="utf-8"))

    def affected(self, day):
        """The order days that this batch can change. Read from the batch, never from 'rows changed'."""
        batch = self.checked(day)
        days = {order["ordered_on"] for order in batch["orders"]}
        for change in batch["customer_changes"]:
            days |= {d for d, in self.db.execute(
                "SELECT DISTINCT ordered_on FROM orders WHERE customer_id = ? AND ordered_on >= ?",
                (change["customer_id"], change["changed_on"]))}
        return days

    # ---------- running ----------
    def run(self, days):
        """Run the unfinished tasks of each day. Returns day -> task -> ok, skipped, failed or blocked."""
        tasks = {name: getattr(self, name) for name in DEPS}
        status = {}
        for day in days:
            status[day] = run_dag(tasks, DEPS, day, self.done, retries=0)
            write_json(self.home / "done.json", sorted(self.done))
            self.note(day, status[day])
        return status

    def note(self, day, tasks):
        """Keep the state of each day next to the report, so a half-filled day does not look like a bad day."""
        path = self.home / "state.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        stopped = [name for name, result in tasks.items() if result == "failed"]
        state[day] = f"incomplete: {stopped[0]} failed" if stopped else "complete"
        write_json(path, state)

    def backfill(self, days):
        """Forget that these days were done, then run them again."""
        self.done -= {(name, day) for name in DEPS for day in days}
        return self.run(days)

    def contents(self):
        """Every table as sorted rows, to compare two warehouses."""
        tables = ["orders", "order_items", "customer_changes", "dim_customer", "dim_product", "fct_order_items"]
        result = {t: sorted(self.db.execute(f"SELECT * FROM {t}").fetchall(), key=repr) for t in tables}
        result["report"] = sorted(tuple(sorted(row.items())) for row in self.published.read())
        return result
