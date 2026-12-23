"""Tasks for the final project. This has not been run yet with the finished labs.

One event log feeds two paths. The slow path lands each day's scans, builds a
warehouse and writes one row per order. The fast path counts scans per hour in
arrival order. Every night the two are compared.
"""
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from history_lab import as_of, build_history
from quality_lab import split_rows
from snapshots_lab import Table
from windows_lab import tumbling

KINDS = ("packed", "shipped", "delivered")
WINDOW_MINUTES = 60
WAIT_MINUTES = 30          # choose this with `project.py waits`, then leave it alone
COLUMNS = {"event_id", "order_id", "kind", "event_time", "arrival_time", "value"}
SOURCE_TABLES = ("customers", "customer_changes", "orders", "order_items")


# ---------- reading and writing ----------

def write_json(path, data):
    """Write to a second file, then swap, so nobody sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".new")
    new.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(new, path)


def load_source(work):
    """Everything the source system offers: four tables and the scan log."""
    src = {}
    with closing(sqlite3.connect(work / "source" / "shop.db")) as db:
        db.row_factory = sqlite3.Row
        for name in SOURCE_TABLES:
            src[name] = [dict(r) for r in db.execute(f"SELECT * FROM {name}")]
    with open(work / "source" / "events.jsonl", encoding="utf-8") as f:
        src["events"] = [json.loads(line) for line in f]
    return src


def read_lake(work):
    folder = work / "derived" / "events"
    return Table(folder).read() if folder.exists() else []


# ---------- the contract ----------

def check_scans(events, order_ids):
    """A wrong set of columns stops the batch. A wrong row is set aside."""
    for e in events:
        if set(e) != COLUMNS:
            raise ValueError(f"columns changed: {sorted(set(e) ^ COLUMNS)}")
    rules = {
        "kind_known": lambda e: e["kind"] in KINDS,
        "order_known": lambda e: e["order_id"] in order_ids,
        "value_is_one": lambda e: e["value"] == 1,
        "not_from_the_future": lambda e: e["event_time"] <= e["arrival_time"],
    }
    good, bad, _ = split_rows(events, rules)
    return good, bad


# ---------- the fast path ----------

def hour_of(t):
    """'2026-01-05T09' from a UTC text time or from seconds since 1970."""
    if isinstance(t, (int, float)):
        t = datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H")
    return str(t)[:13]


def live_board(scans, wait_minutes=WAIT_MINUTES):
    """Scans per (kind, hour) as the board showed them, and the late scans."""
    board, late = Counter(), {}
    for kind in KINDS:
        stream = [e for e in scans if e["kind"] == kind]
        windows, too_late = tumbling(stream, WINDOW_MINUTES * 60, wait_minutes * 60)
        for w in windows:
            board[kind, hour_of(w["start"])] += w["count"]
        for e in too_late:
            late[e["event_id"]] = e
    return board, list(late.values())


def compare(batch, live, late):
    """One row per hour where the two paths differ. `unexplained` must be 0."""
    late_count = Counter((e["kind"], hour_of(e["event_time"])) for e in late)
    rows = []
    for key in sorted(set(batch) | set(live) | set(late_count)):
        if batch[key] != live[key] or late_count[key]:
            rows.append({"kind": key[0], "hour": key[1], "batch": batch[key],
                         "live": live[key], "late": late_count[key],
                         "unexplained": batch[key] - live[key] - late_count[key]})
    return rows


# ---------- the slow path ----------

def first_copies(scans):
    """One row per event_id: the copy that arrived first."""
    kept = {}
    for e in sorted(scans, key=lambda e: e["arrival_time"]):
        kept.setdefault(e["event_id"], e)
    return list(kept.values())


def city_finder(customers, changes):
    by_customer = defaultdict(list)
    for row in build_history(customers, changes):
        by_customer[row["customer_id"]].append(row)

    def city(customer_id, day):
        row = as_of(by_customer.get(customer_id, []), customer_id, day)
        return (row and row["city"]) or "unknown"
    return city, by_customer


def order_facts(src, through):
    """One row per order placed up to and including the day `through`."""
    city, _ = city_finder(src["customers"], src["customer_changes"])
    value, lines = Counter(), Counter()
    for i in src["order_items"]:
        value[i["order_id"]] += i["qty"] * i["unit_price_pence"]
        lines[i["order_id"]] += 1
    return [{"order_id": o["order_id"], "customer_id": o["customer_id"],
             "city": city(o["customer_id"], o["ordered_on"]),
             "ordered_on": o["ordered_on"], "ordered_at": o["ordered_at"],
             "status": o["status"], "lines": lines[o["order_id"]],
             "value_pence": value[o["order_id"]]}
            for o in src["orders"] if o["ordered_on"] <= through]


def rows_at_order_time(facts, scans):
    """One row per order, made only from what was known when it was placed."""
    delivered = {}
    for e in first_copies(scans):
        if e["kind"] == "delivered":
            delivered.setdefault(e["order_id"], e["arrival_time"])
    by_customer = defaultdict(list)
    for o in facts:
        if o["customer_id"] is not None:
            by_customer[o["customer_id"]].append(o)
    rows = []
    for o in sorted(facts, key=lambda o: o["order_id"]):
        now = o["ordered_at"]
        earlier = [p for p in by_customer.get(o["customer_id"], [])
                   if p["ordered_at"] < now]
        # arrival_time, not event_time: a scan we had not received was not known
        known = sum(delivered.get(p["order_id"], "9999") < now for p in earlier)
        when = datetime.fromisoformat(now.replace("Z", "+00:00"))
        rows.append({"order_id": o["order_id"], "ordered_at": now,
                     "is_guest": int(o["customer_id"] is None), "city": o["city"],
                     "weekday": when.weekday(), "hour_utc": when.hour,
                     "lines": o["lines"], "value_pence": o["value_pence"],
                     "earlier_orders": len(earlier), "deliveries_known": known})
    return rows


def build_warehouse(path, src, scans, through):
    """Fill a new database file. The caller swaps it in."""
    path.unlink(missing_ok=True)
    facts = order_facts(src, through)
    _, by_customer = city_finder(src["customers"], src["customer_changes"])
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE dim_customer(customer_id INTEGER, city TEXT,
                valid_from TEXT NOT NULL, valid_to TEXT,
                PRIMARY KEY (customer_id, valid_from));
            CREATE TABLE fct_orders(order_id INTEGER PRIMARY KEY, customer_id INTEGER,
                city TEXT NOT NULL, ordered_on TEXT NOT NULL, ordered_at TEXT NOT NULL,
                status TEXT NOT NULL, lines INTEGER NOT NULL, value_pence INTEGER NOT NULL);
            CREATE TABLE fct_scans(event_id PRIMARY KEY, order_id INTEGER NOT NULL,
                kind TEXT NOT NULL, event_time TEXT NOT NULL, arrival_time TEXT NOT NULL);
        """)
        db.executemany("INSERT INTO dim_customer VALUES "
                       "(:customer_id, :city, :valid_from, :valid_to)",
                       [r for rows in by_customer.values() for r in rows])
        db.executemany("INSERT INTO fct_orders VALUES (:order_id, :customer_id, :city, "
                       ":ordered_on, :ordered_at, :status, :lines, :value_pence)", facts)
        db.executemany("INSERT INTO fct_scans VALUES "
                       "(:event_id, :order_id, :kind, :event_time, :arrival_time)",
                       first_copies(scans))
        db.commit()
        got = db.execute("SELECT COALESCE(SUM(value_pence), 0) FROM fct_orders").fetchone()[0]
    wanted_ids = {o["order_id"] for o in src["orders"] if o["ordered_on"] <= through}
    want = sum(i["qty"] * i["unit_price_pence"] for i in src["order_items"]
               if i["order_id"] in wanted_ids)
    if got != want:
        raise ValueError(f"warehouse holds {got} pence, the source {want}")


# ---------- the daily graph ----------

DEPS = {"land": [], "build": ["land"], "compare": ["build"], "order_rows": ["build"]}


def make_tasks(work, src, done, stop):
    """The four tasks. `stop(point, day)` lets the crash test kill the program."""
    out = work / "derived"
    order_ids = {o["order_id"] for o in src["orders"]}

    def landed(day):
        """All days in the lake. A backfill of an old day must keep newer ones."""
        return ({day} | {d for name, d in done if name == "land"}
                | {r["landed_on"] for r in read_lake(work)})

    def land(day):
        stop("land:start", day)
        arrived = [e for e in src["events"] if e["arrival_time"][:10] == day]
        good, bad = check_scans(arrived, order_ids)
        rows = [{**e, "landed_on": day} for e in good]
        folder = out / "events"
        folder.parent.mkdir(parents=True, exist_ok=True)
        if rows or folder.exists():
            Table(folder).overwrite(rows, lambda r: r["landed_on"] == day)
        stop("land:half", day)
        write_json(out / "rejected" / f"{day}.json", bad)
        stop("land:end", day)

    def build(day):
        new = out / "warehouse.new.db"
        build_warehouse(new, src, read_lake(work), max(landed(day)))
        stop("build:half", day)
        os.replace(new, out / "warehouse.db")
        stop("build:end", day)

    def compare_paths(day):
        with closing(sqlite3.connect(out / "warehouse.db")) as db:
            batch = Counter({(kind, hour): n for kind, hour, n in db.execute(
                "SELECT kind, substr(event_time, 1, 13), COUNT(*) "
                "FROM fct_scans GROUP BY 1, 2")})
        # The fast path reads the log itself, in arrival order, not the lake.
        wanted = landed(day)
        arrived = [e for e in src["events"] if e["arrival_time"][:10] in wanted]
        live, late = live_board(check_scans(arrived, order_ids)[0])
        rows = compare(batch, live, late)
        write_json(out / "board.json", [[k, h, n] for (k, h), n in sorted(live.items())])
        write_json(out / "comparison.json", rows)
        stop("compare:end", day)
        wrong = [r for r in rows if r["unexplained"]]
        if wrong:
            raise ValueError(f"{len(wrong)} hours differ without a reason: {wrong[:3]}")

    def order_rows(day):
        facts = order_facts(src, max(landed(day)))
        write_json(out / "order_rows.json", rows_at_order_time(facts, read_lake(work)))
        stop("order_rows:end", day)

    return {"land": land, "build": build, "compare": compare_paths,
            "order_rows": order_rows}
