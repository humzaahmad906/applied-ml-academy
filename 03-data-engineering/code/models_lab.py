"""Lesson 3.20: a small runner for SQL models, with tests. Run at full size on 23 December 2026; the lesson quotes no results.

Run from 03-data-engineering/:  python code/models_lab.py
"""
import re
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

from shop_data import TINY, load_sqlite, make_shop

REF = re.compile(r"\{\{\s*ref\('(\w+)'\)\s*\}\}")
SOURCE = re.compile(r"\{\{\s*source\('(\w+)',\s*'(\w+)'\)\s*\}\}")
CONFIG = re.compile(r"\{\{\s*config\((.*?)\)\s*\}\}", re.S)
THIS = re.compile(r"\{\{\s*this\s*\}\}")
ONLY_INCREMENTAL = re.compile(
    r"\{%\s*if is_incremental\(\)\s*%\}(.*?)\{%\s*endif\s*%\}", re.S)

SHOP_MODELS = {
    "stg_orders": """
{{ config(materialized='view') }}
select order_id, customer_id, ordered_on, lower(trim(status)) as status
from {{ source('shop', 'orders') }}
""",
    "stg_items": """
{{ config(materialized='view') }}
select order_id, line_no, product_id, qty, unit_price_pence
from {{ source('shop', 'order_items') }}
""",
    "dim_customer": """
{{ config(materialized='table') }}
select customer_id, name, city
from {{ source('shop', 'customers') }}
""",
    "order_totals": """
{{ config(materialized='table') }}
select o.order_id, o.customer_id, o.ordered_on, o.status,
       coalesce(sum(i.qty * i.unit_price_pence), 0) as total_pence
from {{ ref('stg_orders') }} as o
left join {{ ref('stg_items') }} as i on i.order_id = o.order_id
group by o.order_id, o.customer_id, o.ordered_on, o.status
""",
    "city_sales": """
{{ config(materialized='table') }}
select coalesce(c.city, 'unknown') as city,
       count(*) as orders,
       sum(t.total_pence) as revenue_pence
from {{ ref('order_totals') }} as t
left join {{ ref('dim_customer') }} as c on c.customer_id = t.customer_id
where t.status = 'paid'
group by 1
""",
}

INCREMENTAL_TOTALS = """
{{ config(materialized='incremental', unique_key='order_id') }}
select o.order_id, o.customer_id, o.ordered_on, o.status,
       coalesce(sum(i.qty * i.unit_price_pence), 0) as total_pence
from {{ ref('stg_orders') }} as o
left join {{ ref('stg_items') }} as i on i.order_id = o.order_id
{% if is_incremental() %}
where o.ordered_on > (select max(ordered_on) from {{ this }})
{% endif %}
group by o.order_id, o.customer_id, o.ordered_on, o.status
"""


# ---------- files and the graph ----------

def write_models(models, folder):
    for name, sql in models.items():
        (Path(folder) / f"{name}.sql").write_text(sql.strip() + "\n")


def read_models(folder):
    return {p.stem: p.read_text() for p in sorted(Path(folder).glob("*.sql"))}


def parents(models):
    """Model name -> set of the models it reads."""
    graph = {name: set(REF.findall(sql)) for name, sql in models.items()}
    for name, needs in graph.items():
        for parent in needs - set(models):
            raise ValueError(f"{name} refers to {parent}, which is not a model")
    return graph


def build_order(graph):
    """Every model after its parents. Raises ValueError and shows the loop."""
    order, finished = [], set()

    def visit(name, path):
        if name in finished:
            return
        if name in path:
            loop = path[path.index(name):] + [name]
            raise ValueError("cycle: " + " -> ".join(loop))
        for parent in sorted(graph[name]):
            visit(parent, path + [name])
        finished.add(name)
        order.append(name)

    for name in sorted(graph):
        visit(name, [])
    return order


def downstream(graph, changed):
    """The changed model and everything that reads it, directly or not."""
    found = {changed}
    for name in build_order(graph):
        if graph[name] & found:
            found.add(name)
    return found


# ---------- compile and build ----------

def config(sql):
    match = CONFIG.search(sql)
    return dict(re.findall(r"(\w+)='(\w+)'", match.group(1))) if match else {}


def compile_sql(name, sql, incremental=False):
    """Turn a model file into plain SQL."""
    sql = CONFIG.sub("", sql)
    sql = ONLY_INCREMENTAL.sub(r"\1" if incremental else "", sql)
    sql = REF.sub(r"\1", sql)
    sql = SOURCE.sub(r"\2", sql)
    return THIS.sub(name, sql).strip()


def kind_in_db(db, name):
    row = db.execute("select type from sqlite_master where name = ?", (name,)).fetchone()
    return row[0] if row else None


def build_model(db, name, sql, full_refresh=False):
    options = config(sql)
    kind = options.get("materialized", "view")
    old = kind_in_db(db, name)
    incremental = kind == "incremental" and old == "table" and not full_refresh
    query = compile_sql(name, sql, incremental)
    if incremental:
        key = options["unique_key"]
        db.execute(f"create temp table new_rows as {query}")
        columns = ", ".join(c[1] for c in db.execute("pragma table_info(new_rows)"))
        db.execute(f"delete from {name} where {key} in (select {key} from new_rows)")
        db.execute(f"insert into {name} ({columns}) select {columns} from new_rows")
        db.execute("drop table new_rows")
        return
    if old:
        db.execute(f"drop {old} {name}")
    db.execute(f"create {'view' if kind == 'view' else 'table'} {name} as {query}")


def build(db, models, only=None, full_refresh=False):
    """Build models in order, each in its own transaction. Returns the order used."""
    raw = {table for sql in models.values() for _, table in SOURCE.findall(sql)}
    if raw & set(models):
        raise ValueError(f"model has the name of a raw table: {sorted(raw & set(models))}")
    order = [n for n in build_order(parents(models)) if only is None or n in only]
    if db.in_transaction:
        db.commit()
    for name in order:
        db.execute("begin")
        try:
            build_model(db, name, models[name], full_refresh)
            db.execute("commit")
        except Exception:
            db.execute("rollback")
            raise
    return order


# ---------- tests ----------

DATA_TESTS = {
    "unique": "select {col}, count(*) from {table} where {col} is not null "
              "group by {col} having count(*) > 1",
    "not_null": "select * from {table} where {col} is null",
}

KEYS = [("stg_orders", "order_id"), ("dim_customer", "customer_id"),
        ("order_totals", "order_id"), ("city_sales", "city")]

SAME_REVENUE = """
select report.total, source.total
from (select coalesce(sum(revenue_pence), 0) as total from city_sales) as report,
     (select coalesce(sum(i.qty * i.unit_price_pence), 0) as total
      from orders o join order_items i on i.order_id = o.order_id
      where lower(trim(o.status)) = 'paid') as source
where report.total <> source.total
"""


def data_test(db, kind, table, col):
    """Rows that break the rule. An empty list is a pass."""
    return db.execute(DATA_TESTS[kind].format(table=table, col=col)).fetchall()


def unit_test(models, name, given, expect):
    """Run one model on typed-in rows. Returns (missing rows, extra rows)."""
    db = sqlite3.connect(":memory:")
    for table, rows in given.items():
        cols = list(rows[0])
        db.execute(f"create table {table} ({', '.join(cols)})")
        marks = ", ".join("?" for _ in cols)
        db.executemany(f"insert into {table} values ({marks})",
                       [tuple(row[c] for c in cols) for row in rows])
    cols = list(expect[0])
    query = f"select {', '.join(cols)} from ({compile_sql(name, models[name])})"
    got = Counter(db.execute(query).fetchall())
    want = Counter(tuple(row[c] for c in cols) for row in expect)
    db.close()
    return list((want - got).elements()), list((got - want).elements())


def order(order_id, customer_id=1, status="paid", **more):
    return {"order_id": order_id, "customer_id": customer_id,
            "ordered_on": "2026-01-05", "status": status, **more}


UNIT_TESTS = {
    "order_totals": {
        "given": {
            "stg_orders": [order(1), order(2), order(3)],
            "stg_items": [
                {"order_id": 1, "line_no": 1, "qty": 2, "unit_price_pence": 300},
                {"order_id": 1, "line_no": 2, "qty": 2, "unit_price_pence": 300},
                {"order_id": 2, "line_no": 1, "qty": 1, "unit_price_pence": 500},
            ]},
        "expect": [{"order_id": 1, "total_pence": 1200},
                   {"order_id": 2, "total_pence": 500},
                   {"order_id": 3, "total_pence": 0}]},
    "city_sales": {
        "given": {
            "order_totals": [order(1, 1, total_pence=1000), order(2, 1, total_pence=500),
                             order(3, None, total_pence=700), order(4, 2, total_pence=300),
                             order(5, 1, "cancelled", total_pence=400)],
            "dim_customer": [{"customer_id": 1, "name": "Ben", "city": "Leeds"},
                             {"customer_id": 2, "name": "Dev", "city": None}]},
        "expect": [{"city": "Leeds", "orders": 2, "revenue_pence": 1500},
                   {"city": "unknown", "orders": 2, "revenue_pence": 1000}]},
}


def compare(db, old, new, key):
    """Row differences between two versions of a table with the same columns."""
    pairs = {"only_in_old": (old, new), "only_in_new": (new, old)}
    result = {label: db.execute(f"select count(*) from {a} where {key} not in "
                                f"(select {key} from {b})").fetchone()[0]
              for label, (a, b) in pairs.items()}
    result["changed"] = db.execute(
        f"select count(*) from (select * from {old} except select * from {new}) "
        f"where {key} in (select {key} from {new})").fetchone()[0]
    return result


# ---------- the lab ----------

BUGS = {
    "groups by item line": ("order_totals", "o.ordered_on, o.status\n", "o.ordered_on, o.status, i.line_no\n", -1),
    "city left empty": ("city_sales", "coalesce(c.city, 'unknown')", "c.city", 1),
    "guests lost": ("city_sales", "left join", "join", 1),
    "cancelled counted": ("city_sales", "where t.status = 'paid'", "", 1),
    "quantity ignored": ("order_totals", "i.qty * i.unit_price_pence", "i.unit_price_pence", 1),
    "equal lines merged": ("order_totals", "sum(i.qty", "sum(distinct i.qty", 1),
}


def plant(models, bug):
    """A copy of the models with one bug. count = -1 changes the last match."""
    name, right, wrong, count = BUGS[bug]
    sql = models[name]
    if right not in sql:
        raise ValueError(f"cannot plant {bug!r}: text not found")
    head, tail = sql.rsplit(right, 1) if count == -1 else sql.split(right, 1)
    return {**models, name: head + wrong + tail}


def checks(db, models):
    """Which kinds of check go red after building these models on this data?"""
    build(db, models)
    return {
        "unique": any(data_test(db, "unique", t, c) for t, c in KEYS),
        "not_null": any(data_test(db, "not_null", t, c) for t, c in KEYS),
        "total": bool(db.execute(SAME_REVENUE).fetchall()),
        "unit": any(any(unit_test(models, name, **case))
                    for name, case in UNIT_TESTS.items()),
    }


def show(label, red):
    marks = "  ".join(f"{k}={'RED' if v else 'ok'}" for k, v in red.items())
    print(f"{label:24} {marks}")


def bug_lab(models, shop, title):
    print(f"\n== {title}")
    show("no bug", checks(load_sqlite(shop), models))
    for bug in BUGS:
        show(bug, checks(load_sqlite(shop), plant(models, bug)))
    twice = {**shop, "orders": shop["orders"] + [dict(shop["orders"][0])]}
    show("DATA: order sent twice", checks(load_sqlite(twice), models))


def late_lab(models):
    """An order dated the 9th arrives after the model has seen the 12th."""
    print("\n== late order")
    db = load_sqlite(TINY)
    models = {**models, "order_totals": INCREMENTAL_TOTALS}
    build(db, models)
    db.execute("insert into orders (order_id, customer_id, ordered_on, status) "
               "values (106, 2, '2026-01-09', 'paid')")
    db.execute("insert into order_items (order_id, line_no, product_id, qty, unit_price_pence) "
               "values (106, 1, 11, 1, 800)")
    db.commit()
    build(db, models)
    db.execute("create table incremental_copy as select * from order_totals")
    build(db, models, full_refresh=True)
    print("incremental against full rebuild:",
          compare(db, "incremental_copy", "order_totals", "order_id"))


def main():
    with tempfile.TemporaryDirectory() as folder:
        write_models(SHOP_MODELS, folder)
        models = read_models(folder)
    graph = parents(models)
    print("build order:", build_order(graph))
    print("rebuild after stg_items changes:", sorted(downstream(graph, "stg_items")))
    bug_lab(models, TINY, "small shop")
    bug_lab(models, make_shop(), "generated shop")
    late_lab(models)


if __name__ == "__main__":
    main()
