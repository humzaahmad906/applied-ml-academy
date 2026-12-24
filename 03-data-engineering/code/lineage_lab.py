"""Lesson 3.41: who reads which column, who owns it, where private data goes. Run on 24 December 2026 with Python 3.13; the lesson quotes no results.

The shop, the teams and the eight queries are invented. Needs only Python 3.11 or newer.

    python code/lineage_lab.py readers customers.city
    python code/lineage_lab.py labels
    python code/lineage_lab.py owners
    python code/lineage_lab.py page
"""
import copy
import sqlite3
import sys

from shop_data import TINY, load_sqlite

# One entry per output, in build order. The first five are the tables of lesson 3.40.
QUERIES = {
    "clean_orders": """
        select o.order_id, o.customer_id, c.city, o.ordered_on, o.status,
               sum(i.qty * i.unit_price_pence) as value_pence
        from orders o
        join order_items i on i.order_id = o.order_id
        left join customers c on c.customer_id = o.customer_id
        group by o.order_id, o.customer_id, c.city, o.ordered_on, o.status""",
    "daily_sales": """
        select ordered_on, coalesce(city, 'no city') as city,
               count(*) as orders, sum(value_pence) as revenue_pence
        from clean_orders where status = 'paid' group by 1, 2""",
    "customer_ltv": """
        select customer_id, sum(value_pence) as spent_pence
        from clean_orders where status = 'paid' and customer_id is not null
        group by customer_id""",
    "finance_page": """
        select city, sum(revenue_pence) as revenue_pence
        from daily_sales group by city""",
    "marketing_list": """
        select lower(c.email) as send_to, c.name, c.city
        from customers c join customer_ltv l on l.customer_id = c.customer_id
        where l.spent_pence >= 2000""",
    "repeat_buyers": """
        select substr(ordered_on, 1, 7) as month,
               count(distinct customer_id) as customers, count(*) as orders
        from clean_orders where status = 'paid' group by 1""",
    "delivery_plan": """
        select o.order_id, c.name, c.city
        from orders o join customers c on c.customer_id = o.customer_id
        where o.status = 'paid'""",
    "packing_list": """
        select o.order_id, p.name as product, i.qty
        from orders o
        join order_items i on i.order_id = o.order_id
        join products p on p.product_id = i.product_id
        where o.status <> 'cancelled'""",
}

# What a program cannot find out. In real life this text lies next to each query.
TABLES = {
    "clean_orders": {"owner": "data", "grain": "one order", "promise": "complete to yesterday by 06:00"},
    "daily_sales": {"owner": "data", "grain": "one day and city", "promise": "complete to yesterday by 07:00"},
    "customer_ltv": {"owner": "data", "grain": "one customer", "promise": "every Sunday"},
    "finance_page": {"owner": "finance", "grain": "one city", "promise": "complete to yesterday by 08:00"},
    "marketing_list": {"owner": "marketing", "grain": "one customer", "promise": "every Monday"},
    "repeat_buyers": {"owner": None, "grain": "one month", "promise": None},      # its author has left
    "delivery_plan": {"owner": "delivery", "grain": "one order", "promise": "by 05:00"},
    "packing_list": {"owner": "delivery", "grain": "one order line", "promise": "by 05:00"},
}

LABELS = {("customers", "customer_id"), ("customers", "name"), ("customers", "email"),
          ("orders", "customer_id")}
CLEARED = {"repeat_buyers": "only counts per month leave the query"}


# ---------- 1. Ask the database ----------
def shop():
    """The tiny shop, with an invented address for each customer."""
    data = copy.deepcopy(TINY)
    for customer in data["customers"]:
        customer["email"] = f"{customer['name']}@example.com"
    return load_sqlite(data)


def columns_read(db, sql):
    """Every (table, column) that the query needs. EXPLAIN plans the query and does not run it."""
    found = set()

    def note(action, table, column, database, inside):
        if action == sqlite3.SQLITE_READ and column:          # count(*) reports an empty column
            found.add((table, column))
        return sqlite3.SQLITE_OK

    db.set_authorizer(note)
    try:
        db.execute("explain " + sql)
    finally:
        db.set_authorizer(None)
    return {(table, column) for table, column in found if not table.startswith("sqlite_")}


def lineage(queries):
    """Build each output in turn. Returns {output: {"reads": {(table, column)}, "columns": [...]}}."""
    db, lines = shop(), {}
    for name, sql in queries.items():
        reads = columns_read(db, sql)
        db.execute(f"create table {name} as {sql}")
        columns = [row[1] for row in db.execute(f"pragma table_info({name})")]
        lines[name] = {"reads": reads, "columns": columns}
    db.close()
    return lines


# ---------- 2. Who reads it? ----------
def readers_of(queries, table, column):
    """Outputs whose own query reads this column."""
    return [name for name, line in lineage(queries).items() if (table, column) in line["reads"]]


def after(lines, names):
    """Outputs that are built, directly or not, from the named ones. `lines` is in build order."""
    reached = list(names)
    for name, line in lines.items():
        if name not in reached and any(table in reached for table, _ in line["reads"]):
            reached.append(name)
    return [name for name in reached if name not in names]


# ---------- 3. Private data ----------
def spread_labels(lines, labels, cleared):
    """Which output columns carry a private label: {output: [columns]}.

    A labelled column that comes out under its own name passes the label on. If it
    was renamed, changed or only used in a condition, the program cannot tell where
    it went, so every column is labelled until a person clears the output.
    One gap: `select email, lower(email) as send_to` keeps the name, so send_to is missed.
    """
    labelled, result = set(labels), {}
    for name, line in lines.items():
        private = {column for table, column in line["reads"] if (table, column) in labelled}
        if not private or name in cleared:
            continue
        lost = private - set(line["columns"])
        marked = line["columns"] if lost else [c for c in line["columns"] if c in private]
        result[name] = list(marked)
        labelled |= {(name, column) for column in marked}
    return result


# ---------- 4. Owners and the catalog ----------
def unowned(tables):
    return [name for name, facts in tables.items() if not facts["owner"]]


def catalog_page(tables, lines):
    """One short entry per table. The written part comes from `tables`, the rest from the queries."""
    private, page = spread_labels(lines, LABELS, CLEARED), []
    for name, facts in tables.items():
        sources = sorted({table for table, _ in lines[name]["reads"]})
        readers = [other for other, line in lines.items() if any(t == name for t, _ in line["reads"])]
        page += [f"## {name}", f"- owner: {facts['owner'] or 'NOBODY'}", f"- one row is: {facts['grain']}",
                 f"- promise: {facts['promise'] or 'none'}", f"- built from: {', '.join(sources)}",
                 f"- read by: {', '.join(readers) or 'people, or nobody'}",
                 f"- private columns: {', '.join(private.get(name, [])) or 'none found'}", ""]
    return "\n".join(page)


# ---------- Checks of what the lesson says ----------
def check():
    lines = lineage(QUERIES)
    assert lines["daily_sales"]["reads"] == {("clean_orders", c) for c in
                                             ("ordered_on", "city", "status", "value_pence")}
    assert readers_of(QUERIES, "customers", "city") == ["clean_orders", "marketing_list", "delivery_plan"]
    assert readers_of(QUERIES, "customers", "name") == ["marketing_list", "delivery_plan"]
    assert readers_of(QUERIES, "products", "name") == ["packing_list"]
    assert readers_of(QUERIES, "orders", "status") == ["clean_orders", "delivery_plan", "packing_list"]
    assert readers_of(QUERIES, "clean_orders", "status") == ["daily_sales", "customer_ltv", "repeat_buyers"]
    assert readers_of(QUERIES, "clean_orders", "city") == ["daily_sales"]
    assert after(lines, ["daily_sales"]) == ["finance_page"]

    assert spread_labels(lines, LABELS, {}) == {
        "clean_orders": ["customer_id"], "customer_ltv": ["customer_id"],
        "marketing_list": ["send_to", "name", "city"],
        "repeat_buyers": ["month", "customers", "orders"],
        "delivery_plan": ["order_id", "name", "city"]}
    assert set(spread_labels(lines, LABELS, {"repeat_buyers": "counts"})) == {
        "clean_orders", "customer_ltv", "marketing_list", "delivery_plan"}
    twice = {"list": {"reads": {("customers", "email")}, "columns": ["email", "send_to"]}}
    assert spread_labels(twice, LABELS, {}) == {"list": ["email"]}          # the gap: send_to is missed
    assert unowned(TABLES) == ["repeat_buyers"]
    assert list(TABLES) == list(QUERIES)

    db = shop()                                               # the sums on the finance page
    for name in ("clean_orders", "daily_sales", "finance_page"):
        db.execute(f"create table {name} as {QUERIES[name]}")
    assert dict(db.execute("select * from finance_page")) == {"London": 6700, "Leeds": 2500, "no city": 2400}
    # Two limits of the method: a join with USING hides its column, and a view shows all its columns.
    assert columns_read(db, "select o.order_id from orders o join customers c using (customer_id)") == {
        ("orders", "order_id")}
    db.execute("create view people as select customer_id, name, email from customers")
    assert ("customers", "email") in columns_read(db, "select customer_id from people")


# ---------- Commands ----------
def show_readers(target):
    table, _, column = target.partition(".")
    lines = lineage(QUERIES)
    known = {read for line in lines.values() for read in line["reads"]}
    if (table, column) not in known:
        print(f"No query that we know reads {target}. That is not proof that nobody does.")
        return
    readers = readers_of(QUERIES, table, column)
    print(f"{target} is read by:")
    for name in readers:
        print(f"  {name:16}{TABLES[name]['owner'] or 'NOBODY'}")
    print("built after those:", ", ".join(after(lines, readers)) or "nothing")


def show_labels():
    lines = lineage(QUERIES)
    before, now = spread_labels(lines, LABELS, {}), spread_labels(lines, LABELS, CLEARED)
    for name in lines:
        note = f"cleared: {CLEARED[name]}" if name in before and name not in now else ""
        print(f"{name:16}{', '.join(now.get(name, [])) or '-':32}{note}")


def show_owners():
    lines = lineage(QUERIES)
    for name in unowned(TABLES):
        print(f"{name} has no owner. Built from it: {', '.join(after(lines, [name])) or 'nothing that we know'}")


def main():
    commands = {"labels": show_labels, "owners": show_owners,
                "page": lambda: print(catalog_page(TABLES, lineage(QUERIES)))}
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "readers" and "." in args[1]:
        commands["readers"] = lambda: show_readers(args[1])
    elif len(args) != 1 or args[0] not in commands:
        sys.exit("usage: python code/lineage_lab.py readers TABLE.COLUMN | labels | owners | page")
    check()
    commands[args[0]]()


if __name__ == "__main__":
    main()
