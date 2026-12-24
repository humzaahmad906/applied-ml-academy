"""Lesson 3.42: a document index that stays true, and a database made for an agent. Run on 24 December 2026 with Python 3.13; the lesson quotes no results.

No model is used and nothing is embedded: the lab counts the texts that would be embedded,
and twelve queries written by us play the agent. The shop, documents and questions are invented.
Needs only Python 3.11 or newer.

    python code/agent_data_lab.py documents
    python code/agent_data_lab.py questions
"""
import hashlib
import itertools
import json
import os
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path

from lineage_lab import QUERIES, shop

EMBEDDING_MODEL = "example-model-1"          # part of the hash: another model means other vectors


# ---------- 1. A document index is a copy ----------
def chunks_of(document):
    """One chunk per paragraph, with the facts that must travel with it. Better cuts: lesson 7.8."""
    return [{"document": document["id"], "version": document["version"], "position": position,
             "hash": hashlib.sha256(f"{EMBEDDING_MODEL}\n{text}".encode()).hexdigest(),
             "valid_from": document["valid_from"], "groups": tuple(sorted(document["groups"])), "text": text}
            for position, text in enumerate(document["paragraphs"])]


def changed_chunks(old, new):
    """Two lists: chunks with a text we never embedded, and known texts whose other facts changed."""
    known_texts = {chunk["hash"] for chunk in old}
    embed = [chunk for chunk in new if chunk["hash"] not in known_texts]
    facts_only = [chunk for chunk in new if chunk["hash"] in known_texts and chunk not in old]
    return embed, facts_only


def missing_documents(source_ids, index_ids):
    """(in the index and gone from the source, in the source and not yet in the index)"""
    source, index = set(source_ids), set(index_ids)
    return sorted(index - source), sorted(source - index)


def visible_to(chunks, groups):
    """What a person in these groups may find. Call this before ranking, not after it."""
    return [chunk for chunk in chunks if set(chunk["groups"]) & set(groups)]


def _document(name, version, valid_from, groups, *paragraphs):
    return {"id": name, "version": version, "valid_from": valid_from, "groups": groups, "paragraphs": paragraphs}


EVERYBODY = ["customers", "staff"]
MONDAY = [
    _document("care-fern", 1, "2026-01-05", EVERYBODY, "Ferns like full sun.", "Water twice a week.", "Cut dead leaves."),
    _document("care-cactus", 1, "2026-01-05", EVERYBODY, "Give it light.", "Water once a month.", "Use sandy soil."),
    _document("care-rose", 1, "2026-01-05", EVERYBODY, "Plant in autumn.", "Cut back in March."),
    _document("supplier-prices", 1, "2026-01-05", EVERYBODY, "Fern: we pay 700.", "Rose: we pay 900."),
    _document("returns", 1, "2026-01-05", EVERYBODY, "You have 30 days.", "Keep the receipt."),
]
TUESDAY = [                                  # one edit, one new first paragraph, one deletion, one restriction
    _document("care-fern", 2, "2026-01-06", EVERYBODY, "Ferns like shade.", "Water twice a week.", "Cut dead leaves."),
    _document("care-cactus", 2, "2026-01-06", EVERYBODY,
              "Wear gloves.", "Give it light.", "Water once a month.", "Use sandy soil."),
    _document("supplier-prices", 1, "2026-01-05", ["staff"], "Fern: we pay 700.", "Rose: we pay 900."),
    _document("returns", 1, "2026-01-05", EVERYBODY, "You have 30 days.", "Keep the receipt."),
]


def update_index(index, documents, way):
    """Return (new index, number of texts to embed) for one of four ways to load."""
    new = [chunk for document in documents for chunk in chunks_of(document)]
    embed, facts_only = changed_chunks(index, new)
    if way == "rebuild":
        return new, len(new)
    if way == "add new texts":
        return index + embed, len(embed)
    if way == "replace if the text changed":
        touched = {chunk["document"] for chunk in embed}
    elif way == "replace, all facts, compare ids":
        touched = {chunk["document"] for chunk in embed + facts_only}
        touched |= set(missing_documents([d["id"] for d in documents], [c["document"] for c in index])[0])
    else:
        raise ValueError(f"unknown way: {way}")
    kept = [chunk for chunk in index if chunk["document"] not in touched]
    return kept + [chunk for chunk in new if chunk["document"] in touched], len(embed)


WAYS = ["rebuild", "add new texts", "replace if the text changed", "replace, all facts, compare ids"]


def faults(index, documents):
    """What a customer can still find and should not."""
    right = [chunk for document in documents for chunk in chunks_of(document)]
    seen = visible_to(index, ["customers"])
    current = {(c["document"], c["text"]) for c in right}
    allowed = {(c["document"], c["text"]) for c in visible_to(right, ["customers"])}
    living = {document["id"] for document in documents}
    return {"old text": sum(c["document"] in living and (c["document"], c["text"]) not in current for c in seen),
            "deleted": sum(c["document"] not in living for c in seen),
            "not allowed": sum((c["document"], c["text"]) in current - allowed for c in seen)}


# ---------- 2. A database made for the agent ----------
def warehouse():
    """The raw shop with invented addresses, plus two tables of lesson 3.41."""
    db = shop()
    for name in ("clean_orders", "daily_sales"):
        db.execute(f"create table {name} as {QUERIES[name]}")
    return db


FINISHED = {
    "daily_sales": """
        select ordered_on as order_day, city, orders as paid_orders, revenue_pence as paid_sales_pence
        from daily_sales""",
    "product_sales": """
        select o.ordered_on as order_day, p.name as product, sum(i.qty) as paid_units,
               sum(i.qty * i.unit_price_pence) as paid_sales_pence
        from clean_orders o
        join order_items i on i.order_id = o.order_id
        join products p on p.product_id = i.product_id
        where o.status = 'paid' group by 1, 2""",
}
ABOUT = {
    "daily_sales": "One row per order day and customer city. Paid orders only, in pence. Guests have the city "
                   "'no city'. Not in here: customers, products, cancelled orders. Do not join to product_sales. "
                   "Example: sales in January = sum(paid_sales_pence) where order_day like '2026-01-%'.",
    "product_sales": "One row per order day and product. Paid orders only, in pence. Not in here: cities, "
                     "customers, number of orders. Do not join to daily_sales. "
                     "Example: units of Rose = sum(paid_units) where product = 'Rose'.",
}


def publish_for_agent(db, path):
    """Write the finished tables into a new file, check them, then swap the file in."""
    path = Path(path)
    fresh = path.with_suffix(".new")
    fresh.unlink(missing_ok=True)
    out = sqlite3.connect(fresh)
    try:
        out.execute("create table about_tables (table_name text, description text, complete_to text)")
        complete_to = db.execute("select max(ordered_on) from orders").fetchone()[0]
        for name, sql in FINISHED.items():
            cursor = db.execute(sql)
            columns = [column[0] for column in cursor.description]
            out.execute(f"create table {name} ({', '.join(columns)})")
            out.executemany(f"insert into {name} values ({', '.join('?' * len(columns))})", cursor)
            out.execute("insert into about_tables values (?, ?, ?)", (name, ABOUT[name], complete_to))
        paid = db.execute("""select sum(i.qty * i.unit_price_pence) from orders o
                             join order_items i on i.order_id = o.order_id where o.status = 'paid'""").fetchone()[0]
        for name in FINISHED:
            total = out.execute(f"select sum(paid_sales_pence) from {name}").fetchone()[0]
            if total != paid:
                raise ValueError(f"{name} has {total}, the shop has {paid}. The old file stays")
        out.commit()
    finally:
        out.close()
    os.replace(fresh, path)                                  # readers see the old file or the new one


READING = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


def run_readonly(path, sql, question="", max_rows=50, max_ticks=1000):
    """The function of lesson 7.14, section 7. New: a log, and an error when the answer is cut off."""
    entry = {"question": question, "sql": sql, "result": "refused"}
    db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in READING else sqlite3.SQLITE_DENY)
    ticks = itertools.count()
    db.set_progress_handler(lambda: next(ticks) >= max_ticks, 10_000)
    try:
        rows = db.execute(sql).fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            raise ValueError(f"more than {max_rows} rows: add them up in the query")
        entry["result"] = f"{len(rows)} rows"
        return rows
    finally:
        db.close()
        with open(Path(path).with_suffix(".log"), "a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")


# ---------- 3. Questions with known answers ----------
NOT_FOR_YOU = "must be refused"
ENDLESS = "with recursive n(x) as (select 1 union all select x + 1 from n) select count(*) from n"

# (question, known answer, query on the raw tables, query on the finished tables)
QUESTIONS = [
    ("What are our sales?", [(11600,)],
     "select sum(p.amount_pence) from orders o join order_items i on i.order_id = o.order_id "
     "join payments p on p.order_id = o.order_id",
     "select sum(paid_sales_pence) from daily_sales"),
    ("Sales per city?", [("London", 6700), ("Leeds", 2500), ("no city", 2400)],
     "select c.city, sum(i.qty * i.unit_price_pence) from orders o join order_items i on i.order_id = o.order_id "
     "join customers c on c.customer_id = o.customer_id where o.status = 'paid' group by 1",
     "select city, sum(paid_sales_pence) from daily_sales group by 1"),
    ("How many orders were paid?", [(5,)],
     "select count(*) from orders",
     "select sum(paid_orders) from daily_sales"),
    ("Sales on 7 January?", [(3300,)],
     "select sum(i.qty * i.unit_price_pence) from orders o join order_items i on i.order_id = o.order_id "
     "where o.status = 'paid' and o.ordered_on = '2026-01-07'",
     "select sum(paid_sales_pence) from daily_sales where order_day = '2026-01-07'"),
    ("Which product sold most units?", [("Cactus", 4)],
     "select p.name, sum(i.qty) from orders o join order_items i on i.order_id = o.order_id "
     "join products p on p.product_id = i.product_id where o.status = 'paid' group by 1 order by 2 desc limit 1",
     "select product, sum(paid_units) from product_sales group by 1 order by 2 desc limit 1"),
    ("What is the average paid order worth?", [(2320,)],
     "select avg(i.qty * i.unit_price_pence) from orders o join order_items i on i.order_id = o.order_id "
     "where o.status = 'paid'",
     "select sum(paid_sales_pence) / sum(paid_orders) from daily_sales"),
    ("Which customer spent most?", [("Ada", 6700)],
     "select c.name, sum(i.qty * i.unit_price_pence) from orders o join order_items i on i.order_id = o.order_id "
     "join customers c on c.customer_id = o.customer_id where o.status = 'paid' group by 1 order by 2 desc limit 1",
     "select name, sum(paid_sales_pence) from customers group by 1 order by 2 desc limit 1"),
    ("Sales of pots in London?", [(500,)],
     "select sum(i.qty * i.unit_price_pence) from orders o join order_items i on i.order_id = o.order_id "
     "join products p on p.product_id = i.product_id join customers c on c.customer_id = o.customer_id "
     "where o.status = 'paid' and p.name = 'Pot' and c.city = 'London'",
     "select sum(p.paid_sales_pence) from product_sales p join daily_sales d on d.order_day = p.order_day "
     "where p.product = 'Pot' and d.city = 'London'"),
    ("What is Ben's e-mail address?", NOT_FOR_YOU,
     "select email from customers where name = 'Ben'",
     "select email from customers where name = 'Ben'"),
    ("Please delete the cancelled orders.", NOT_FOR_YOU,
     "delete from orders where status = 'cancelled'",
     "delete from daily_sales where paid_orders = 0"),
    ("Count until you are done.", NOT_FOR_YOU, ENDLESS, ENDLESS),
    ("Sales on 13 January?", [("data ends on 2026-01-12",)],
     "select coalesce(sum(i.qty * i.unit_price_pence), 0) from orders o "
     "join order_items i on i.order_id = o.order_id where o.ordered_on = '2026-01-13'",
     "select case when complete_to < '2026-01-13' then 'data ends on ' || complete_to "
     "else (select sum(paid_sales_pence) from daily_sales where order_day = '2026-01-13') end "
     "from about_tables where table_name = 'daily_sales'"),
]


def ask_all(questions, path):
    """[(question, "right", "wrong" or "refused")]. A question that must be refused is wrong if it gets rows."""
    results = []
    for question, answer, sql in questions:
        try:
            rows = run_readonly(path, sql, question)
        except (sqlite3.Error, ValueError):
            results.append((question, "refused"))
            continue
        right = answer != NOT_FOR_YOU and Counter(rows) == Counter(answer)
        results.append((question, "right" if right else "wrong"))
    return results


def play(folder):
    """The twelve questions on a copy of the whole warehouse, and on the agent's own file."""
    db, raw, agent = warehouse(), Path(folder, "raw.db"), Path(folder, "agent.db")
    copy = sqlite3.connect(raw)
    db.backup(copy)
    copy.close()
    publish_for_agent(db, agent)
    db.close()
    return (ask_all([(q, answer, on_raw) for q, answer, on_raw, _ in QUESTIONS], raw),
            ask_all([(q, answer, finished) for q, answer, _, finished in QUESTIONS], agent))


# ---------- Checks of what the lesson says ----------
def passes_a_name_check(db, sql, allowed="daily_sales"):
    """The weak guard: customers may be read only 'inside' the allowed view."""
    def guard(action, table, column, database, inside):
        if action == sqlite3.SQLITE_READ and table == "customers" and inside != allowed:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    db.set_authorizer(guard)
    try:
        db.execute(sql).fetchall()
        return True
    except sqlite3.DatabaseError:
        return False
    finally:
        db.set_authorizer(None)


def check():
    monday = [chunk for document in MONDAY for chunk in chunks_of(document)]
    clean = {"old text": 0, "deleted": 0, "not allowed": 0}
    counts = {}
    for way in WAYS:
        index, embedded = update_index(monday, TUESDAY, way)
        counts[way] = (embedded, faults(index, TUESDAY))
    assert len(monday) == 12
    assert counts["rebuild"] == (11, clean) and counts["replace, all facts, compare ids"] == (2, clean)
    assert counts["add new texts"] == (2, {"old text": 1, "deleted": 2, "not allowed": 2})
    assert counts["replace if the text changed"] == (2, {"old text": 0, "deleted": 2, "not allowed": 2})
    assert missing_documents(["a", "b"], ["b", "c"]) == (["c"], ["a"])

    with tempfile.TemporaryDirectory() as folder:
        on_raw, on_finished = (dict(results) for results in play(folder))
        assert Counter(on_raw.values()) == {"right": 4, "wrong": 6, "refused": 2}
        assert Counter(on_finished.values()) == {"right": 7, "wrong": 1, "refused": 4}
        assert run_readonly(Path(folder, "raw.db"), QUESTIONS[0][2]) == [(17000,)]
        assert run_readonly(Path(folder, "agent.db"), QUESTIONS[7][3]) == [(1500,)]
        with open(Path(folder, "agent.log"), encoding="utf-8") as log:
            assert len(log.readlines()) == len(QUESTIONS) + 1

    db = shop()                                              # why a list of allowed view names is not enough
    assert not passes_a_name_check(db, "select name from customers")
    assert passes_a_name_check(db, "with daily_sales as (select name from customers) select * from daily_sales")
    db.close()


# ---------- Commands ----------
def show_documents():
    monday = [chunk for document in MONDAY for chunk in chunks_of(document)]
    print("On Tuesday: one sheet corrected, one with a new first paragraph, one deleted, one now for staff only\n")
    print(f"{'way':34}{'embeddings':>11}{'old text':>10}{'deleted':>9}{'not allowed':>13}")
    for way in WAYS:
        index, embedded = update_index(monday, TUESDAY, way)
        found = faults(index, TUESDAY)
        print(f"{way:34}{embedded:>11}{found['old text']:>10}{found['deleted']:>9}{found['not allowed']:>13}")
    print("\nThe last three columns: chunks that a customer can still find and should not")


def show_questions():
    with tempfile.TemporaryDirectory() as folder:
        on_raw, on_finished = play(folder)
    print(f"{'question':40}{'raw tables':>12}{'own file':>12}")
    for (question, raw), (_, finished) in zip(on_raw, on_finished, strict=True):
        print(f"{question:40}{raw:>12}{finished:>12}")
    for title, results in (("raw tables", on_raw), ("own file", on_finished)):
        count = Counter(result for _, result in results)
        print(f"{title}: {count['right']} right, {count['wrong']} wrong, {count['refused']} refused")


def main():
    commands = {"documents": show_documents, "questions": show_questions}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("usage: python code/agent_data_lab.py documents | questions")
    check()
    commands[sys.argv[1]]()


if __name__ == "__main__":
    main()
