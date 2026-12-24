"""Lesson 3.43: a checker for model files, a template, and a change with four faults. Run on 24 December 2026 with Python 3.13; the lesson quotes no results.

The models, the review comments and the change are invented. The checker reads text and knows
no SQL, so it can be fooled. Needs only Python 3.11 or newer.

    python code/standards_lab.py check
    python code/standards_lab.py review
    python code/standards_lab.py comments
    python code/standards_lab.py new weekly_sales finance "one week and city" "week, city"
"""
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import date

from lineage_lab import QUERIES
from shop_data import TINY, load_sqlite

TODAY = date(2026, 1, 13)                    # the lab's own today, so that every run gives the same result


# ---------- 1. The checker ----------
def header(text):
    """The facts in the comment lines: {"owner": ["data"], "test": [...], ...}."""
    facts = defaultdict(list)
    for name, value in re.findall(r"^-- (\w+): *(.*\S)", text, re.M):
        facts[name].append(" ".join(value.split()))
    return facts


def _key_is_tested(facts, sql):
    return bool(facts["key"]) and all(f"{test} {facts['key'][0]}" in facts["test"] for test in ("unique", "not_null"))


# name: (what the author reads, a function that is true when the rule is kept)
RULES = {
    "owner": ("name the team that owns the model", lambda facts, sql: bool(facts["owner"])),
    "grain": ("say what one row is", lambda facts, sql: bool(facts["grain"])),
    "key_test": ("name the key and test that it is unique and not null", _key_is_tested),
    "no_star": ("name the columns, no select *",
                lambda facts, sql: not re.search(r"select\s+(distinct\s+)?(\w+\.)?\*", sql, re.I)),
    "no_today": ("take the day as an argument, not from the clock",
                 lambda facts, sql: not re.search(r"\bcurrent_(date|timestamp)\b|\bnow\s*\(|'now'", sql, re.I)),
    "no_fixed_place": ("use ref or source, no production name",
                       lambda facts, sql: not re.search(r"\bprod\w*\.", sql, re.I)),
}


def check_model(text, today=TODAY):
    """The names of the broken rules. An exception needs a rule, an end date and a reason."""
    facts = header(text)
    sql = re.sub(r"--.*", "", text)
    broken = [name for name, (_, kept) in RULES.items() if not kept(facts, sql)]
    for line in facts["exception"]:
        match = re.fullmatch(r"(\w+) until (\d{4}-\d\d-\d\d) because .+", line)
        if not match or match[1] not in RULES:
            broken.append("bad_exception")
        elif match[1] in broken and date.fromisoformat(match[2]) >= today:
            broken.remove(match[1])
    return broken


def scaffold(name, owner, grain, key):
    """The text of a new model. It keeps every rule, and it does not build until `source` is replaced."""
    columns = [column.strip() for column in key.split(",")]
    key = ", ".join(columns)
    return "\n".join([
        f"-- model: {name}", f"-- owner: {owner}", f"-- grain: {grain}", f"-- key: {key}",
        f"-- test: unique {key}", f"-- test: not_null {key}",
        "select", *[f"    {column}," for column in columns], "    count(*) as source_rows",
        "from {{ ref('source') }}", f"group by {key}", ""])


# ---------- 2. Twelve small models ----------
def _model(sql, owner="data", grain="one order", key="order_id", tested=True):
    lines = [f"-- owner: {owner}"] if owner else []
    lines += [f"-- grain: {grain}"] if grain else []
    lines += [f"-- key: {key}"]
    lines += [f"-- test: unique {key}", f"-- test: not_null {key}"] if tested else []
    return "\n".join(lines + [sql])


_PAID = "select order_id, total_pence from order_totals where status = 'paid'"
_BY_CITY = {"grain": "one city", "key": "city"}
# name: (text, the planted fault or None)
MODELS = {
    "m01": (_model(_PAID, owner=None), "no owner"),
    "m02": (_model(_PAID, grain=None), "no grain"),
    "m03": (_model(_PAID, tested=False), "key not tested"),
    "m04": (_model("select o.* from order_totals o where status = 'paid'"), "select *"),
    "m05": (_model("select order_id, total_pence from order_totals where ordered_on = date('now', '-1 day')"),
            "reads the clock"),
    "m06": (_model("select order_id, total_pence from prod.order_totals"), "fixed place"),
    "m07": (_model("select c.city, sum(o.total_pence) as sales_pence from order_totals o\n"
                   "left join customers c on c.customer_id = o.customer_id\n"
                   "join payments p on p.order_id = o.order_id group by c.city", **_BY_CITY),
            "a join repeats order 100"),
    "m08": (_model("select c.city, sum(o.total_pence) as sales_pence from order_totals o\n"
                   "join customers c on c.customer_id = o.customer_id\n"
                   "where o.status = 'paid' group by c.city", **_BY_CITY), "a join loses the guest"),
    "m09": (_model("select order_id, total_pence as paid_pence from order_totals"), "counts cancelled orders"),
    "m10": (_model("select order_id, total_pence / 100 as sales_pence from order_totals where status = 'paid'"),
            "pounds under the name pence"),
    "m11": (_model("select ordered_on, count(*) as orders from order_totals group by ordered_on",
                   grain="one day", key="ordered_on"), None),
    "m12": (_model(f"with paid as (\n    {_PAID}\n)\nselect * from paid"), None),
}


def score(models):
    """(found, missed, false alarms), each a list of model names."""
    broken = {name: check_model(text) for name, (text, _) in models.items()}
    return ([n for n, (_, fault) in models.items() if fault and broken[n]],
            [n for n, (_, fault) in models.items() if fault and not broken[n]],
            [n for n, (_, fault) in models.items() if not fault and broken[n]])


# ---------- 3. A year of review comments ----------
# (what it was about, minutes that it cost both people together)
COMMENTS = ([("test that the key is unique", 30)] * 9 + [("a join repeats rows", 90)] * 5
            + [("the model reads the clock", 60)] * 3 + [("say what one row is", 20)] * 7
            + [("the name is not clear", 10)] * 10 + [("no select *", 5)] * 12)


def repeated_comments(comments):
    """[(topic, how often, hours)], most hours first."""
    minutes = defaultdict(list)
    for topic, cost in comments:
        minutes[topic].append(cost)
    return sorted(((topic, len(costs), sum(costs) / 60) for topic, costs in minutes.items()),
                  key=lambda row: -row[2])


def worth_a_check(count, minutes_each, hours_to_build, false_alarm_hours=0):
    """Hours won in the first year. Below zero the check costs more than it saves."""
    return count * minutes_each / 60 - hours_to_build - false_alarm_hours


# ---------- 4. The change under review ----------
_HEAD = "-- owner: data\n-- grain: one day and city\n-- key: ordered_on, city\n"
_HEAD += "-- test: unique ordered_on, city\n-- test: not_null ordered_on, city\n"
BEFORE = _HEAD + """select o.ordered_on,
       coalesce(c.city, 'no city') as city,
       count(*) as orders,
       sum(o.total_pence) as revenue_pence
from order_totals o
left join customers c on c.customer_id = o.customer_id
where o.status = 'paid'
group by 1, 2"""
PROPOSED = _HEAD + """select o.ordered_on,
       c.city,
       count(*) as orders,
       sum(o.total_pence) as sales_pence,
       SUM(p.amount_pence) as received_pence
from order_totals o
join customers c on c.customer_id = o.customer_id
join payments p on p.order_id = o.order_id
where o.status = 'paid'
  and o.ordered_on >= date('now', '-30 days')
group by 1, 2"""
REPAIRED = _HEAD + """with received as (
    select order_id, sum(amount_pence) as received_pence
    from payments group by order_id
)
select o.ordered_on,
       coalesce(c.city, 'no city') as city,
       count(*) as orders,
       sum(o.total_pence) as revenue_pence,
       sum(coalesce(r.received_pence, 0)) as received_pence
from order_totals o
left join customers c on c.customer_id = o.customer_id
left join received r on r.order_id = o.order_id
where o.status = 'paid'
group by 1, 2"""


def run_model(text, today=TODAY):
    """Build the model on the six orders of the tiny shop, on a day that we choose. Rows as dicts."""
    db = load_sqlite(TINY)
    db.row_factory = sqlite3.Row
    db.execute("""create table order_totals as
                  select o.order_id, o.customer_id, o.ordered_on, o.status,
                         sum(i.qty * i.unit_price_pence) as total_pence
                  from orders o join order_items i on i.order_id = o.order_id group by 1, 2, 3, 4""")
    rows = [dict(row) for row in db.execute(text.replace("'now'", f"'{today}'") + " order by 1, 2")]
    db.close()
    return rows


def finance_page(rows):
    """Lesson 3.41's finance page, reading the table that the model gives."""
    db = sqlite3.connect(":memory:")
    db.execute(f"create table daily_sales ({', '.join(rows[0])})")
    db.executemany(f"insert into daily_sales values ({', '.join('?' * len(rows[0]))})", [tuple(r.values()) for r in rows])
    try:
        return dict(db.execute(QUERIES["finance_page"]))
    finally:
        db.close()


# ---------- Checks of what the lesson says ----------
def check():
    assert score(MODELS) == (["m01", "m02", "m03", "m04", "m05", "m06"], ["m07", "m08", "m09", "m10"], ["m12"])
    new = scaffold("weekly_sales", "finance", "one week and city", "week,city")
    assert check_model(new) == [] and header(new)["grain"] == ["one week and city"]
    star = MODELS["m12"][0]
    assert check_model("-- exception: no_star until 2026-03-01 because the columns are named above\n" + star) == []
    assert check_model("-- exception: no_star until 2026-01-12 because the columns are named above\n" + star) == ["no_star"]
    assert check_model("-- exception: no_star\n" + star) == ["no_star", "bad_exception"]
    assert check_model("-- owner: data\nselect count(*) from t -- select *") == ["grain", "key_test"]

    assert repeated_comments(COMMENTS)[:2] == [("a join repeats rows", 5, 7.5), ("test that the key is unique", 9, 4.5)]
    assert worth_a_check(9, 30, 3) == 1.5 and worth_a_check(6, 30, 3) == 0
    assert worth_a_check(9, 30, 3, 2.5) == -1 and round(worth_a_check(14, 20, 6), 1) == -1.3

    old, proposed, repaired = run_model(BEFORE), run_model(PROPOSED), run_model(REPAIRED)
    assert [tuple(row.values()) for row in old] == [
        ("2026-01-05", "London", 1, 2900), ("2026-01-07", "Leeds", 1, 2500), ("2026-01-07", "London", 1, 800),
        ("2026-01-12", "London", 1, 3000), ("2026-01-12", "no city", 1, 2400)]
    assert tuple(proposed[0].values()) == ("2026-01-05", "London", 2, 5800, 2900) and len(proposed) == 4
    assert sum(row["sales_pence"] for row in proposed) == 12100 == 11600 + 2900 - 2400
    assert [{k: v for k, v in row.items() if k != "received_pence"} for row in repaired] == old
    assert sum(row["received_pence"] for row in repaired) == 11600
    assert "2026-01-05" in {row["ordered_on"] for row in run_model(PROPOSED, date(2026, 2, 4))}
    assert "2026-01-05" not in {row["ordered_on"] for row in run_model(PROPOSED, date(2026, 2, 5))}
    assert run_model(PROPOSED, date(2026, 3, 1)) == []
    assert finance_page(old) == finance_page(repaired) == {"London": 6700, "Leeds": 2500, "no city": 2400}
    try:
        finance_page(proposed)
        raise AssertionError("the finance page should not find its column")
    except sqlite3.OperationalError as error:
        assert "revenue_pence" in str(error)
    assert check_model(PROPOSED) == ["no_today"] and check_model(REPAIRED) == []


# ---------- Commands ----------
def show_check():
    for name, (text, fault) in MODELS.items():
        print(f"{name}  planted: {fault or 'nothing':30}checker: {', '.join(check_model(text)) or '-'}")
    found, missed, false_alarms = score(MODELS)
    print(f"\n{len(found)} found, {len(missed)} missed, {len(false_alarms)} false alarms")
    for name, (message, _) in RULES.items():
        print(f"  {name}: {message}")


def show_review():
    for title, text in (("before", BEFORE), ("proposed", PROPOSED), ("repaired", REPAIRED)):
        rows = run_model(text)
        print(f"\n{title}, run on {TODAY}. The checker says: {', '.join(check_model(text)) or 'nothing'}")
        print("  " + "".join(f"{column:>16}" for column in rows[0]))
        for row in rows:
            print("  " + "".join(f"{value!s:>16}" for value in row.values()))
        try:
            print("  finance page:", finance_page(rows))
        except sqlite3.OperationalError as error:
            print("  finance page fails:", error)


def show_comments():
    for topic, count, hours in repeated_comments(COMMENTS):
        print(f"{topic:32}{count:>3} times {hours:>5.1f} hours")


def main():
    commands = {"check": show_check, "review": show_review, "comments": show_comments}
    args = sys.argv[1:]
    if len(args) == 5 and args[0] == "new":
        commands["new"] = lambda: print(scaffold(*args[1:]), end="")
    elif len(args) != 1 or args[0] not in commands:
        sys.exit("usage: python code/standards_lab.py check | review | comments | new NAME OWNER GRAIN KEY")
    check()
    commands[args[0]]()


if __name__ == "__main__":
    main()
