# 3.20 SQL Models You Can Test

Reporting starts with one useful query, saved in a file. A year later there are 40, some read tables that others create, and nobody is sure in which order they must run. We will turn such a pile into something you can build with one command, test, and change without fear.

By the end you will be able to:

- turn saved queries into **models** that name each other, and let a program find the build order
- say what must be built again when one model changes
- choose between a view, a table and an incremental table
- write data tests and unit tests, and say which mistakes each kind cannot see
- compare the old and new version of a table before you replace it

**You need:** lessons [3.3](../beginner/03-joins.md), [3.4](../beginner/04-groups-and-ctes.md), [3.6](../beginner/06-writing-and-transactions.md) and [3.18](18-star-schemas.md). **Time:** about 2 hours with the lab.

The full code is in [`code/models_lab.py`](../code/models_lab.py). SQL here runs on SQLite.

## 1. The problem

Mossgate Plants has a report of paid revenue per city. Two saved queries produce it:

- `order_totals` adds up the items of each order and saves the result as a table.
- `city_sales` reads `order_totals`, looks up each customer's city, and saves the report.

On our small shop the paid orders are 100 (2900 pence), 101 (800) and 104 (3000) from Ada in London, 102 (2500) from Ben in Leeds, and 105 (2400) from a guest. So the report says London 6700, Leeds 2500, unknown 2400.

Now somebody corrects order 102. It had three pots, not two. Each pot costs 500, so the order rises from 2500 to 3000, and so should Leeds.

A colleague refreshes the two tables, but in the wrong order:

1. `city_sales` runs first. It reads the **old** `order_totals`, so Leeds is still 2500.
2. `order_totals` runs next. Order 102 is now 3000.

Both queries finished without an error, and the two tables disagree until the next refresh. Put that order in a nightly script, and the report is always one day behind.

The simple fix is a text file called `run_in_this_order.txt`. It works until someone adds a query and forgets the file. But each query already names the tables it reads, so we can find the order there.

## 2. A model is a SELECT in a file

A **model** is one SELECT statement in one file. The file name is the name of the result. A program called the **runner** adds the `CREATE TABLE`.

Here is `order_totals.sql`:

```sql
{{ config(materialized='table') }}
select o.order_id, o.customer_id, o.ordered_on, o.status,
       coalesce(sum(i.qty * i.unit_price_pence), 0) as total_pence
from {{ ref('stg_orders') }} as o
left join {{ ref('stg_items') }} as i on i.order_id = o.order_id
group by o.order_id, o.customer_id, o.ordered_on, o.status
```

The parts in double braces are for the runner, not for the database:

- `ref('stg_orders')` means "the model called stg_orders". The runner replaces it with the real table name. It also learns that `stg_orders` must be built first.
- `source('shop', 'orders')` means a raw table that somebody else loads.
- `config(...)` says how to store the result (section 4).

This is the syntax of **dbt**, a widely used tool for this job. `ref` earns its place twice. It gives us the order, and it lets the same file read a private copy of the tables on your laptop and the real ones in production. A table name typed by hand can do neither.

### Layers

Our five models are arranged in layers, and each layer has one job.

![Raw tables feed three first-layer models, then order_totals, then city_sales](../images/model-lineage.svg)

- **Staging** models (`stg_`) read one raw table each. They rename columns, fix types and tidy text such as `' Paid'` to `'paid'`. They do no joins.
- The **middle** holds business logic that several reports share, such as "the value of an order".
- **Marts** are what people open: facts, dimensions and reports.

Suppose the shop system renames `status`. If 12 queries read the raw table, 12 queries break. If only `stg_orders` reads it, you fix one line. The rule is: **a raw table is read in one place only.** Add a middle model when two others need the same logic, not before.

## 3. Finding the order

The `ref` calls draw a graph: each arrow runs from a model to the ones that read it. This is called the **lineage**. It must have no loops, because if A needs B and B needs A, neither can go first. The usual name is a **DAG**, a directed acyclic graph.

### By hand

Use the picture above.

**A build order.** `stg_orders`, `stg_items` and `dim_customer` need only raw data, so they go first, in any order. Then `order_totals`. `city_sales` is always last, because everything else leads to it.

**What must be rebuilt when `stg_items` changes?** Follow the arrows forward: `stg_items`, then `order_totals`, then `city_sales`.

Follow the arrows backward from a wrong report, and you get the list of suspects.

### In code

`parents(models)` finds each `ref('...')` with a regular expression and returns, for each model, the set of models it reads. To sort the graph, use one sentence as the rule: *before you build a model, build its parents.* That is a function that calls itself.

```python
def build_order(graph):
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
```

`path` holds the models we are in the middle of visiting. If we meet one of them again, we have walked in a circle, and the error shows it: `a -> b -> c -> a`.

Python has this sort built in, as `graphlib.TopologicalSorter`. [Lesson 3.23](23-orchestration-and-backfills.md) uses another method, which also tells us what can run at the same time.

`downstream(graph, changed)` answers the rebuild question. It walks through the models in build order and marks each one that has a marked parent.

**This lineage knows tables, not columns.** If you plan to drop `stg_orders.customer_id`, it lists every model after `stg_orders`, including those that never touch that column. To follow one column, a tool must really parse the SQL. Writing column names out in full, not `select *`, helps tools and people.

## 4. View, table or incremental

The runner must decide how to store each result. This choice is called the **materialization**.

- A **view** stores only the query. It is never out of date, but every read does all the work.
- A **table** stores the rows, as a photo taken at build time. Reading is fast, and every build does all the work.
- An **incremental table** keeps its rows and adds only new ones. You must say what "new" means, and it can miss rows for good.

A sum shows when a table pays. Suppose a query reads 5,000,000 rows, and the report is opened 40 times a day (example numbers). A view reads 40 x 5,000,000 = 200,000,000 rows a day. A table built once a night reads 5,000,000, plus the finished rows. If the report is opened less than once a day, the view is cheaper.

Start with views for staging and tables for whatever people open. Move to incremental only when a full build is too slow. The dbt docs give [the same advice](https://docs.getdbt.com/docs/build/materializations).

## 5. The runner

Before a model can run, `compile_sql` replaces `ref('x')` with `x`, `source('shop', 'orders')` with `orders`, and removes the `config` line. What is left is plain SQL. When a model misbehaves, look at this text first, because that is what the database saw.

Then we build each model inside its own transaction. For a view or a table, `build_model` drops the old version and creates the new one with `create table ... as select ...`. Both steps are in one transaction, so a query that fails leaves the old table in place. Not every database can roll back a `DROP TABLE`. There, tools build under a temporary name and swap at the end.

Two traps:

- **A model must not have the name of a raw table.** A model called `orders` would drop the shop's orders. The runner checks for this first.
- **`create table as` keeps no rules.** The primary keys and `NOT NULL` of [lesson 3.7](../beginner/07-schema-design.md) are gone, so something else must check the data. That something is a test.

## 6. Two kinds of test

### Data tests: is today's data what we expect?

A **data test** is a query that looks for bad rows in a finished table. No rows means a pass.

```python
DATA_TESTS = {
    "unique": "select {col}, count(*) from {table} where {col} is not null "
              "group by {col} having count(*) > 1",
    "not_null": "select * from {table} where {col} is null",
}
```

`unique` skips NULLs, as [dbt's version](https://docs.getdbt.com/docs/build/data-tests) does. So a key needs both tests. dbt has two more ready-made ones: `accepted_values` (the status is one of this list) and `relationships` (every `customer_id` exists in the customer table).

You can also write your own. **Reconciling** compares a report with its source. Ours adds up paid items straight from the raw tables and returns a row if `city_sales` has a different total.

A data test can only see faults that are in the data today.

### Unit tests: is the logic right?

A **unit test** ignores the real data. You type a few input rows, you type the rows you expect, and the test runs the model on your rows.

```python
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
```

Each order asks one question. Order 1 has two equal lines: are both counted, 600 + 600 = 1200? Order 2 is the plain case. Order 3 has no items: is it kept, with 0 and not NULL? You can test a case that has not happened yet. That is the strength of a unit test.

The function `unit_test` opens an empty in-memory database, creates one table for each entry in `given`, runs the compiled model, and compares the rows with a `Counter`. Lists would be wrong, because SQL gives no promise about row order. Sets would hide repeated rows, the most common bug in a join.

### One bug, followed by hand

Someone thinks a join counts lines twice, and "fixes" it with `sum(distinct i.qty * i.unit_price_pence)`.

In the small shop, order 100 has lines of 2400 and 500. They differ, so the sum is still 2900. Order 102 has 1500 and 1000, still 2500. No order has two lines of equal value, so **every number stays right** and every data test is green.

In the unit test, order 1 has 600 and 600. `distinct` keeps one of them, so the model returns 600 where we expect 1200. The bug is found before any customer orders that way.

### And one fault the other way round

Now leave the SQL alone, and let the shop system send order 100 twice. `stg_orders` has two rows with `order_id` 100. The join doubles its items, so the order counts 5800 and London's 6700 becomes 9600.

The unit tests are green, and rightly so: the logic did not change. The `unique` test on `stg_orders.order_id` finds the fault.

The reconciling test stays green too. It joins the same doubled order, so it also gets 2900 too much, and both sides agree. **A check that shares its input with the thing it checks cannot see a fault in that input.** For that you need a total from outside, such as the money received by the payment provider.

## 7. The lab: six planted bugs

The lab plants one bug at a time, builds the models, and records which checks turn red.

| Bug | What changes in the SQL |
|---|---|
| groups by item line | `i.line_no` is added to the GROUP BY of `order_totals` |
| city left empty | the `coalesce(..., 'unknown')` is removed |
| guests lost | `left join` becomes `join` in `city_sales` |
| cancelled counted | the filter on `paid` is removed |
| quantity ignored | the price is summed without `qty` |
| equal lines merged | `sum(distinct ...)` as above |

In a seventh case the SQL is fine and one raw order arrives twice.

Four checks compete: `unique` and `not_null` on every key (the baseline), the reconciling test, and the unit tests. The data is the small shop, then the generated shop with 5,000 orders.

> Run it yourself: `python code/models_lab.py`

How to read it:

- **The first line of each block has no bug,** so every check must be green. If one is red there, its other results mean nothing.
- **A red `unique` or `not_null`** means the bug changed the *shape* of the table: a repeated key or a hole.
- **Red only under `total` or `unit`** means the table looks healthy and holds wrong numbers.
- **Compare the two datasets for "equal lines merged".** If a check is green on the small shop and red on the large one, it depends on luck: the right rows must be in the data.
- **If `unique` and `not_null` catch everything,** the unit tests are not worth writing.

Nothing is sampled, so there is no range to report. We chose the bugs and wrote the unit tests knowing them. So the lab shows which *kind* of check can see which *kind* of fault, not what share of real bugs your tests will catch.

**What to test first.** Start with `unique` and `not_null` on the key of every model. Add one reconciling test for each table that shows money. Then write unit tests for `CASE` and date rules, and one for every bug that got through.

## 8. Where it breaks: late rows

Here is what changes when `order_totals` becomes incremental:

```sql
{{ config(materialized='incremental', unique_key='order_id') }}
...
{% if is_incremental() %}
where o.ordered_on > (select max(ordered_on) from {{ this }})
{% endif %}
```

`{{ this }}` is the table as it stands now. On the first build it does not exist, so the block is left out and all rows are read. `unique_key` tells the runner to replace a row with the same `order_id`.

**Follow it by hand.** After the first build the table holds orders 100 to 105, and the newest date is 12 January. Paid orders are worth 11600.

The next day order 106 arrives late: Ben, 9 January, paid, one Cactus, 800 pence. The true paid total is now 11600 + 800 = 12400.

The model asks for orders dated after 12 January. Order 106 is dated the 9th, so it is not read tonight. It will not be read tomorrow either, because the newest date only moves forward. The report stays 800 short for ever. The keys are unique and nothing is NULL. Only a total compared with the source shows the gap.

The same filter also misses a second order dated 12 January that arrives after the build. And if order 100 is cancelled later, its row keeps the word "paid".

**Fix 1: look back.** Read the last few days again each time, and let `unique_key` replace what is already there:

```sql
where o.ordered_on >= (select date(max(ordered_on), '-5 days') from {{ this }})
```

Five days before the 12th is the 7th. The build now reads orders 101 to 106, six orders to pick up one new one. It would still miss one dated the 6th. More days cost more reading and miss less, so measure how late your orders really arrive.

**Fix 2: filter on when the row changed, not when the order happened.** This also catches the late cancellation. It has a trap of its own, and that is the whole of [lesson 3.22](22-incremental-loading-and-cdc.md).

**Fix 3: build the whole table again from time to time** and compare, to see how large the error was.

Often the best fix is not to be incremental at all. If the full build is quick, a plain table has none of these problems.

## 9. Changing a model safely

You rewrite `order_totals` to make it clearer. Does it still give the same rows?

Many people compare the row count and the total. That can fail with two rows. The old table has 500 for order 1 and 700 for order 2, and the new one has 700 and 500. Both have two rows and a total of 1200, and both rows are wrong. So compare row by row, on the key, with three counts: keys only in the old table, keys only in the new one, and keys in both with a different column.

The function `compare` in the lab does this. For the third count it uses `EXCEPT`, which returns the rows of one query that do not appear in another, and which treats two NULLs as equal. A plain `old.city <> new.city` would skip every row with a NULL ([lesson 3.2](../beginner/02-tables-and-first-queries.md)). First test that the key is unique and has no NULL in both tables.

If you expected no change, all three must be 0. If you did expect one, write down which rows should differ *before* you look.

So a safe change is: build the changed models and all after them into a separate copy, test, compare with production, and only then replace it.

## 10. In production: dbt

dbt does what our runner does, and much more. All facts about dbt here were checked on 23 December 2026.

| You want | Command |
|---|---|
| Build and test everything in order | `dbt build` |
| A model and all that reads it | `dbt build --select "stg_items+"` |
| An incremental table from zero | `dbt run --full-refresh --select order_totals` |
| Only what differs from production | `dbt build --select state:modified+ --defer --state path/to/prod/artifacts` |

Here `--defer` reads unchanged parents from production.

`dbt build` follows a strict order for each model: unit tests, then the build, then data tests. If a data test fails, the models after it [are skipped](https://docs.getdbt.com/reference/commands/build). So a bad table does not reach the report. Set a test to `warn` if the build should go on.

Tests go in a YAML file next to the models:

```yaml
models:
  - name: order_totals
    columns:
      - name: order_id
        data_tests: [unique, not_null]
unit_tests:
  - name: equal_lines_are_both_counted
    model: order_totals
    given:
      - input: ref('stg_orders')
        rows:
          - {order_id: 1, status: paid}
      - input: ref('stg_items')
        rows:
          - {order_id: 1, line_no: 1, qty: 2, unit_price_pence: 300}
          - {order_id: 1, line_no: 2, qty: 2, unit_price_pence: 300}
    expect:
      rows:
        - {order_id: 1, total_pence: 1200}
```

dbt advises running [unit tests](https://docs.getdbt.com/docs/build/unit-tests) in development and in automatic checks, not in production. Their input never changes.

For large event tables, dbt's [microbatch](https://docs.getdbt.com/docs/build/incremental-microbatch) strategy replaces whole periods, by default days. Its `lookback` setting says how many earlier periods to redo. This is Fix 1, and you still choose the number.

**Which version?** The licences differ. According to the [licensing page](https://docs.getdbt.com/docs/dbt-licensing), version 1 is under the open Apache 2.0 licence. Version 2 comes in two builds: `dbt-oss`, also Apache 2.0, and `dbt`, which adds features under a proprietary licence.

**When you do not need dbt.** With five models and one author, a small runner is fine. dbt pays off when several people change the models.

### Macros and packages

The braces can do more than `ref`. A **macro** is a function that writes SQL text. If five reports turn pence into pounds, put the rule in one file, `macros/pounds.sql`:

```sql
{% macro pounds(column) %}round({{ column }} / 100.0, 2){% endmacro %}
```

A model then says `select city, {{ pounds('paid_pence') }} as paid_pounds`, and the database sees `round(paid_pence / 100.0, 2)`. Note the `100.0`. With `100`, many databases would cut off the pence (lesson 3.4), now in five reports at once. A macro spreads a mistake as well as a repair. dbt's own docs [recommend](https://docs.getdbt.com/docs/build/jinja-macros) readable SQL over clever macros, even if a few lines repeat. If you must run `dbt compile` to understand a model, the macro has cost more than it saved.

A **package** is a set of macros and tests that somebody else wrote. You name it and its version in `packages.yml`, and `dbt deps` fetches it:

```yaml
packages:
  - package: dbt-labs/dbt_utils
    version: 1.4.2
```

This one has a test we need. The key of `stg_items` is two columns, and plain `unique` looks at one:

```yaml
data_tests:
  - dbt_utils.unique_combination_of_columns:
      arguments:
        combination_of_columns: [order_id, line_no]
```

Pin the version, because a package is code that runs with the rights of your pipeline. `dbt deps` also [writes a lock file](https://docs.getdbt.com/docs/build/packages). Commit it.

### SQLMesh: a copy that costs nothing

Section 9 said: build a separate copy, compare, then replace. If you change `city_sales`, dbt can do this with `--defer`, and then normally builds it a second time in production. **SQLMesh** starts from another idea. It gives each version of a model a **fingerprint**, made from its code and its parents, and one physical table per fingerprint. What people query is only [a set of references](https://sqlmesh.readthedocs.io/en/stable/concepts/environments/) to those tables.

By hand, with our five models: you change `city_sales`. One fingerprint is new, so one table is built. Your test environment points to that table and to the four that production already uses. To release, the production name [moves to the table you tested](https://sqlmesh.readthedocs.io/en/stable/concepts/plans/). Nothing is built twice, and to go back you move the name back.

If you change `stg_items` instead, the models after it matter. SQLMesh asks whether the change is **breaking**. A new `WHERE` is: everything after it is built again. A new column is not, because nobody reads it yet.

It is open source, and has been a [Linux Foundation project](https://www.linuxfoundation.org/press/linux-foundation-welcomes-sqlmesh-project) since March 2026. dbt is what most job adverts and packages expect. Look at SQLMesh when building test copies is a large part of your bill.

### Sending results back: reverse ETL

Sometimes a mart must leave the warehouse. The mail tool wants a list of customers who spent more than £50. Copying from the warehouse into a working tool is called **reverse ETL**. It looks like one more table, but a wrong report can be corrected and a sent e-mail cannot. So:

- Send only after the data tests pass, and stop if the list is suddenly empty or twice as long.
- Write by key, so that a second run changes nothing (lesson 3.6).
- Send removals too. Someone who unsubscribed must leave the list.
- Do not load the tool's copy back as if it were a new source, or your own numbers return as evidence for themselves.

### Mistakes to avoid

**1. A table name typed by hand.** Without `ref` the runner sees no arrow. It works on your machine, where the table exists from last week. Build into an empty database now and then to find this.

**2. Tests that are always red.** Nobody will notice the next one. Fix them, set them to warn, or delete them.

## Exercises

**1. By hand.** `dim_customer` changes. What must be built again? And in how many different orders could the five models be built?

*Answer:* `dim_customer` and `city_sales`. For the order: `city_sales` is last. `stg_orders` and `stg_items` come before `order_totals`, which gives 2 ways to arrange those three. `dim_customer` can go into any of 4 places among them. 2 x 4 = 8.

**2. Predict first.** Before you run the lab, write down for each of the six bugs whether `unique` or `not_null` will see it.

*Answer:* `unique` sees the repeated `order_id` when grouping by line. `not_null` sees the empty city. The other four keep one full row per key, so neither can.

**3. Break the graph.** In `city_sales`, replace `{{ ref('order_totals') }}` with `order_totals`. What happens on an empty database, and what on one that was built yesterday?

*Answer:* our runner now builds `city_sales` before `order_totals`. On an empty database that fails, because the table does not exist. On yesterday's database it works and reports yesterday's numbers.

**4. Harder.** Change `late_lab` so the incremental model looks back five days. Then add an order dated 6 January and compare with a full rebuild again. What do you expect, and which test would have told you in production?

*Answer:* order 106 is now found, the order of 6 January is not, so `only_in_new` should count one row. The reconciling test would show it.

## Check yourself

<details>
<summary>What two things does ref() give you?</summary>

The build order, because the runner can see which models read which. And a movable name, so the same file can read a private copy or the production tables.
</details>

<details>
<summary>Why is a missing row in an incremental model worse than in a normal table?</summary>

A normal table is rebuilt from everything, so the row appears in the next build. An incremental model has already moved past that date and never looks back, unless you make it.
</details>

## Summary

- A model is one SELECT in one file. `ref` links the models, and the build order comes from those links.
- Follow the graph forward to see what a change affects, and backward to find where a wrong number came from.
- Start with views and tables. Use incremental models only when a full build costs too much, and plan for late rows.
- Data tests check today's data. Unit tests check the logic. Neither can do the other's work.
- Before you replace a table, compare old and new row by row.

**Next: [3.21 Crashes and Two People at Once](21-write-ahead-log-and-isolation.md).** Every model we built trusts COMMIT. Next we build the part of a database that keeps this promise after a power cut, and then let two buyers reach for the same fern.

## Further reading

- [dbt: best practice workflows](https://docs.getdbt.com/best-practices/best-practice-workflows). Short advice on `ref`, sources, layers and checking only what changed.
- [dbt: incremental models](https://docs.getdbt.com/docs/build/incremental-models). Read the notes on `unique_key` and NULL.
