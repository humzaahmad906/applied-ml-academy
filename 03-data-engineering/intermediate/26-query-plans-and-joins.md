# 3.26 How a Query Runs: Plans and Joins

SQL says *what* you want. It does not say how to get it. Between your query and the answer, the database makes a list of steps, called a **query plan**. One query can have many possible plans. All are correct, but the amount of work can differ enormously.

You do not write the plan. But when a query is slow, the plan usually shows why. This lesson teaches you to read one, and to see why the database chose it.

By the end you will be able to:

- write the three join algorithms and count their steps
- say which join fits which sizes, orders and indexes
- estimate how many rows a filter will keep, and see when that estimate is wrong
- read a plan from SQLite and DuckDB

**You need:** [3.3](../beginner/03-joins.md) for what a join returns, and [3.25](25-b-tree-indexes.md) for indexes and counting pages. **Time:** about 2 hours with the lab.

The script is [`code/join_algorithms_lab.py`](../code/join_algorithms_lab.py). It needs only Python. One part also uses DuckDB, and is skipped if you do not have it.

## 1. The problem

```sql
SELECT c.name, o.order_id
FROM orders AS o
JOIN customers AS c ON c.customer_id = o.customer_id;
```

The simplest way to run this is two loops. For every customer, look at every order, and keep the pairs that match. This is a **nested loop join**.

On our tiny shop, with 4 customers and 6 orders, that is $4 \times 6 = 24$ comparisons. Nobody will notice. Now let the shop grow:

| Customers | Orders | Comparisons |
|---|---|---|
| 4 | 6 | 24 |
| 500 | 5,000 | 2,500,000 |
| 100,000 | 10,000,000 | 1,000,000,000,000 |

Suppose a machine makes 10 million comparisons per second (an example speed). The second row takes a quarter of a second, so the test passes. The third takes 100,000 seconds, which is more than a day.

The two sizes are multiplied. That is why the same join can be fine on test data and hopeless on real data.

## 2. Hash join: remember one side

Better: put the customers in a dictionary once, then look up each order's customer directly.

1. **Build:** read one table and put its rows in a hash table, by the join key.
2. **Probe:** read the other table. For each row, look up its key.

```python
def hash_join(build, probe, key):
    """Put the build side, which should be the smaller one, in a dictionary."""
    pairs, steps = [], {"inserts": 0, "lookups": 0}
    table = defaultdict(list)
    for a in build:
        if a[key] is not None:
            steps["inserts"] += 1
            table[a[key]].append(a)
    for b in probe:
        if b[key] is not None:
            steps["lookups"] += 1
            for a in table.get(b[key], ()):
                pairs.append((a, b))
    return pairs, steps
```

**By hand, on the tiny shop.** Build on customers 1, 2, 3 and 4: 4 inserts. The orders belong to customers 1, 1, 2, 3, 1 and NULL. NULL equals nothing in SQL, so the guest order cannot match and is skipped: 5 lookups. Each finds one customer, so 5 rows come out.

That is 9 steps instead of 24. With 500 customers and 5,000 orders it is about $500 + 5{,}000 = 5{,}500$ steps instead of 2,500,000. The sizes are now *added*, not multiplied.

Three details in the code matter:

- **Each key holds a list.** If two build rows share a key, both must come out. A plain dictionary would keep only the last one and lose rows without an error.
- **`None` is skipped on purpose.** In Python `None == None` is true. In SQL, NULL = NULL is not.
- **Build on the smaller side.** The hash table must stay in memory, while the probe side can flow past one row at a time.

The weak point is the condition. Hashing finds *equal* keys. For `ON o.ordered_on >= p.starts_on`, a hash table is no help.

## 3. Merge join: sort, then walk

If both tables are sorted by the key, you can put one finger on each and walk down.

- If the left key is smaller, move the left finger.
- If the right key is smaller, move the right finger.
- If they are equal, output the matching pairs and move both past that key.

**By hand.** Without the NULL, the sorted keys are:

| Customers | 1 | 2 | 3 | 4 | |
|---|---|---|---|---|---|
| **Orders** | 1 | 1 | 1 | 2 | 3 |

Compare 1 with 1: equal, so customer 1 goes with all three of their orders. Both fingers move past 1. Compare 2 with 2: one pair. Compare 3 with 3: one pair. The orders are finished, so stop. Customer 4 is never looked at. Five rows again, after 3 comparisons of keys (plus the small walks to find the end of each group).

The walk is very cheap. The cost is in the sorting. If the data already arrives in order, for example from a B-tree index, that cost is gone.

**An easy bug** comes with repeated keys on *both* sides. If the left has key 1 twice and the right has it three times, the join must give $2 \times 3 = 6$ rows. Moving one finger after each match gives fewer. So the code first finds the end of both groups, then pairs everything in them:

```python
i_end, j_end = i, j
while i_end < len(left) and left[i_end][key] == a:
    i_end += 1
while j_end < len(right) and right[j_end][key] == a:
    j_end += 1
pairs += [(x, y) for x in left[i:i_end] for y in right[j:j_end]]
i, j = i_end, j_end
```

The nested loop is slow, but too simple to be wrong, so we test the others against it. `check_joins` makes hundreds of small random tables with few different keys, so that repeats and NULLs are common, and asks whether all joins return the same rows, repeats included. The order may differ. SQL promises no order without `ORDER BY`.

## 4. The nested loop comes back

With an **index** on the inner table, the nested loop is often the best join. For each outer row, do not scan the inner table. Go down its B-tree. Take the sizes from lesson 3.25: 10,000,000 customers on 200,000 pages, and 5 page reads to find one customer by id.

- **Join the 3,000 orders of today.** Index lookups: $3{,}000 \times 5 = 15{,}000$ pages. A hash join must read all customers first: 200,000 pages. The index wins.
- **Join the 5,000,000 orders of the year.** Index lookups: 25,000,000 pages. The hash join still reads 200,000 pages of customers. The hash join wins by far.

(Both plans must also read the orders, so we leave that out.) They are equal at $200{,}000 / 5 = 40{,}000$ orders. Below that use the index, above it use the hash table. As in lesson 3.25, an index is for *few* rows.

| Join | Good when | Bad when |
|---|---|---|
| Nested loop, no index | One side has a handful of rows, or the condition is not an equality | Both sides are large |
| Nested loop with an index | Few outer rows, an index on the inner key | Many outer rows |
| Hash join | Large tables, equal keys, no useful order | The smaller side does not fit in memory |
| Merge join | Both sides already sorted, or the output must be sorted | Sorting is needed only for the join |

### When the hash table does not fit

Suppose the build side is 10 GB and we may use 1 GB of memory. The way out is to cut both tables into pieces *by the hash of the key*, and write the pieces to disk. Equal keys always land in the same piece number, so we can join piece 1 with piece 1, then 2 with 2, and forget each hash table when it is done.

On the tiny shop, with key mod 2: piece 1 gets customers 1 and 3 and orders of customers 1, 1, 1, 3. Piece 0 gets customers 2 and 4 and the order of customer 2. No match can cross pieces, and we never hold more than 2 customers instead of 4.

For our 10 GB we need at least 10 pieces, and more in practice, because pieces are never equal. With 16, an average piece is 0.625 GB. The price: every row is read, written and read again, which is about three times the disk work. So a query can suddenly become much slower when a table grows just past the memory limit.

One thing cannot be repaired this way. If a single key has most of the rows, they all go to one piece. That is called **skew**. Both ideas return when the pieces are machines, in lesson [3.29](29-warehouses-and-clusters.md).

## 5. How the database chooses

Two parts of the database do the work. The **planner** (or optimiser) compares possible plans and picks one. The **executor** runs it. The planner has three questions.

**1. Where can the filters go?** Take this query:

```sql
SELECT o.order_id
FROM orders AS o
JOIN customers AS c ON c.customer_id = o.customer_id
WHERE c.city = 'London' AND o.status = 'paid';
```

Read literally, it joins everything and then filters. The planner moves each filter down to its own table. This is called **predicate pushdown**.

![The same query with the filters after the join and before it](../images/filter-pushdown.svg)

On the tiny shop, filtering late means 4 inserts and 5 lookups, then 5 joined rows to check. Filtering early means 2 inserts (Ada and Chloe) and 4 lookups (the paid orders, without the guest). Both give orders 100, 101 and 104. On a real table the early filter can save most of the work, and for a store that keeps data by column it can avoid reading it at all.

The planner may do this only when the answer stays the same. With a `LEFT JOIN`, a condition on the right-hand table means different things in `ON` and in `WHERE`, as lesson [3.3](../beginner/03-joins.md) showed. Be as careful when you rewrite a query by hand.

**2. In which order do we join?** For inner joins, the order does not change the answer, only the size of the results in between. Joining 10 tables one after another gives $10! = 3{,}628{,}800$ orders. Planners search cleverly, and above some number of tables they stop looking at everything. DuckDB, for example, switches to an approximate method [at 12 tables by default](https://duckdb.org/docs/2.0/guides/performance/join_operations.html) (checked 23 December 2026).

**3. Which algorithm for each step?** This is the table in section 4.

To answer 2 and 3, the planner needs a cost for each plan. We calculated such costs in section 4, from row counts such as 3,000 and 5,000,000 orders. The planner needs these counts **before** it runs the query. It has to guess.

## 6. Guessing the number of rows

The database keeps a small summary of each table, its **statistics**: the number of rows, how many different values a column has, and often the most common values. From these it makes an estimate.

**One filter.** If a column has $d$ different values and we assume that they are equally common, `column = value` keeps about $1/d$ of the rows. With 10 depots, `depot = 3` keeps about 0.1.

**Two filters.** Assume that they have nothing to do with each other, and multiply the shares.

**A join on a key.** If each order has one customer, joining keeps about one row per order.

The second rule is the dangerous one. The shop sends parcels from 10 depots, and each depot lies in its own region. Somebody writes, to be safe:

```sql
WHERE depot = 3 AND region = 103
```

The planner calculates $0.1 \times 0.1 = 0.01$. But every parcel from depot 3 *is* in region 103. The second filter removes nothing, and the truth is $0.1$. The estimate is ten times too low.

**Why it matters.** Say there are 1,000,000 parcels, and we join the ones we keep to the 10,000,000 customers of section 4.

| | Rows kept | Index plan, 5 pages each | Hash plan |
|---|---|---|---|
| The planner believes | 10,000 | 50,000 pages | 200,000 pages |
| The truth | 100,000 | 500,000 pages | 200,000 pages |

The planner picks the index plan because 50,000 is less than 200,000. In reality that plan costs 500,000, which is 2.5 times the other one. Only one assumption was wrong.

In a longer query the errors multiply. Three such mistakes, each 10 times too low, make the last estimate 1,000 times too low. A well-known study, [*How Good Are Query Optimizers, Really?*](https://www.vldb.org/pvldb/vol9/p204-leis.pdf), tested several database systems on real data. It found that all of their estimators routinely produce large errors, and that these matter much more than errors in the cost formulas.

What you can do about it:

- **Refresh the statistics** after a large load. The command is `ANALYZE` in SQLite and Postgres.
- **Remove the filter that adds nothing.** Here, `region = 103` only confuses the planner.
- **Tell the database that columns belong together.** In Postgres, [`CREATE STATISTICS`](https://www.postgresql.org/docs/current/planner-stats.html) does this. In SQLite, an index on both columns gives `ANALYZE` a place to count them together.
- **Split the query.** Save a middle result in a temporary table, so the next step is planned on real counts.

## 7. Reading a plan

A plan is a tree. Data starts at the leaves, which read tables, and flows up. Most databases print the last step first, so read from the inside out. Ask four questions:

1. How is each table read: a full scan, or an index?
2. Which join is used, and which side is the build side or the inner side?
3. Where are the filters: at the scan, or late?
4. Where do the **estimated** and the **real** row counts first differ a lot? Start there. Everything above that point was planned on a wrong number.

### SQLite

SQLite runs [every join as nested loops](https://www.sqlite.org/optoverview.html#joins). `EXPLAIN QUERY PLAN` gives one line per table, and the first line is the outer loop. `SCAN` followed by `SEARCH` is a nested loop with an index. Two `SCAN` lines are the bad case from section 1.

If there is no index on the inner table, SQLite may build one just for this query. The plan then says `AUTOMATIC`. The documentation calls this [almost the same thing as a hash join](https://www.sqlite.org/optoverview.html#hash_joins), with a B-tree in place of the hash table. If you see it in a query you run often, create the real index, because the automatic one is thrown away each time. You may also see a `BLOOM FILTER` line. That is a small structure that can quickly say "this key is certainly not here".

### DuckDB

DuckDB is made for analysis, and hash joins are its normal tool. It has two commands:

```sql
EXPLAIN         SELECT ...;   -- the plan with estimated rows, without running it
EXPLAIN ANALYZE SELECT ...;   -- runs the query: real rows and time for each step
```

In the first, estimated rows are [marked with `~`](https://duckdb.org/docs/2.0/guides/meta/explain.html). Put the two next to each other and compare them step by step. The times in [`EXPLAIN ANALYZE`](https://duckdb.org/docs/2.0/guides/meta/explain_analyze.html) are added up over all threads, so together they can be more than the time you waited.

When a hash table or a sort does not fit in memory, DuckDB [spills to disk](https://duckdb.org/docs/2.0/guides/performance/how_to_tune_workloads.html), which is the idea of section 4. A query with several such steps can still run out of memory.

### Postgres

Postgres can use all three joins. `EXPLAIN ANALYZE` prints estimated and real rows on the same line, which makes question 4 easy. There is one trap: for a step that runs many times, the real rows are an [average per run](https://www.postgresql.org/docs/current/using-explain.html), so multiply them by `loops`. And because it really runs the query, put an `UPDATE` or `DELETE` in a transaction and roll it back.

## 8. The lab

```bash
cd 03-data-engineering
pip install duckdb          # optional
python code/join_algorithms_lab.py
```

**Steps.** The script first checks that all joins agree on random tables. Then it counts steps on the tiny shop, where you can compare with the sums above, and on 500 customers and 5,000 orders. The number of rows must be the same for all three. The lookups will be a little under 5,000. Which orders are missing, and why?

**SQLite plans.** It shows the plan for the join from section 1 in four situations: without indexes, without indexes and with automatic ones forbidden, with both join columns indexed, and with a filter for one customer. For each, say which table is the outer loop and how many times the inner step runs. The order can change once the indexes exist, because SQLite may swap the tables of an inner join.

**Two filters.** It builds 100,000 parcels with depots and regions as in section 6. It then compares the two shares multiplied with the true share. Finally it prints what `ANALYZE` stored in `sqlite_stat1`: the [number of rows, then the average number of rows](https://www.sqlite.org/fileformat2.html#stat1tab) for one value of the first column, then for one pair of the first two. Compare the index on both columns with the two single ones. Which of the three could have told the planner the truth?

**DuckDB.** It runs both commands on the London-style query, with Leeds as the city. Find the two filters and check whether they sit at the scans. Then find the step with the largest gap between estimate and truth. If there is no large gap, that is normal for a small, simple query.

> Run it yourself: `python code/join_algorithms_lab.py`

The lab counts steps and does not time them. Timing Python loops would say little about a database. The *shape* of the counts, added or multiplied, carries over.

## 9. Where this breaks

- **Uneven data.** "Equally common" is often false. If one customer places 30% of all orders, a plan that is good for the others is poor for that one. Lists of common values help, but only for the values on the list.
- **Reused plans.** Some systems plan a query with parameters once and keep the plan. A plan made for a small customer may then run for the large one.
- **A plan that flips.** A table grows by 1%, a cost crosses a line, and the database moves to another plan. The query is slow from one day to the next, though nobody changed it. Keep the plans of your important queries from a good day, so that you can compare.
- **The plan is fine and the query is not.** A join that multiplies rows, as in [3.3](../beginner/03-joins.md), is slow *and* wrong. Check the row counts first.
- **Too many queries.** Code that runs one query for each of 5,000 orders is a nested loop between your program and the database, with a network trip inside it. Write one join.

You can sometimes force a plan with a hint, but that freezes today's choice for tomorrow's data. Fix statistics, indexes and the query first.

## Exercises

**1. By hand.** Join `orders` to `order_items` on the tiny shop (6 orders, 8 items, every item has an order). How many comparisons does the nested loop make? How many inserts and lookups does a hash join make if it builds on orders? How many rows come out?

**2. Break-even.** Finding a row through the index costs 4 pages, and the inner table has 60,000 pages. Up to how many outer rows does the index plan win against a hash join?

**3. Estimate.** A table has 2,000,000 rows, 50 cities and 4 delivery companies. What does the planner expect for `city = 'York' AND company = 'A'`? Company A delivers *only* in York, and has a quarter of all rows. What is the truth, and by what factor is the estimate wrong?

**4. Find the fault.** A colleague writes the build step as `table = {a[key]: a for a in build}`. When does this give the right answer, and when does it lose rows?

**5. Harder.** Change `hash_join` into a left join that keeps every *probe* row, with `None` where there is no match. Then keep every *build* row instead. Why is the second one harder? Test both against a changed nested loop.

<details>
<summary>Answers</summary>

**1.** $6 \times 8 = 48$ comparisons. 6 inserts and 8 lookups. 8 rows, one per item.

**2.** $60{,}000 / 4 = 15{,}000$ outer rows.

**3.** Expected: $2{,}000{,}000 \times 1/50 \times 1/4 = 10{,}000$. Truth: every row of company A is in York, so 500,000. The estimate is 50 times too low.

**4.** It is right when the key is unique on the build side, such as customers by `customer_id`. If the key repeats, only the last row for each key survives, and the join loses rows.

**5.** For a probe row you know at once whether it matched. This includes probe rows with a NULL key, which must also come out. For a build row you only know at the end, after every probe row has been seen. So you must mark the build rows that matched, and output the others last.
</details>

## Check yourself

<details>
<summary>Why does a slow join often pass every test?</summary>

A nested loop multiplies the two sizes. On test tables of a few hundred rows the product is small.
</details>

<details>
<summary>You see a nested loop in a plan. Is that bad?</summary>

Not if the outer side has few rows and the inner side uses an index. It is bad when both sides are large.
</details>

<details>
<summary>The plan expects 40 rows at a step, and 900,000 come out. What do you do?</summary>

Refresh the statistics, and check for columns that depend on each other or a very common value. The choices above that step were made for 40 rows.
</details>

## Summary

- A nested loop multiplies the sizes. A hash join adds them. A merge join is cheapest when both sides are already sorted.
- A nested loop with an index is the best join for few outer rows.
- The planner pushes filters down, picks a join order and picks algorithms, all from estimated row counts.
- Estimates assume that columns are independent. Two filters that go together gave 0.01 where the truth was 0.1.
- To read a plan, find the first step where estimated and real rows differ a lot.

**Next: [3.27 Making It Fast Enough](27-fast-enough.md).** A database plans your query for you. In pandas you do the planning, for example when a loop over your table takes too long, or when the table no longer fits in memory.

## Further reading

- [SQLite: The query optimizer overview](https://www.sqlite.org/optoverview.html). Every rule SQLite uses, with examples.
- [PostgreSQL: Using EXPLAIN](https://www.postgresql.org/docs/current/using-explain.html). A careful walk through real plans.
- Leis and others, [*How Good Are Query Optimizers, Really?*](https://www.vldb.org/pvldb/vol9/p204-leis.pdf) (2015). Section 3 shows how estimates go wrong on real data.
