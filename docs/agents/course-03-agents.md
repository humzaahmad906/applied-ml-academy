# Course 3 build plan: Data Engineering

Read `docs/agents/writer-rules.md` in your folder first. It wins over this plan. Lessons show **no outputs** and no NEEDS RUN lines: use `> Run it yourself: <command>` and say what to look at. The results given below are for you, to check your hand sums. Show the sums, never what a script prints.

## 1. Goal and size

At the end the reader can take a messy business export and turn it into tables that people and models can trust. They can query and change a database, explain why a query is slow, clean data in pandas, choose a file layout, model a warehouse with history, and build a batch or streaming pipeline that is safe to run twice.

**28 lessons in 5 parts, 3 projects.** Folder: `03-data-engineering/`, code in `code/`, figures in `images/`.

**One business through the whole course:** Mossgate Plants, an invented online plant shop. Say once in 3.1 that it is invented.

**Tools:** Python, SQLite (inside Python), pandas, DuckDB, PyArrow, a little Polars. SQL runs on SQLite or DuckDB; name the dialect whenever they differ. DuckDB may be missing on the build machine: do not install it, read its docs and compile the script. Spark, Kafka, Flink, Airflow, dbt and Iceberg appear as "the real tool" after the small version, with short code checked against the docs. The reader needs no cluster and no cloud account.

**Dropped:** the architect track (11/07 to 07d) and the eight company cases (11/08 to 08d), which belong to course 11; Docker, Terraform and GCP setup (course 9); vector databases (course 7); feature stores and `06f` apart from its as-of join (course 10); Trino, special databases, Data Vault, agentic data engineering, vendor news, book lists, career advice, and the "Fortune 100" projects.

## 2. Writers

All start together. Nobody waits. If a file you import does not exist yet, code against section 4.

| Writer | Lessons | Also owns |
|---|---|---|
| A | 3.1, 3.2, 3.3 | `code/shop_data.py`, **commit it first** |
| B | 3.5, 3.6 | |
| C | 3.7, 3.8 | |
| D | 3.4, 3.9 | |
| E | 3.10, 3.11 | |
| F | 3.12, 3.13 | |
| G | 3.14, 3.16 | |
| H | 3.17, 3.24 | |
| I | 3.18, 3.19 | |
| J | 3.20, 3.22 | |
| K | 3.21, 3.23 | |
| L | 3.26, 3.27 | |
| M | 3.15, 3.25, 3.28 | all three projects |

## 3. Which lesson owns which idea

| Lesson | Owns |
|---|---|
| 3.1 | keys, NULL logic, logical order of a query |
| 3.2 | join types, fan-out, anti-joins |
| 3.3 | GROUP BY, CASE, CTEs |
| 3.4 | window frames, latest row per key, sessions |
| 3.5 | transactions, upsert, "idempotent" |
| 3.6 | write-ahead log, isolation levels |
| 3.7 | B-trees |
| 3.8 | query plans, join algorithms |
| 3.9 | normal forms, constraints |
| 3.10 | alignment, copy against view |
| 3.11 | profiling, plots, missing values, duplicates |
| 3.12 | `merge`, wide and long |
| 3.13 | time zones, resampling, rolling |
| 3.14 | vectorising, memory, lazy frames |
| 3.16 | Parquet, encodings, Arrow |
| 3.17 | partition pruning, shuffle, skew, query cost |
| 3.18 | grain, facts, dimensions, metric definitions |
| 3.19 | slowly changing dimensions, as-of joins |
| 3.20 | SQL models, lineage, unit tests |
| 3.21 | incremental load, change data capture, outbox |
| 3.22 | task graphs, retries, backfills |
| 3.23 | checks, quarantine, contracts, schema change |
| 3.24 | snapshots, compaction, deleting personal data |
| 3.26 | partitions, offsets, delivery guarantees |
| 3.27 | event time, watermarks, checkpoints |

Owned elsewhere, one line and a link: NumPy, HTTP APIs, logging, tests (course 1); median, variance, distributions (course 2); train/test splits, leakage, feature work, forecasting (course 4); containers and cloud (course 9); feature stores, training-serving skew, drift of model inputs (course 10); platform choice, organisation, build or buy (course 11). A warning that a value looks into the future is allowed; the full leakage lesson is not.

## 4. Shared code

Imports must have no side effects. Money is always **integer pence**. Timestamps are UTC text like `2026-01-05T09:30:00Z`. `*_on` columns are dates like `2026-01-05`.

### `shop_data.py` (A)

```python
TINY: dict[str, list[dict]]     # the exact rows below
def make_shop(n_customers=500, n_orders=5000, seed=7) -> dict[str, list[dict]]
def make_dirty(shop, seed=7) -> tuple[dict[str, list[dict]], dict]
def make_events(shop, seed=7) -> list[dict]
def load_sqlite(shop, path=":memory:") -> sqlite3.Connection
def write_csv(shop, folder) -> list[str]
```

- `make_shop` returns correct data. Keys are table names, values are lists of rows. Orders cover 2026-01-01 to 2026-12-31. About 5% of orders are guest checkouts (`customer_id` is `None`). Later orders may use a changed product price. `customer_changes` records moves between cities.
- `make_dirty` never changes its input. It returns the dirty copy and `answers`, a record of every planted fault: `{"duplicate_order_ids": [...], "orphan_item_keys": [(order_id, line_no), ...], "bad_price_keys": [...], "city_spellings": {"LONDON ": "London", ...}, "missing_city_ids": [...], "bad_date_ids": [...]}`. It plants repeated orders, items whose order is missing, prices in pounds instead of pence, city spellings, missing cities and day-first dates. Duplicates include exact copies and an older version of the same order.
- `make_events` returns delivery scans in **arrival** order: `event_id, order_id, kind, event_time, arrival_time, value`. `kind` is `packed`, `shipped` or `delivered`; `value` is 1. About 10% come out of order, a few are hours late and a few are sent twice with the same `event_id`. Both times are timestamps.
- `load_sqlite` creates and fills all tables in the shop. It must accept dirty data, so it sets no foreign keys or unique constraints. Lesson 3.9 creates the strict tables.

Columns of the full shop. TINY has the same tables, except `customer_changes`, but leaves out the columns in brackets:
`customers(customer_id, name, city, [email, created_at, updated_at])`,
`products(product_id, name, category, price_pence)`,
`orders(order_id, customer_id, ordered_on, status, [ordered_at, updated_at])`,
`order_items(order_id, line_no, product_id, qty, unit_price_pence)`,
`payments(payment_id, order_id, amount_pence, [paid_at])`,
`customer_changes(change_id, customer_id, city, changed_on)`.

**TINY, used for the hand examples.** Lessons may paste it so that they stand alone.

- customers: 1 Ada London; 2 Ben Leeds; 3 Chloe London; 4 Dev, city NULL
- products: 10 Fern indoor 1200; 11 Cactus indoor 800; 12 Rose outdoor 1500; 13 Pot supplies 500
- orders: 100 customer 1 `2026-01-05` paid; 101 customer 1 `2026-01-07` paid; 102 customer 2 `2026-01-07` paid; 103 customer 3 `2026-01-09` cancelled; 104 customer 1 `2026-01-12` paid; 105 customer NULL `2026-01-12` paid
- order_items (order, line, product, qty, unit price): (100,1,10,2,1200), (100,2,13,1,500), (101,1,11,1,800), (102,1,12,1,1500), (102,2,13,2,500), (103,1,10,1,1200), (104,1,12,2,1500), (105,1,11,3,800)
- payments (id, order, amount): (1,100,2000), (2,100,900), (3,101,800), (4,102,2500), (5,104,3000), (6,105,2400)

Checked totals: orders 100 to 105 are worth 2900, 800, 2500, 1200, 3000, 2400. All orders 12800; paid orders 11600; payments 11600.

### Functions the projects import

| File | Signature | Meaning |
|---|---|---|
| `cleaning_lab.py` (E) | `clean_orders(orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]` | clean rows; rejected rows with a `reason` column. Keeps the newest `updated_at` per `order_id` |
| `history_lab.py` (I) | `build_history(customers, changes) -> list[dict]` | rows `customer_id, city, valid_from, valid_to`; dates as text; `valid_to` is exclusive and `None` when current. The first row uses the city before the first change, taken from `customers`, and starts `0001-01-01` |
| | `as_of(history, customer_id, day) -> dict \| None` | the row valid on that day |
| `loading_lab.py` (K) | `upsert_newer(db, table, key, rows, version="updated_at") -> int` | inserts or updates in one transaction, never replaces a newer version; returns rows changed. Creates the unique index on `key`. Names come from trusted code only |
| `dag_lab.py` (J) | `run_dag(tasks, deps, day, done, retries=2) -> dict[str, str]` | `tasks`: name to `function(day)`; `deps`: name to list of names; `done`: set of `(name, day)`, updated in place; returns `ok`, `skipped`, `failed` or `blocked` per task |
| `quality_lab.py` (K) | `split_rows(rows, rules) -> tuple[list, list, dict]` | `rules`: name to `function(row) -> bool`; returns good rows, bad rows with `failed_rules`, and failures per rule |
| `snapshots_lab.py` (H) | `Table(folder)`, `.append(rows) -> int`, `.read(snapshot=None) -> list[dict]`, `.overwrite(rows, where) -> int` | returns the new snapshot id; `where(row) -> bool` selects old rows to replace |
| `windows_lab.py` (L) | `tumbling(events, size_s, wait_s) -> tuple[list[dict], list[dict]]` | events in arrival order; returns windows (`start, end, total, count`) and late events. Removes repeated `event_id`. At end of input it closes all open windows |

So `customers.city` is the city on 1 January 2026; `customer_changes` holds every later move.

Examples: `db = load_sqlite(TINY)` · `clean, rejected = clean_orders(df)` · `as_of(h, 1, "2026-01-07")["city"]` · `upsert_newer(db, "orders", "order_id", rows)` · `run_dag({"load": load}, {"load": []}, "2026-01-05", set())` · `good, bad, counts = split_rows(rows, {"qty_positive": lambda r: r["qty"] > 0})` · `t.append([{"order_id": 1}])` · `tumbling(events, 600, 300)`.

## 5. The lessons

TINY for the hand example, `make_shop` for the lab, unless stated. Each lesson ends with the title of the next one.

### Part A. SQL and how a database works

**3.1 Tables, keys and first queries** · `01-tables-and-first-queries.md`, `code/first_queries_lab.py` · 09/01, 02, 02b
- Problem: a spreadsheet spells one city two ways, so the count of cities is wrong.
- Cover: keys, SELECT, WHERE, ORDER BY with a tie-breaker, LIMIT, logical order, COALESCE, SQLite's loose types.
- By hand: `city <> 'London'` over 4 customers: 2 false, 1 true, 1 unknown, so only Ben is kept.
- Build: a Python filter with `True`, `False`, `None` that acts like WHERE. Tool: `sqlite3` with bound parameters.
- Done when: the reader can say which rows a NULL removes.

**3.2 Joins that do not lie** · `02-joins.md`, `code/joins_lab.py` · 09/03
- Problem: joining items to payments gives 9 rows, item value 14500 and payments 17000. Both should be 11600.
- Cover: inner, left, full, self and semi joins; the grain of each side; aggregate each side first, and why `DISTINCT` is no fix.
- By hand: customers to orders gives 5 rows inner, 6 left, 7 full. Order 100: 2 items x 2 payments = 4 rows.
- Break: `NOT IN` over a list with NULL returns nobody, `NOT EXISTS` returns Dev. Moving `status='paid'` from ON to WHERE cuts the left join from 6 rows to 4.
- Lab: a check of row counts and totals before and after a join.

**3.3 Groups, conditions and queries in steps** · `03-groups-and-ctes.md`, `code/groups_lab.py` · 09/04, 02b, 05, 11/06 phase 2
- Problem: "revenue per city" silently loses the guest order.
- Cover: HAVING against WHERE, COUNT(*) against COUNT(column), CASE inside SUM, subqueries, CTEs, a recursive CTE for a calendar.
- By hand: paid revenue is London 6700, Leeds 2500, unknown 2400, total 11600. The average paid order is 11600/5 = 2320, not the average of the city averages.
- Build: GROUP BY with a dictionary. Break: a bare ungrouped column, which SQLite accepts and DuckDB rejects.
- Lab: a monthly report whose parts must add up to the total.

**3.4 Window functions** · `04-window-functions.md`, `code/window_functions_lab.py` · 09/04b, 11/06 phase 2
- Problem: GROUP BY cannot show each order next to the customer's previous one.
- Cover: PARTITION BY, the three ranking functions, LAG, frames, latest row per key.
- By hand: running paid total by `ordered_on`. The default frame, **RANGE**, gives 2900, 6200, 6200, 11600, 11600. ROWS with `order_id` as tie-breaker gives 2900, 3700, 6200, 9200, 11600.
- Build: a running sum and LAG in one pass.
- Lab: deduplicate dirty orders; a sum over 7 days, not 7 rows; sessions with a 30-minute gap (LAG in one CTE, the sum in the next).
- Break: ties; `LAST_VALUE` with the default frame.

**3.5 Changing data safely** · `05-writing-and-transactions.md`, `code/transactions_lab.py` · 09/05b
- Problem: an order is saved, the program stops, and stock is never reduced.
- Cover: INSERT, UPDATE, DELETE, COMMIT, ROLLBACK, unique keys, upsert, ACID, `sqlite3` transaction control.
- By hand: Fern stock 10, sell 2, with a stop after each statement. Then "stock minus 2" run twice gives 6; recording sale S1 under a unique key gives 8.
- Build: `place_order(db, order)`, all or nothing.
- Lab: raise an error after each statement and check opening stock = current stock + sold.
- Break: an upsert that replaces newer data with older.

**3.6 Crashes and two people at once** · `06-write-ahead-log-and-isolation.md`, `code/wal_lab.py` · mostly new
- Problem: power fails halfway through writing a page.
- Cover: log first and flush, commit record, redo, checkpoint, torn records; then lost update, snapshot reads, write skew, locks.
- By hand: T1 begin, stock 10 to 8, T1 commit, T2 begin, stock 8 to 5, crash. Recovery gives 8, also when replayed twice. Then two buyers read 10 and sell 2 and 3: the last write leaves 7 or 8, not 5.
- Build: a key-value store with append, `fsync`, checksum and recovery. Lab: cut the file at **every byte**; each recovery must give a committed state.
- Tool: SQLite WAL mode, `BEGIN IMMEDIATE`; Postgres READ COMMITTED.

**3.7 Indexes: inside a B-tree** · `07-b-tree-indexes.md`, `code/btree_lab.py` · 09/06
- Problem: finding one email reads the whole table.
- By hand: 10,000,000 keys, 100 per page: 100,000 leaves, then 1,000, 10, 1. That is 4 page reads plus 1 for the row. A scan at 50 rows per page reads 200,000. With one read per match, the index loses at about 200,000 matches, 2% of rows.
- Cover: splits, range scans, composite and covering indexes, cost of writes, functions on a column.
- Build: a B+ tree with insert, split, lookup and range that counts page visits; test against a sorted list.
- Lab: pages as rows grow tenfold; `EXPLAIN QUERY PLAN` before and after an index on `orders(customer_id)`, then with `customer_id + 0`.

**3.8 How a query runs: plans and joins** · `08-query-plans-and-joins.md`, `code/join_algorithms_lab.py` · 09/06, 11/06 phase 2, 11/03
- Problem: a join is fine on test data and hopeless on real data.
- By hand: 4 customers, 6 orders. Nested loop: 24 comparisons. Hash join: 4 inserts, 5 lookups (the NULL key is skipped). Then 500 x 5,000 = 2,500,000 against about 5,500 steps.
- Cover: planner and executor, row estimates, filters pushed down, when each join wins, a hash table larger than memory.
- Build: nested loop, hash and merge joins with counters; equal results, repeated keys included.
- Tool: `EXPLAIN QUERY PLAN` in SQLite, `EXPLAIN ANALYZE` in DuckDB.
- Break: two filters that always go together: estimate 0.1 x 0.1 = 0.01, truth 0.1.

**3.9 Designing tables** · `09-schema-design.md`, `code/schema_lab.py` · 09/07, 01
- Problem: one wide sheet. Renaming a product in 1 of 3 rows gives it two names; deleting the last order deletes the customer.
- Cover: what determines what, three normal forms in plain words, link tables, surrogate keys, constraints, foreign keys (off by default in SQLite), stored totals.
- By hand: split the 8 items as one wide sheet into tables. `unit_price_pence` stays on the item: it is the price that day, not a copy.
- Build: `depends_on(rows, left, right)`, which finds counterexamples; a pass on a sample proves nothing.
- Lab: strict tables against each fault of `make_dirty`: which does the database reject, which can it not see?

### Part B. pandas

**3.10 DataFrames: labels, selection and copies** · `10-dataframes.md`, `code/dataframes_lab.py` · 10/01, 03
- Problem: adding two full columns gives missing values.
- By hand: a=1, b=2 plus b=10, c=20 matches labels: a missing, b 12, c missing.
- Cover: index, dtypes, `loc`, `iloc`, masks, `assign`. Draw the memory for copy against view: in pandas 3 (copy-on-write) editing a filtered frame leaves the original alone and chained assignment never works; explain older versions.
- Build: a two-column frame of arrays with masks and copy-on-write.
- Lab: predict which of six edits reach the original. Break: duplicate labels.

**3.11 Look first, then clean** · `11-look-then-clean.md`, `code/cleaning_lab.py` · 10/02, 04, 07
- Problem: `dropna()` and `drop_duplicates()` run without error and remove real orders.
- Cover: load as text, profile, five plots and the fault each shows, parse, standardise, reasons for missing values, rejected rows, a cleaning log.
- By hand: six order rows: one exact copy, one older version, two real orders with equal values but different ids. Keep 4; `drop_duplicates()` on all columns keeps 5.
- Units: in 1200, 800, 12.00, 1500, "below 100 means pounds" needs evidence from the source.
- Lab: score against `answers`: found, missed, good rows damaged. Baseline: the two one-line calls.

**3.12 Group, merge and reshape** · `12-group-merge-reshape.md`, `code/reshape_lab.py` · 10/05, 06
- Problem: a merge adds rows and nobody notices.
- Cover (joins are in 3.2): `agg`, `transform`, `validate`, `indicator`, `pivot_table`, `melt`. NULL keys match each other in pandas, not in SQL; missing groups are dropped by default.
- By hand: Ada's orders 2900, 800, 3000 as shares of 6700. Category by date, wide and back; absent is not zero.
- Build: group-by with integer codes and `np.bincount`.
- Lab: one report in SQL and pandas, every difference listed.

**3.13 Dates and time series** · `13-dates-and-time-series.md`, `code/dates_lab.py` · 10/06b
- Problem: 23:30 UTC on 1 July 2026 is 00:30 on 2 July in London.
- Cover: UTC storage, zone names, clock changes, day-first dates, intervals closed on the left, `resample`, `rolling`.
- By hand: in London 29 March 2026 has 23 hours and 25 October has 25. Paid totals for 5 to 12 January are 2900, 0, 3300, 0, 0, 0, 0, 5400. On the 12th the last 3 days average 1800; the last 3 **days with orders** average 11600/3.
- Build: a time-based rolling sum with two pointers.
- Break: is an empty day zero or unknown? Does "before this order" include this order?

**3.14 Making it fast enough** · `14-fast-enough.md`, `code/fast_lab.py` · 10/07b, 11/01, 11/06b phase 7
- Problem: a row loop over a frame that will soon not fit in memory.
- Cover: measure first, vectorising, `category`, small integers and overflow, chunks, lazy Polars, DuckDB over files.
- By hand: 1,000,000 rows take 8 MB as int64, 1 MB as int8.
- Build: a mean over chunks. For (1,2,3) and (9) the mean of means is 5.5; the truth is 15/4 = 3.75. A median cannot be built this way.
- Lab: loop, `apply`, vectorised, Polars, DuckDB. Equal results first, then median time and peak memory.

**3.15 Project 1: from messy export to a report you can defend** · `15-project-sales-report.md`, `code/project_report/`
- Dirty CSV files in, a strict SQLite database and a one-page report out: revenue by month and city, repeat customers, unpaid orders, falling products. Uses `make_dirty`, `write_csv`, `clean_orders`.
- Pass marks: money reconciles to the penny, with rejected rows listed; each fault class handled or reported; no good order lost; two runs give the same database. Blank report form.

### Part C. Data for analysis

**3.16 Inside a column file** · `16-column-files.md`, `code/column_file_lab.py` · 10/07b, 11/06 phase 3
- Problem: summing one column reads every byte of a CSV.
- By hand: London x5, Leeds x3 is 45 bytes of text. A dictionary takes 11, plus 2 bytes per run: sorted, 2 runs, 15 bytes; as L D L D L D L L (L London, D Leeds), 7 runs, 25 bytes. Row groups with ids 1 to 100, 101 to 200, 201 to 300: `id = 150` reads one of three; shuffled ids allow no skipping.
- Cover: dictionary, run-length, bit packing, compression, footer, statistics, Arrow in memory against Parquet on disk.
- Build: a file with row groups, encoded columns and a footer; read one column with `seek`, counting bytes. Tool: PyArrow.
- Break: one-row changes, tiny files, unique ids.

**3.17 Warehouses and clusters: moving less data** · `17-warehouses-and-clusters.md`, `code/shuffle_lab.py` · 11/02, 03
- Problem: one missing date filter reads the whole table.
- By hand: 1,024 daily partitions of 2 GiB = 2 TiB. At 6.25 dollars per TiB a full scan costs 12.50; seven days, 14 GiB, about 0.085.
- Then keys A8, B2, C1, D1 on 3 workers: A to 0, B and D to 1, C to 2. Loads 8, 3, 1 (even is 4). Splitting A over workers 0 and 2 gives 4, 3, 5. For a sum, adding up locally first is better.
- Cover: storage apart from compute, partitions, clustering, broadcast against shuffle join, lazy plans.
- Build: a shuffle in one process that counts rows moved, for sum and distinct count.
- Tool: partitioned folders in DuckDB; the same query in PySpark. Decision: one machine or a cluster?

**3.18 Star schemas** · `18-star-schemas.md`, `code/star_schema_lab.py` · 11/02, 11/06b phases 8, 9
- Problem: two dashboards show different revenue and both are "right".
- Cover: grain first, facts and dimensions, unknown member, date table, snapshot facts, one definition per metric, one wide table as an alternative.
- By hand: shipping of 500 on order 100, joined to 2 lines, sums to 1000. Split by value (2400 and 500 of 2900): 413.8 and 86.2, so 414 and 86. Stock of 10, 8, 8 over three days is not 26.
- Lab: build `fct_order_items` and three dimensions, reconcile with the source; guests go to "unknown". Break: joining two fact tables.

**3.19 Keeping history** · `19-history-and-as-of.md`, `code/history_lab.py` · 11/02, 06f (as-of part)
- Problem: Ada moves to Leeds on 10 January and last month's London report changes.
- By hand, paid orders of known customers: overwriting gives London 0, Leeds 9200. History gives London 3700, Leeds 5500.
- Cover: overwrite or new row, `valid_from <= day < valid_to`, as-of join, "true then" against "known then".
- Build: `build_history` and `as_of`; test for gaps, overlaps and one current row.
- Tool: dbt snapshots, DuckDB `ASOF JOIN`, `pandas.merge_asof`.
- Break: a change dated 6 January that arrives on the 12th; BETWEEN matches two rows on the change day.

**3.20 SQL models you can test** · `20-sql-models-and-tests.md`, `code/models_lab.py` · 11/02 (dbt), 11/04 phase 7
- Problem: 40 saved queries; nobody knows the order or who uses a column.
- Cover: layers, references by name, view, table and incremental model, lineage, data tests against unit tests, comparing old and new tables.
- By hand: `stg_orders` and `stg_items` feed `order_totals`; that and `dim_customer` feed `city_sales`. What must be rebuilt when `stg_items` changes?
- Build: a runner that finds `{{ ref('x') }}` in SQL files, sorts them, detects cycles and builds them in SQLite.
- Lab: six planted bugs: which do `unique` and `not_null` catch, which need a unit test? Break: late rows. Tool: dbt.

### Part D. Pipelines

**3.21 Loading only what changed** · `21-incremental-loading-and-cdc.md`, `code/loading_lab.py` · 11/01, 03b
- Problem: "rows newer than last time" loses orders without an error.
- By hand: B gets `updated_at` 09:59:58 but commits at 10:00:03. The load at 10:00:01 sees A at 10:00:00 and stores that mark, so B is never read. An overlap of 5 seconds finds B and reads A again: the write must be an upsert.
- Then log positions 1 insert, 2 update, 3 delete. If 2 is repeated after 3 the row returns, unless the last position is kept for deleted keys.
- Cover: cursor, overlap, unseen deletes, reading the database log (link 3.6), snapshot then changes, outbox.
- Build: `upsert_newer`, a change table filled by triggers (a stand-in for log reading), an apply step.
- Lab: random changes; full copy, cursor, overlap and change log by missing, stale and extra rows. The full copy is the baseline and may win. Tool: Debezium, dlt.

**3.22 Pipelines that can run again** · `22-orchestration-and-backfills.md`, `code/dag_lab.py` · 11/01, 11/04 phase 2
- Problem: a job fails after writing, is retried, and 7 January counts twice: 3300 becomes 6600.
- Cover: task graph, data date apart from run time, what to retry, replacing one day in a transaction, backfill, lateness alerts.
- By hand: `load_orders` and `load_items` feed `totals`; that and `load_customers` feed `city_report`. If `load_items` fails, what is blocked? Which tasks run after the repair?
- Build: `run_dag`, ordering by counting inputs.
- Lab: stop before the write, after it, and before it is recorded; append against replace-the-day.
- Break: a task that calls `today()`. Tool: Airflow 3, with cron as the baseline.

**3.23 Data checks and contracts** · `23-data-quality-and-contracts.md`, `code/quality_lab.py` · 11/06g, 02, 04 phase 5
- Problem: prices arrive in pounds instead of pence, and the job is green.
- Cover: checks on rows, keys, totals, freshness, volume, missing share; stop, set aside or warn; contracts; safe schema change.
- By hand: Monday counts 96, 98, 100, 102, 104. Median 100, median distance 2. An example limit of 5 x 2 gives 90 to 110, so 88 raises an alarm. Discuss Black Friday.
- Build: `split_rows` and table checks.
- Lab: plant each fault alone; count faults caught and false alarms. Baseline: row count.
- Break: setting aside one bad item makes its order total wrong; hold the whole order. Tool: dbt tests, Great Expectations or Soda.

**3.24 Table formats: files that act like a table** · `24-table-formats.md`, `code/snapshots_lab.py` · 11/06 phase 4, 04 phase 4, 03c, 06d
- Problem: a reader opens a folder while a job replaces half its files.
- By hand: A holds rows 1 to 100, B 101 to 200. Snapshot 1 = {A}, 2 = {A, B}. Deleting row 150 by copy-on-write gives B' with 99 rows and 3 = {A, B'}; merge-on-read keeps B and adds a delete entry. Two writers start from 3: one commits 4, the other must check and retry.
- Cover: metadata, pointer swap, time travel, column ids, compaction, expiry.
- Build: `Table`, with a pointer changed by atomic rename under a lock. Show the commit lost without the lock.
- Privacy: row 150 stays in B until snapshot 2 expires **and** B is removed.
- Lab: kill the writer at each step; race two writers. Tool: Iceberg, with Delta Lake in one table.

**3.25 Project 2: a daily pipeline that survives failure** · `25-project-daily-pipeline.md`, `code/project_pipeline/` · 11/03c, 05
- 14 daily exports to raw files, checked tables, a star schema with history, a report. One day is missing, one sent twice, one has a renamed column, one is in pounds, some orders are late. Uses `upsert_newer`, `run_dag`, `split_rows`, `build_history`, `as_of`, `Table`.
- Pass marks: stopped at any task and run again, it ends with the same tables; a backfill of days 3 to 5 changes other days only where late data explains it; no bad batch reaches the report. Compare with rebuilding everything nightly.

### Part E. Streams

**3.26 The log: Kafka from the inside** · `26-the-log.md`, `code/log_lab.py` · 11/03b
- Problem: a queue deletes what it delivers, but a second team wants the data and the first wants to replay yesterday.
- Cover: partition, key, offset, consumer group, retention, replicas, lag, schemas, delivery promises.
- By hand: values 5, 1, 4, 2, 3 at offsets 0 to 4, sum 15. The next offset saved is 2, but 2 and 3 were already added, then a crash: restart gives 21. Saving first and crashing before offset 3 is added gives 13. Fix: total and offset in one transaction, or drop repeated ids.
- Customer 7 is in partition 7 mod 3 = 1; with 4 partitions, 3. (Kafka hashes the key; mod is a simplification.)
- Build: a partitioned log on disk with groups. Lab: crash at each step under three designs. Break: a hot key.
- Decision: a table read every minute is often enough.

**3.27 Windows, late events and state** · `27-windows-and-late-events.md`, `code/windows_lab.py` · 11/03b, 06b phase 5
- Problem: counting by arrival time puts parcels in the wrong hour after a phone was offline.
- By hand: 10-minute windows; watermark = highest event time minus 5; close when watermark >= end. Arrivals (minute, value): (3,2), (8,1), (12,4), (7,3), (17,2), (9,5), (26,1). Watermarks -2, 3, 7, 7, 12, 12, 21. Window 0 to 10 closes after the fifth event with 6; the event at 9 is late, the truth is 11. Window 10 to 20 closes after the last with 6. Keeping the first window 10 minutes longer corrects 6 to 11.
- Cover: tumbling, sliding and session windows, corrections, checkpoint of state **with** input position, idle partitions.
- Build: `tumbling`, then save and restore it.
- Lab: waits of 0, 5, 30 and 120 minutes on `make_events` against the batch count; choose the wait on early months, check on later ones.
- Break: a clock in the future closes every window. Tool: Flink SQL.

**3.28 Final project: one business, two speeds** · `28-final-project.md`, `code/final_project/` · 11/03c, 05
- A trusted daily warehouse plus a live delivery board from the same events. Uses `make_events`, `tumbling`, `Table`, `run_dag`, `split_rows`, `as_of`.
- Must include: grain and metric definitions, a contract, history, late events, a nightly comparison of live and batch, removal of one customer's data, a cost sheet with prices as inputs. Last output: one row per order, using only facts known at order time. Courses 4 and 10 take over there.
- Pass marks: live equals batch once late data is counted, or each difference is listed; crash tests pass; the removed customer is in no file; a stranger can rebuild it.
- The reader argues for or against the stream. "Not needed" can earn full marks.

## 6. Mistakes in the old material

| Where | Problem |
|---|---|
| `09/04b` | Says the default frame with ORDER BY is ROWS. It is RANGE up to the current row **and its ties**. |
| `11/06-advanced-topics.md`, sessions | Puts LAG inside SUM OVER. Window functions cannot be nested; use a CTE. |
| same file, MERGE | The first matching branch wins, so a deleted row that is also newer is updated, not deleted. Test the delete first. |
| `09/05b` | Says TRUNCATE often cannot be rolled back, right after Postgres examples. In Postgres it can; SQLite has no TRUNCATE. |
| `10/04`, exercise 3 | After filling, the two tea rows differ, so `drop_duplicates()` removes nothing, though the question asks which row went. |
| `10/03`, `10/06b`, `10/07b` | Written for pandas 2: `SettingWithCopyWarning`, `object` text and `[ns]` times. Pandas 3 uses copy-on-write, a `str` type and often microseconds. |
| `11/02` | "About 5 dollars per TB" and "4000 partitions" are out of date. |
| `11/02` | Says `COUNT(DISTINCT)` is approximate by default in BigQuery. In GoogleSQL it is exact; `APPROX_COUNT_DISTINCT` is the approximate one. |
| `11/03b`, outbox | Claims exactly-once publishing. The outbox makes state and event agree; delivery can still repeat. |
| `11/03b`, CDC MERGE | A batch with two changes to one key fails or gives a wrong result. Reduce to the last change per key, and handle replay of old ones. |
| `11/06b` | A Flink checkpoint alone does not give exactly-once in an outside database; the output must take part or be idempotent. |
| `11/06g` | Uses GX `severity="error"` and a made-up helper `extract_unexpected_index_list`. Check the current API. |
| `11/04` | The `@task.human_in_the_loop` example looks invented. Leave it out. |
| `10/07b`, `11/01`, `03`, `03b` | Timings, speed-ups ("100x over Spark") and customer counts without a source. Do not reuse. |

## 7. Facts to check

Open the page on the day you write and give the date. Leave out what you cannot confirm.

| Fact | Status on 23 December 2026 | Page |
|---|---|---|
| BigQuery on-demand price | page shows 6.25 dollars per TiB (US), first 1 TiB each month free | cloud.google.com/bigquery/pricing |
| BigQuery partitions | page shows 10,000 per table | docs.cloud.google.com/bigquery/quotas |
| dbt | docs list version 2.0 next to 1.12 and 1.11. **Licence differs between builds, so read the licensing page.** Teach what is common to both | docs.getdbt.com/docs/dbt-licensing |
| Iceberg | format versions, deletion vectors and position deletes in version 3: not confirmed | iceberg.apache.org/spec |
| Airflow 3 | current release, `airflow.sdk` imports, `logical_date` | airflow.apache.org/docs |
| Kafka | KRaft only since 4.0; current consumer group protocol; maintained Python client | kafka.apache.org/documentation |
| Flink SQL | window table functions have replaced the older grouped `TUMBLE` form | nightlies.apache.org/flink |
| Debezium | event fields; `before` depends on the Postgres replica identity | debezium.io/documentation |
| DuckDB | `ASOF JOIN`, `EXPLAIN ANALYZE`, reading partitioned folders | duckdb.org/docs |
| SQLite | RIGHT and FULL JOIN need 3.39; foreign keys off by default; WAL mode | sqlite.org/lang.html, sqlite.org/wal.html |
| pandas 3 | copy-on-write, `str` type, NULL keys in `merge` | pandas.pydata.org/docs/whatsnew |
| Great Expectations, Soda | current API and licence of what is free | docs.greatexpectations.io, docs.soda.io |
