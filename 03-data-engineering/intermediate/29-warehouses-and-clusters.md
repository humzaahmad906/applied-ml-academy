# 3.29 Warehouses and Clusters: Moving Less Data

In lesson 3.28 we learned to read only the parts we need of one file. Now the table is spread over thousands of files, and many machines read it together. That brings two new costs: reading files that cannot hold the answer, and sending rows from one machine to another. This lesson teaches you to count both and remove them.

By the end you will be able to:

- work out what a query on a partitioned table costs before you run it
- choose between partitioning and clustering
- count the rows a shuffle moves, and spot a key that overloads one worker
- choose between a broadcast join and a shuffle join
- decide whether a job needs a cluster at all

**You need:** joins and query plans (lesson [3.26](26-query-plans-and-joins.md)) and column files (lesson [3.28](28-column-files.md)). **Time:** about 2 hours with the lab.

The code is in [`code/shuffle_lab.py`](../code/shuffle_lab.py). It needs only Python, plus DuckDB for one optional part.

## 1. The problem: one missing line

Suppose Mossgate Plants has grown a lot, and records every click on its site. The table holds 1,024 days, with 2 GiB for each day. A **GiB** is 1,024 MiB, and a **TiB** is 1,024 GiB, so the table is

$$
1{,}024 \times 2\ \text{GiB} = 2{,}048\ \text{GiB} = 2\ \text{TiB}
$$

It sits in a **data warehouse**, a database built for questions that read many rows at once. This one charges for the data each query reads. We will use 6.25 dollars per TiB, the price on the [BigQuery pricing page](https://cloud.google.com/bigquery/pricing) for queries billed by data read (US, checked 23 December 2026). We ignore the free amount each month.

An analyst wants the clicks of last week and writes this:

```sql
SELECT *
FROM clicks
LIMIT 100;
```

`LIMIT 100` feels safe. But the pricing page says that you pay for the data in the columns you select, even if you set a `LIMIT`. This query is charged for the whole table: $2 \times 6.25 = 12.50$ dollars to see 100 rows.

The missing line is:

```sql
WHERE clicked_on BETWEEN '2026-12-14' AND '2026-12-20'
```

If the table is stored by day, the warehouse reads 7 days: $7 \times 2 = 14$ GiB. That is $14 / 1{,}024 = 0.0137$ TiB, and it costs about **0.085 dollars**, 146 times less.

A dashboard that refreshes every 15 minutes runs 96 times a day. Without the filter that is $96 \times 12.50 = 1{,}200$ dollars. With it, $96 \times 0.0854 = 8.20$. If the table has 20 equal columns and we need one, we read only $14 / 20 = 0.7$ GiB.

So the first rule is short: **name the columns, and filter on the way the table is split.**

## 2. Storage on one side, machines on the other

In a classic database, one server holds the data and does the work. Modern warehouses split the two. The data lies as column files in shared storage. The machines that run queries, called **compute**, are borrowed for each query. BigQuery's documentation calls this the [separation of storage and compute](https://docs.cloud.google.com/bigquery/docs/storage_overview).

Teams can then share files without sharing machines. The price is that **every read crosses a network**.

![Left, one server holds the data and does the work. Right, two groups of machines read the same files over a network](../images/storage-and-compute.svg)

On the right the nightly job cannot slow down the report, but every byte crosses the yellow line.

A **cluster** is a group of machines, here called **workers**, that share one job. Spark is the best-known tool for one. A warehouse hides its workers, but underneath it does the same things.

## 3. Partitions: skip whole folders

A **partition** is a part of a table that is stored apart from the rest, chosen by the value of one column. The simplest form is a folder for each day:

```text
clicks/
  clicked_on=2026-12-14/data.parquet
  clicked_on=2026-12-15/data.parquet
```

When a query asks for 15 December, the engine compares names and opens one folder. This is called **partition pruning**.

### What the filter must look like

The engine can only prune if it can work out the partitions **before** it reads any rows. BigQuery's page on [querying partitioned tables](https://docs.cloud.google.com/bigquery/docs/querying-partitioned-tables) (checked 23 December 2026) gives clear cases:

| Filter | Prunes? | Why |
|---|---|---|
| `ts >= '2026-12-14'` | yes | a constant, known at the start |
| `ts > CURRENT_TIMESTAMP() - INTERVAL 1 DAY` | yes | fixed for the whole query |
| `ts + INTERVAL 1 DAY > CURRENT_TIMESTAMP()` | no | the column is inside a calculation |
| `ts = (SELECT max_ts FROM other)` | no | known only after another query has run |

The second and third rows mean the same to a person, but not to the engine. As in lesson [3.25](25-b-tree-indexes.md), leave the column alone on one side. Which functions are allowed differs between engines, so **check what will be read.** BigQuery offers a dry run, which reports the bytes and runs nothing. DuckDB and Spark show it in the plan.

A table can also protect itself. With BigQuery's setting [`require_partition_filter`](https://docs.cloud.google.com/bigquery/docs/managing-partitioned-tables) it refuses a query that has no such filter.

### How small should a partition be?

Each partition has a fixed price: a folder to list, files to open, a footer to read. Take a job with 50 workers that writes one year of data, 100 GiB, partitioned by day. Each worker holds some rows of every day, so each writes a file into each folder:

$$
50 \times 365 = 18{,}250 \text{ files}, \qquad \frac{100 \times 1{,}024\ \text{MiB}}{18{,}250} \approx 5.6\ \text{MiB each}
$$

The usual cure is to send all rows of one day to one worker before writing: 365 files of about 281 MiB, at the price of a shuffle (section 5).

The tools differ in their advice. DuckDB's page on [partitioned writes](https://duckdb.org/docs/2.0/data/partitioning/partitioned_writes.html) recommends at least 100 MB per partition. BigQuery's page on [partitioned tables](https://docs.cloud.google.com/bigquery/docs/partitioned-tables) warns against partitions of less than about 10 GB, and sets a limit of 10,000 partitions per table (both checked 23 December 2026).

By that second advice our days of 2 GiB are too small. Months, of about 60 GiB, would fit it better. A question about seven days then reads more, but the next section wins most of that back.

## 4. Clustering: sort inside the partition

Partitioning by customer fails, because each folder would be tiny. **Clustering** helps here. It means storing rows with similar values close together, so that the smallest and largest value of each block become useful.

Take one day of 2 GiB, stored as 16 blocks of 128 MiB. If the rows lie in order of arrival, customer 4021 may be in any block. If the day is sorted by customer, their rows sit together, in one block, or two if they fall across an edge. For seven days that is at most $7 \times 2 \times 128 = 1{,}792$ MiB, or 1.75 GiB, against 14 GiB.

Several columns work like a composite index. Sorting by `(customer_id, product_id)` helps a filter on the customer, or on both, but hardly one on the product alone. [BigQuery](https://docs.cloud.google.com/bigquery/docs/clustered-tables) allows up to four columns.

| | Partitioning | Clustering |
|---|---|---|
| Good for | dates, a few hundred to a few thousand values | columns with very many values |
| Cost known before the query runs | yes, whole partitions | not exactly, it depends on the blocks |
| Replace or delete one part | easy, swap one partition | must rewrite files |

The last row is easy to overlook. A pipeline can rebuild one day without touching the rest, and lesson [3.23](23-orchestration-and-backfills.md) depends on that. So a date is the natural first choice for a partition.

## 5. The shuffle: when rows must travel

When workers filter rows, each can ignore the others. A sum per shop is different. The rows of one shop lie in many files, read by many workers. A **shuffle** sends each row to the worker that owns its key. Grouping, joining and removing duplicates usually need one. It is expensive because rows are written to disk, sent over the network and read again. And no worker can finish its sum until all the others have sent their share.

All workers must agree on the owner without talking. So each one calculates

$$
\text{owner} = \text{hash}(\text{key}) \bmod W
$$

where $W$ is the number of workers and a **hash** turns any value into a number that looks random, but is always the same for the same value.

### Work one out by hand

Twelve sales, with the shop as the key. Three workers have read four rows each:

| Worker | Rows it has read |
|---|---|
| 0 | A A A A |
| 1 | A A A B |
| 2 | A B C D |

Say the hash sends A to worker 0, B and D to worker 1, and C to worker 2. All 12 rows enter the shuffle (a few stay where they were). Worker 0 ends up with 8 rows, worker 1 with $2 + 1 = 3$, and worker 2 with 1.

Even would be 4 each. The job ends when the **slowest** worker ends. This uneven load is called **skew**, and A is a **hot key**.

Adding workers does not help. With 100 workers, all 8 rows of A still go to one of them.

### Fix 1: add up before you send

Worker 0 can add up its four rows of A and send one record: "A, 4 sales". The others do the same:

![Twelve rows become seven records by adding up on each worker before the shuffle](../images/shuffle-local-sum.svg)

The records are $1 + 2 + 4 = 7$ instead of 12. The 8 rows of A became 3. **After local adding, a key can never bring more than one record per worker,** however hot it is. Spark does this for you. This works when partial answers can be combined. An average is not the average of averages (lesson [3.27](27-fast-enough.md)), but we can send the sum and the count, and divide at the end.

### Where fix 1 fails: counting different customers

Now ask for the number of **different** customers of shop A. On worker 0 its rows belong to customers 1, 1, 2, 3, on worker 1 to 1, 2, 4, and on worker 2 to 1.

Counting locally gives 3, 3 and 1. Adding those gives 7, but the truth is 4: customers 1, 2, 3 and 4. The workers must send the customer numbers themselves. They can drop only the repeats they see, so 8 rows become $3 + 3 + 1 = 7$ records.

So `COUNT(DISTINCT customer)` can be far slower than `SUM(amount)`. If you can accept a small error, use the approximate version, such as `approx_count_distinct` in Spark and DuckDB. It sends a small summary that **can** be combined.

### Fix 2: split the hot key

If local adding cannot help, give the hot key more than one owner. Send the rows of A to workers 0 and 2 in turn, four each. Worker 0 now has 4 rows, worker 1 still has 3, and worker 2 has 4 of A and 1 of C, so 5. The largest load fell from 8 to 5. The price is a second step, since two workers now hold half of A and their results must be combined. For a distinct count, send each *customer* of A to a fixed half, so that nobody is counted in both. This trick is often called **salting**.

## 6. Joins: bring the small table to the big one

To join sales with products, matching rows must meet on one worker.

**Shuffle join.** Send both tables through a shuffle on the join key. Every worker then joins its own keys.

**Broadcast join.** Leave the big table where it is, and send a full copy of the small one to every worker. Each builds a hash table from it and joins its own sales.

Let the big table have size $B$ and the small one $S$, over $W$ workers. In a shuffle a row stays where it is with chance $1/W$, so

$$
\text{shuffle moves } (B + S)\,\frac{W-1}{W}, \qquad \text{broadcast moves } S\,(W-1)
$$

For the second formula, assume each worker already holds an equal share of the small table. Compare the two, multiply by $W$ and divide by $W - 1$. Broadcast moves less when $SW < B + S$, which is

$$
S\,(W-1) < B
$$

**An example.** Sales are 500 GiB, products 0.05 GiB, and there are 20 workers. A shuffle moves $500.05 \times 19/20 = 475$ GiB. A broadcast moves $0.05 \times 19 = 0.95$ GiB. With two tables of 100 GiB, the shuffle wins: 190 GiB against 1,900.

The formula says that, for 500 GiB of sales, broadcasting pays up to $S = 500/19 = 26$ GiB. Do not trust that. It counts only the network, and each worker must also **hold** the small table in memory. Spark is careful and broadcasts by itself only up to 10 MB ([Spark 4.3 tuning guide](https://spark.apache.org/docs/latest/sql-performance-tuning.html), checked 23 December 2026). With a hint you can ask for more.

Broadcasting also removes skew, because the big table never moves.

## 7. Build it

In our script each worker is a list:

```python
def owner(key, workers):
    """The worker that must receive this key. The same answer in every process."""
    return zlib.crc32(repr(key).encode()) % workers


def shuffle(outboxes, workers, route=owner):
    """Send (key, value) records to their owners. Return inboxes, moved, loads."""
    inboxes = [[] for _ in range(workers)]
    for outbox in outboxes:
        for key, value in outbox:
            inboxes[route(key, workers)].append((key, value))
    loads = [len(inbox) for inbox in inboxes]
    return inboxes, sum(loads), loads
```

There is a trap in the first function. Python's own `hash()` gives a different answer for text in each new process, unless you fix a setting. Two workers would then disagree about the owner of "A", and you would get two half sums without any error. `zlib.crc32` always gives the same number for the same bytes.

Fix 1 is one line more. Before the shuffle, `shuffled_sum` runs

```python
chunks = [add_up(chunk) for chunk in chunks]
```

and after it, `add_up` runs again on what arrived. For the distinct count, the local step may only drop repeated pairs.

The script also has `split_key_sum` for fix 2, `join_moves` for the two joins, and `read_days`, which decides from a folder's name and skips the file before it is opened. That single `continue` is partition pruning.

## 8. The lab

> Run it yourself: `python code/shuffle_lab.py`

**Part 1, pruning.** The orders of a made-up year are written as one file per day. We ask for one week twice: by reading everything and filtering, and by filtering on the folder names. Work out the number of files first, then compare files and bytes.

**Part 2, the shuffle.** We make 80,000 sales over about 200 shops. One shop, "web", gets a share of 0, 0.5 or 0.9 of all rows. We compute the money per shop in three ways (plain, local adding first, hot key split) and the different customers per shop in two. Every sum is checked against one made without workers. We watch two numbers:

- **moved**, the records sent through the shuffle, which stands for network and disk
- **largest load**, the records on the busiest worker, which stands for waiting. Compare it with moved divided by 8, the even load.

How to read it:

- If the largest load rises with the hot share while moved stays the same, that is pure skew.
- If local adding lowers both and the hot share stops mattering, the sum did not need splitting. The second trip of the split key is then extra work for nothing.
- For the distinct count, a small gap means there were few repeats to drop.

**Part 3, joins.** We join order lines with the small product table, and orders with the larger customer table, on 2, 8 and 32 workers. Predict the winner of each case with $S(W-1) < B$, in rows, before you look. The rule can miss close to the line, because a hash is not perfectly even. The lab counts rows, not seconds, because nothing crosses a network here.

## 9. The same thing in real tools

**DuckDB** reads such folders on one machine with `read_parquet('parts/*/*.parquet', hive_partitioning = true)`. The `column=value` names are called [Hive partitioning](https://duckdb.org/docs/2.0/data/partitioning/hive_partitioning.html), after an older tool.

> Run it yourself: `python code/shuffle_lab.py --duckdb` (needs `duckdb`)

The script runs `EXPLAIN ANALYZE` with four filters: none, a plain range, the same range wrapped in a function, and a filter on another column. In each plan, look at the files the scan names. The filter on `status` cannot skip a folder. The wrapped range shows whether your version prunes through a function.

**PySpark** does the same on a cluster, or on your laptop pretending to be one:

```python
from pyspark.sql import functions as F

items = (
    spark.read.parquet("items_by_day")
    .where(F.col("ordered_on").between("2026-03-01", "2026-03-07"))
    .select("product_id", "qty", "unit_price_pence")
)
products = spark.read.parquet("products")

report = (
    items.join(F.broadcast(products), "product_id")
    .groupBy("category")
    .agg(F.sum(F.col("qty") * F.col("unit_price_pence")).alias("revenue_pence"))
)
report.explain("formatted")
report.write.parquet("revenue_by_category")
```

No rows are processed until the last line. From this **lazy plan**, Spark can move the date filter down to the folders and read only the columns it needs.

In the plan, look for these names:

- `PartitionFilters` on the scan. If it is empty, you are reading every day.
- `Exchange`, Spark's word for moving data. A shuffle is `Exchange hashpartitioning`, a broadcast is `BroadcastExchange`.
- `HashAggregate` before and after the `Exchange`. The first is the local adding of fix 1.

**What Spark repairs by itself.** While running, Spark can split a skewed part in a sort-merge join (adaptive query execution, on by default). A part counts as skewed only if it is more than 5 times the median part **and** more than 256 MB. So a part of 200 MB among parts of 10 MB is left alone.

### The same ideas under other names

Your job will probably use one of five warehouses. All of them store columns, skip files and shuffle rows. They differ in how they charge and in what they call things (all pages checked 23 December 2026):

| | You pay for | How it skips data |
|---|---|---|
| **BigQuery** | data read, or reserved compute | partitions and clustering |
| **[Athena](https://aws.amazon.com/athena/pricing/)** (AWS) | data read, 5 dollars per TB in the example on its page, at least 10 MB per query. Or reserved compute | folders and Parquet footers in your own S3 bucket |
| **[Snowflake](https://docs.snowflake.com/en/user-guide/warehouses-overview)** | the time a "virtual warehouse" (a group of machines) runs, by the second, at least 60 seconds per start | [micro-partitions](https://docs.snowflake.com/en/user-guide/tables-clustering-micropartitions) of 50 to 500 MB before compression, cut automatically. A clustering key is optional |
| **[Databricks SQL](https://docs.databricks.com/aws/en/compute/sql-warehouse/create)** | the time a SQL warehouse runs, also when it is idle | statistics in Delta tables, and [liquid clustering](https://docs.databricks.com/aws/en/delta/clustering) with up to four keys in place of partitions |
| **Redshift** (AWS) | in its [serverless form](https://docs.aws.amazon.com/redshift/latest/mgmt/serverless-billing.html), the seconds that queries run, at least 60 | sort keys, which are our clustering |

**Paying for data or paying for time** changes which mistake is expensive. Take the dashboard from section 1, with 96 refreshes a day. When you pay for data, a missing filter is the danger: 1,200 dollars or 8.20.

Now pay for time. Say each refresh runs for 10 seconds on a Small warehouse, which costs 2 credits per hour, and it goes to sleep after 60 idle seconds. Each refresh then keeps it awake for 70 seconds:

$$
96 \times 70 = 6{,}720\ \text{s} = 1.87\ \text{hours}, \qquad 1.87 \times 2 = 3.7\ \text{credits}
$$

Only 16 of those 112 minutes are work. If nobody sets the sleep, it runs all day: $24 \times 2 = 48$ credits, for the same answers. So here **the danger is an idle machine.** Look at the sleep setting first, and let several dashboards share one warehouse.

**Redshift adds one idea.** You can do the shuffle *before* the query, when the table is loaded. With [`DISTSTYLE KEY`](https://docs.aws.amazon.com/redshift/latest/dg/c_choosing_dist_sort.html), rows with the same key always sit on the same machine, so two big tables that share that key join without moving. `ALL` stores a full copy of a table on every machine, which is a broadcast paid in advance. Each table has only one such key, and a hot key makes one machine full for good. The default, `AUTO`, chooses for you.

**Which one?** Usually the one where your data and your team already are. Athena suits rare questions about files in S3, because nothing runs in between. A warehouse paid by time suits steady work all day. Compare them on ten of your own queries, not on a public benchmark. The cloud lessons of course 9 show the AWS and Google ones in use: [9.33](../../09-cloud-kubernetes/advanced/33-aws-for-ml.md) and [9.35](../../09-cloud-kubernetes/advanced/35-google-cloud-for-ml.md).

## 10. One machine or a cluster?

A cluster brings start-up time, shuffles and new kinds of errors. So start from the job:

1. **How much does it read, after pruning?** Not how big the table is.
2. **How much must be in memory at once?** A sum per category needs one number per category. A join needs its smaller side.
3. **How long may it take?**

**A worked decision.** The nightly report reads 60 GiB after pruning. As an example, say one large machine reads 1 GiB per second, so it needs 60 seconds. Ten workers need 6 seconds of reading, plus the start of the cluster, say 60 seconds, plus the shuffle. The cluster is slower and costs more.

Then all 1,024 nights must be computed again. That is $1{,}024 \times 60 = 61{,}440$ GiB, or about 17 hours on one machine. Ten workers finish in about 1.7, and one minute of start-up no longer matters.

There is a third choice. The nights are independent, so ten separate machines can each take 102 or 103 of them and run the same simple program, with no shuffle. **If a job splits into parts that never need each other's rows, you need many machines, but not a cluster.**

A cluster earns its place when the big step is itself a shuffle: joining two huge tables, or removing duplicates over the full history. Which platform to buy belongs to lesson 11.26 (Build or buy).

## 11. Where it breaks

**Missing keys.** In our shop about 5% of orders are guest checkouts with no customer. To a hash, empty is a value like any other, so in a shuffle join all guests may go to one worker, where they match nothing. Filter them out before an inner join.

**Partitioning on the wrong date.** If the folders use the date a row arrived and people filter on the order date, nothing is pruned. If they use the order date, a late order changes an old folder. Choose the date people filter on, and plan for late rows.

## Exercises

**1. By hand.** A table has 730 daily partitions of 4 GiB. A query reads 30 days and 3 of 12 equal columns. What does it cost at 6.25 dollars per TiB, and what does the whole table cost? (Answer: $30 \times 4 \times 3/12 = 30$ GiB, which costs $30/1{,}024 \times 6.25 = 0.18$ dollars. The full table is 2,920 GiB, or 2.85 TiB, and costs 17.82 dollars.)

**2. By hand.** Five workers hold these rows: `X X Y`, `X X X`, `X Y Z`, `X X X`, `Z Z X`. How many records enter the shuffle for a sum, without and with local adding? How many of them are X? (Answer: 15 without, of which 10 are X. With it, $2 + 1 + 3 + 1 + 2 = 9$, of which 5 are X, one per worker.)

**3. Choose the join.** The big table has 40 GiB, the small one 3 GiB, and there are 10 workers with 8 GiB of memory each. Which join moves less, and would you use it? (Answer: broadcast moves $3 \times 9 = 27$ GiB, shuffle $43 \times 0.9 = 38.7$. But 3 GiB grows when unpacked into a hash table, which is a risk with 8 GiB. First cut the small table to the columns and rows you need.)

**4. Repair it.** Rewrite this filter so that it can prune on `ts`: `WHERE FORMAT_DATE('%Y-%m', ts) = '2026-03'`. (Answer: `WHERE ts >= '2026-03-01' AND ts < '2026-04-01'`.)

**5. Harder.** Write `split_key_distinct`. It must spread the hot shop and still count each customer once. Test it against `shuffled_distinct` with a hot share of 0.9. (Hint: choose the part from the customer, `owner(customer, parts)`, not by taking turns.)

## Check yourself

<details>
<summary>199 of 200 tasks finish quickly and the last one runs on and on. Will twice as many workers help?</summary>

Probably not. One key, or an empty key, has most of the rows, and all of them go to one worker.
</details>

<details>
<summary>Why can local adding speed up a sum but not always a distinct count?</summary>

Partial sums can be added. Partial distinct counts cannot, because the same customer may be counted on two workers.
</details>

## Summary

- Partitions let the engine skip whole folders. In our example that cuts 12.50 dollars to about 0.085.
- Partition by a date, not too finely. Cluster by columns with many values.
- A shuffle sends each key to one owner. A hot key overloads that owner, and more workers do not help.
- Add up before you send, broadcast the small table, and split a hot key only when both fail.
- If the parts of a job never need each other's rows, you do not need a cluster.

**Next: [3.30 Spark in Practice](30-spark-in-practice.md).** You can say on paper what a cluster has to move. Next we write such a job in Spark, and see why counting the rows after each step makes it do the same work again and again.

## Further reading

- [BigQuery: introduction to partitioned tables](https://docs.cloud.google.com/bigquery/docs/partitioned-tables) and [clustered tables](https://docs.cloud.google.com/bigquery/docs/clustered-tables). Clear on when to use which.
- [Spark SQL performance tuning](https://spark.apache.org/docs/latest/sql-performance-tuning.html). The defaults and the rules for skewed joins.

