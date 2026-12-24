# 3.30 Spark in Practice

Here is an example. A notebook reads a year of orders, which takes 10 minutes. It cleans them (5 minutes), joins them with the customers (10 minutes) and writes the result. After each step the author adds a `count()`, to be sure that no rows were lost.

The job should take 25 minutes. It takes 75.

Nothing is broken. The three counts make Spark do most of the work again. This lesson explains why, and shows the other habits that decide what a Spark job costs.

By the end you will be able to:

- say which lines of a Spark program start work, and what they do again
- work out the tasks and rounds of a stage on paper
- keep filters readable for Spark, and rows away from the driver
- write a table by day without thousands of small files, and without deleting the other days
- find the slow part of a job in the Spark UI with four questions

**You need:** shuffles, skew and broadcast joins (lesson [3.29](29-warehouses-and-clusters.md)), column files (lesson [3.28](28-column-files.md)), and pandas. **Time:** about 2.5 hours.

The code is in [`code/spark_lab.py`](../code/spark_lab.py). The main part needs only Python. Facts about Spark come from the documentation of **version 4.3.0**, read on 24 December 2026.

## 1. A plan, not a result

In pandas, `df[df.status == "paid"]` gives you rows. In Spark, the same step gives you a **DataFrame** that holds no rows. It holds a plan: "read these files, then keep the paid orders".

There are two kinds of calls:

- A **transformation** adds a line to the plan: `where`, `filter`, `select`, `withColumn`, `join`, `groupBy` with `agg`.
- An **action** runs the plan: `count`, `show`, `collect`, `toPandas`, and every write.

The [Spark programming guide](https://spark.apache.org/docs/latest/rdd-programming-guide.html) says it in one sentence: "All transformations in Spark are lazy, in that they do not compute their results right away."

Being lazy has a good side. Spark sees the whole plan before it starts, so it can move a filter to the front and leave out columns that nobody uses. Polars and DuckDB (lesson [3.27](27-fast-enough.md)) do the same.

It also has a surprising side. **When an action has ended, its rows are gone.** Spark keeps the answer, such as the number 5,000,000, but not the table behind it. The next action starts from the first line of the plan, at the files.

## 2. The 75 minutes, by hand

The notebook has four actions. Each one runs every step before it:

| Action | Steps it runs | Minutes |
|---|---|---|
| count after reading | read | 10 |
| count after cleaning | read, clean | 10 + 5 = 15 |
| count after joining | read, clean, join | 10 + 5 + 10 = 25 |
| write | read, clean, join | 25 |
| | | **75** |

We leave out the time of the write itself. We also assume that each count costs as much as the full step. A real count can be cheaper, because it may need fewer columns.

### Keep the rows with a cache

`clean.cache()` asks Spark to keep the cleaned rows on the machines of the cluster. It is lazy too: the first action that needs those rows fills the cache.

Suppose that reading from the cache costs nothing:

- count after reading: 10. This does not touch the cleaned rows, so the cache is still empty.
- count after cleaning: 15. This fills the cache.
- count after joining: 10, only the join.
- write: 10, only the join, again.

That makes 45 minutes. Now take out the three counts instead. Only the write is left: **25 minutes**, without any cache.

So the first repair is to **ask fewer questions**. The cache comes second, for a table that you really use more than once.

A cache is not free either. The [documentation of `cache`](https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.cache.html) says that the rows go to memory, and to disk if they do not fit. That memory is then missing for joins and sums, so call `unpersist()` when you are done.

And if you do want the number of rows? Count the finished table once, after the write. Or read it in the Spark UI (section 7).

## 3. Job, stage, task

To predict the cost of a plan, you need three words. They come from the glossary of the [cluster overview](https://spark.apache.org/docs/latest/cluster-overview.html).

- A **job** is the work that an action starts.
- A **stage** is a part of a job in which no row has to travel. Where rows must travel, in a shuffle, one stage ends and the next begins.
- A **task** is one stage's work on one piece of the data. One core runs one task at a time.

Spark calls such a piece a **partition**. Careful: the folder per day of lesson 3.29 has the same name. A folder is a place on disk. A Spark partition is the share of the rows that one task works on.

![One job with two stages. Four tasks read, filter, join and add up. After the shuffle, two tasks add up again and write](../images/spark-stages.svg)

Reading, filtering, joining with a broadcast table and adding up before you send all fit in the first stage.

### Count the tasks by hand

Our year of orders has 10 GiB. Spark cuts files into pieces of at most 128 MiB ([tuning guide](https://spark.apache.org/docs/latest/sql-performance-tuning.html), setting `spark.sql.files.maxPartitionBytes`):

$$
\frac{10 \times 1{,}024}{128} = 80 \text{ tasks}, \qquad \frac{80}{16 \text{ cores}} = 5 \text{ rounds}
$$

If a task takes 20 seconds (an example), the stage takes about $5 \times 20 = 100$ seconds. With more than 80 cores, the extra ones do nothing.

After the shuffle, suppose 2 GiB are left, in parts of 64 MiB. That is $2 \times 1{,}024 / 64 = 32$ tasks, or 2 rounds.

Where does the number of parts come from? Spark starts with 200 (`spark.sql.shuffle.partitions`). While the job runs, it looks at the real sizes and merges small parts. This is part of **adaptive query execution**, which is on by default. One detail is easy to miss. The target size is 64 MB, but by default Spark ignores it when it merges, and only keeps parts above 1 MB, so that all cores stay busy. The target counts when you set `spark.sql.adaptive.coalescePartitions.parallelismFirst` to `false`, which the tuning guide recommends on a busy cluster.

### The last task decides

Stage 2 starts only when **every** task of stage 1 has ended. So a stage is as slow as its slowest task. If 79 tasks take 20 seconds and one takes 10 minutes, the stage takes at least 10 minutes. That is skew, and lesson 3.29 has the cures.

## 4. Where does my code run?

A Spark program has two kinds of processes:

- The **driver** is the process that runs your script. It holds the plan and hands out tasks.
- The **executors** are processes on the other machines. They hold the rows and run the tasks.

`collect()` and `toPandas()` bring **all** rows to the driver, one machine.

Take 50,000,000 rows of 100 bytes. That is 5,000,000,000 bytes, or 5 GB, on their way to a process that may have much less memory. The setting [`spark.driver.maxResultSize`](https://spark.apache.org/docs/latest/configuration.html) stops a job whose results are larger than 1 GiB in total. Do not raise the limit. Ask a different question:

```python
# all rows travel to one machine, and pandas adds them up
sales.toPandas().groupby("city")["value_pence"].sum()

# the executors add up, and one row per city travels
sales.groupBy("city").agg(F.sum("value_pence")).toPandas()
```

**Bring back sums, not rows.** To look at some data, use `show(20)`.

## 5. Python functions are closed boxes

`F.col("ordered_on").between(first, last)` is a description that Spark can read. It sees that only seven folders can match and opens 7 instead of 365.

You can also wrap your own Python function and use it on a column. This is a **UDF**, a user-defined function:

```python
@F.udf(returnType="boolean")
def in_week(day):
    return first <= day <= last

orders.where(in_week("ordered_on"))
```

The answer is the same. But Spark cannot look inside `in_week`. So it reads all 365 folders, sends the values to a Python process, and gets back true or false. (The documentation does not say this about folders. We took it from [Spark's source code](https://github.com/apache/spark/blob/master/sql/core/src/main/scala/org/apache/spark/sql/execution/datasources/PruneFileSourcePartitions.scala), which leaves Python UDFs out when it chooses the folders.)

Since version 4.2, Spark uses Arrow (lesson 3.28) by default to carry values to a UDF and back ([documentation of `udf`](https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.functions.udf.html)). That makes the trip cheaper, but it does not open the box.

So the order of choice is:

1. **Built-in functions** from `pyspark.sql.functions`. Search the list before you write your own.
2. **A pandas UDF**, which gets a whole block of values at once, when you need a Python library.
3. **A plain UDF**, one row at a time, as the last choice.

## 6. Writing without 73,000 files

The result should be stored by day, one folder for each: `.write.partitionBy("ordered_on")`.

Each task writes its own files. If a task holds rows of 365 days, it opens a file in 365 folders. With 200 tasks that can make up to

$$
200 \times 365 = 73{,}000 \text{ files}
$$

Lesson 3.28 showed what that costs the next reader. The cure is one step before the write:

```python
report.repartition("ordered_on").write.partitionBy("ordered_on")
```

`repartition("ordered_on")` moves rows between tasks, so that all rows of one day are in one task. `partitionBy("ordered_on")` decides the folders. Together they give about one file per day: 365. The price is one more shuffle, and a huge day makes one slow task.

### The trap when you repeat one day

Lesson [3.23](23-orchestration-and-backfills.md) taught you to rebuild one day and leave the others alone. So you filter on 7 January, and write with `mode("overwrite")`. The next morning the table holds one day. The other 364 are gone.

By default Spark works in **static** mode: it deletes the old folders that the write covers, here all of them, and then writes. The [configuration page](https://spark.apache.org/docs/latest/configuration.html) describes the other choice for `spark.sql.sources.partitionOverwriteMode`. In **dynamic** mode Spark only overwrites the partitions "that have data written into it at runtime". You can set it for one write:

```python
.option("partitionOverwriteMode", "dynamic")
```

Dynamic mode has its own gap. Suppose every order of 9 January was cancelled after the first load. Your new result has no row for that day, so Spark does not touch the folder, and the old, wrong rows stay. After a repair, compare the days you wanted to rebuild with the days that were written.

## 7. Read the Spark UI with four questions

While a program runs, Spark serves a page at `http://<driver>:4040`. After the program ends it is gone, unless your team runs a history server. Four questions are enough to start. The [web UI guide](https://spark.apache.org/docs/latest/web-ui.html) describes every tab.

**1. Which stage took longest?** Open **Jobs**, click the longest job, and look at the duration in its list of stages. Work on that stage only. One action can show up as several jobs, for example with an extra one for a broadcast table. The **SQL** tab lists which jobs belong to one query.

**2. Is the slowest task far from the median?** Click the stage. The table of summary metrics has a row for duration, with columns from the smallest value over the median to the largest. If the largest is close to the median, the work is spread evenly: read less, or use more cores. If it is many times the median, you have skew, and more cores will not help.

**3. How many bytes were read and shuffled?** The list of stages has the columns **Input**, **Shuffle read** and **Shuffle write**. Compare them with your sum on paper. If you expected a week and Input shows the whole year, a filter did not reach the folders. Look at `PartitionFilters` in the plan (lesson 3.29).

**4. Is there spill?** When a task has too little memory for its part, it writes some of it to disk and reads it back. This is **spill**. The stage page shows it as "Shuffle spill (disk)". A lot of spill means that the parts are too large for the memory: make more and smaller parts, or drop columns earlier.

Two tabs help further. **SQL** also shows the plan as a picture, with the output rows of many steps, which can replace a `count()`. If the **same** read shows up under many queries, you have found the problem of section 2. **Storage** lists what is in the cache.

## 8. Build it

A frame holds a list of steps and a meter, and no rows. A transformation copies the list and adds one step:

```python
class Frame:
    def __init__(self, steps, meter):
        self.steps, self.meter = steps, meter

    def _add(self, *args, **kwargs):
        return Frame([*self.steps, Step(*args, **kwargs)], self.meter)

    def where(self, column, test):
        return self._add("where", f"where {column} {test.text}", column=column, test=test)
```

An action calls `_run`, which walks through the list from the first step. That gives us the 75 minutes. A `cache` step remembers its rows, and later runs start there.

The meter counts folders read, rows read, rows shuffled and files written. We count work and not seconds, because our "cluster" is one process.

Before a plan runs, `optimise` goes over it once:

```python
for step in rest:
    if step.kind == "where" and step.column == DAY and may_move:
        day_tests.append(step.test)
        continue
    kept.append(step)
    if (step.kind == "cache"
            or (step.kind == "with_column" and step.column == DAY)
            or ...):
        may_move = False
```

A filter on the day moves into the read, where it is decided from the folder's name. Three examples of what stops it:

- **A step that makes a new day column.** The filter means the new day, not the folder.
- **A cache.** The cache must hold all rows, because another query may ask for another week.
- **A Python function.** `where_python` holds a function, and the engine cannot know which column it uses. That is the closed box of section 5.

`explain(frame)` prints the plan after this step. `stages(frame)` cuts it where rows travel, at a sum and at a repartition.

### The lab

> Run it yourself: `python code/spark_lab.py`

First the script checks the sums of this lesson and the small shop. Its paid orders are worth 2,900 on 5 January, 3,300 on the 7th and 5,400 on the 12th, together 11,600 pence. Then it runs three experiments on a made-up year with 5,000 orders. If the variants of an experiment give different rows, the script stops.

**1. Four actions, or one.** The program of section 2, with rows read in place of minutes. Predict before you look: how often is each version going to read the table? The fourth line has a cache but no counts. If it reads as much as the third line, the cache saved nothing, because it was used only once.

**2. One week, asked in three ways.** In which of the three plans does the filter stand under the read? Then compare the folders.

**3. Writing the report by day.** Revenue per day and city, written once as it comes out of the sum, and once after a repartition. Look at three numbers together. Files should fall to one per day. Rows shuffled and stages should rise, and that is the price. It is a good trade for a table that is read often.

## 9. The same job in PySpark

This is the job from the script. **It was checked against the documentation of Spark 4.3.0, and not run.** It rebuilds the days from `first` to `last`:

```python
from pyspark.sql import functions as F

ORDERS = ("order_id BIGINT, customer_id BIGINT, status STRING, "
          "value_pence BIGINT, ordered_on DATE")
CITIES = "customer_id BIGINT, city STRING"

def spark_report(orders, customers):
    paid = orders.where(F.col("status") == "paid")
    return (
        paid.join(F.broadcast(customers), "customer_id", "left")
        .groupBy("ordered_on", "city")
        .agg(F.sum("value_pence").alias("value_pence"))
    )

def spark_job(spark, orders_path, customers_path, report_path, first, last):
    orders = (
        spark.read.schema(ORDERS).parquet(orders_path)
        .where(F.col("ordered_on").between(first, last))
    )
    customers = spark.read.schema(CITIES).parquet(customers_path)
    report = spark_report(orders, customers)
    report.explain("formatted")
    (
        report.repartition("ordered_on")
        .write.mode("overwrite")
        .option("partitionOverwriteMode", "dynamic")
        .partitionBy("ordered_on")
        .parquet(report_path)
    )
```

- **Where does work start?** Only at `.parquet(report_path)`, the write. `explain` prints the plan and runs nothing.
- **Why a schema?** We say which types we expect. Otherwise Spark takes them from the files, and guesses the type of `ordered_on` from the folder names.
- **Why a left join?** Guest orders have no customer. An inner join would lose them, and with them 2,400 pence of our six orders. They stay as a row with an empty city.
- **How many shuffles?** Two: one for the sum, one for the repartition. The join has none, because the small table is broadcast. Without the hint, Spark broadcasts by itself up to 10 MB.

To run it, you need Java 17 or newer and `pip install pyspark` ([installation page](https://spark.apache.org/docs/latest/api/python/getting_started/install.html)).

> Run it yourself: `python code/spark_lab.py --spark`

It first tests the report with six rows. Then it writes the made-up year, rebuilds one week, and waits, so that you can open the Spark UI on port 4040. Look for `PartitionFilters` and `Exchange` in the printed plan. Then answer the four questions of section 7. The times mean little on such small data, but you learn where the numbers are.

## 10. Test it with six rows

`spark_report` takes DataFrames and returns one. So you can call it with a table you typed by hand:

```python
from pyspark.testing import assertDataFrameEqual

def test_spark_report(spark):
    orders, customers = spark_frames(spark, TINY)
    expected = spark.createDataFrame([
        (date(2026, 1, 5), "London", 2900),
        (date(2026, 1, 7), "London", 800),
        (date(2026, 1, 7), "Leeds", 2500),
        (date(2026, 1, 12), "London", 3000),
        (date(2026, 1, 12), None, 2400)], REPORT)
    assertDataFrameEqual(spark_report(orders, customers), expected)
```

The comparison ignores the order of the rows, unless you ask for it. That suits us, because a shuffle promises no order.

Start with six rows on your laptop, then one real day, then the year. A wrong join key then shows up in the first step, for free.

## 11. Where it breaks

**A cache that nobody reads twice.** It costs memory and saves nothing. A cache that is never released takes room from later steps. Check the Storage tab.

**`coalesce(1)` to get one file.** `coalesce` lowers the number of partitions without a shuffle. The [documentation](https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.coalesce.html) warns that with 1, the computation before it may also run on one node. `repartition(1)` adds a shuffle, but the steps before it stay parallel.

**One bad row after an hour.** A UDF meets an empty value and raises an error. Spark tries the task again, by default four times in total (`spark.task.maxFailures`), and then the job fails. The row is just as bad the fourth time. Handle empty values inside the function. `is not null and f(x)` is not enough: the documentation of `udf` says that such conditions do not protect the function.

**`count()` left in the nightly job.** Replace it by checks on the finished table (lesson [3.24](24-data-quality-and-contracts.md)).

**Random values and the clock.** Spark may run a task again after an error, or run the plan again for a second action. A step that calls `rand()`, or takes the current time inside a UDF, can then give other rows than before. Choose the time once, in the driver, and pass it in as a value.

## Exercises

**1. By hand.** A job reads 48 GiB in pieces of 128 MiB, on 24 cores. How many tasks and how many rounds?

**2. The slow stage.** A stage has 100 tasks on 100 cores. 99 take 10 seconds, and one takes 9 minutes. How long is the stage? Do more cores help?

**3. What starts work?** `filter`, `count`, `withColumn`, `write`, `join`, `show`.

**4. Rewrite the plan.** A colleague loads a table with `toPandas()` to compute one sum per city. Describe a better plan in words.

**5. Harder: extend the optimiser.** Today only filters on the day move. Change `optimise` so that a `where` on any other column also moves in front of a `with_column`. When would the swap be wrong?

<details>
<summary>Answers</summary>

**1.** $48 \times 1{,}024 / 128 = 384$ tasks, and $384 / 24 = 16$ rounds.

**2.** 9 minutes, because the stage ends with its last task. More cores do not help: each task already has its own. Find out which key that task holds.

**3.** `count`, `write` and `show`. The other three only add to the plan.

**4.** Group by city and add up in Spark. Then bring back the result, one row per city.

**5.** When you meet a `where`, walk back over the steps already kept, for as long as the last one is a `with_column` that makes a different column, and insert the filter there. The swap is wrong when the filter uses the column that this step makes: before the step, the column does not exist, or has its old value. A `where_python` must stay where it is.
</details>

## Check yourself

<details>
<summary>You call cache() on a table, and the next line takes no time. Is the table in memory now?</summary>

No. `cache` is lazy. The first action that needs the rows fills it.
</details>

<details>
<summary>A job with a filter on one week reads the whole year. Name two possible reasons.</summary>

The filter is inside a Python function, so Spark cannot use it to skip folders. Or it comes after a cache, which holds the whole year.
</details>

<details>
<summary>What is the difference between repartition("ordered_on") and partitionBy("ordered_on")?</summary>

The first moves rows between tasks, so that each day is in one task. The second decides the folders of the written files.
</details>

<details>
<summary>You rebuild one day with mode("overwrite") and partitionBy. What do you check first?</summary>

That the overwrite mode is dynamic. In static mode, the default, the other days are deleted.
</details>

## Summary

- A Spark DataFrame is a plan. Every action runs the plan from the start, unless a cache holds the rows.
- Ask fewer questions first, and cache second, only what you use more than once.
- A shuffle cuts a job into stages. A stage has one task per piece, and its slowest task decides when it ends.
- Use built-in functions, so that Spark can see your filters. Bring sums to the driver, not rows.
- Before you write by day, repartition by day. To replace single days, use the dynamic overwrite mode.

**Next: [3.31 Table Formats: Files That Act Like a Table](31-table-formats.md).** Spark leaves a folder full of files. Next we see what is still missing before you may call that folder a table.

## Further reading

- [Spark SQL performance tuning](https://spark.apache.org/docs/latest/sql-performance-tuning.html). Partitions, caching and adaptive execution, with every default.
- [Web UI](https://spark.apache.org/docs/latest/web-ui.html). Each tab and each number explained.
- [Testing PySpark](https://spark.apache.org/docs/latest/api/python/getting_started/testing_pyspark.html). The test functions of section 10, with pytest and unittest.
