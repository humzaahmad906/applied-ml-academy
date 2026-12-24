"""The plain Python part was run at full size on 24 December 2026 (Python 3.13). The Spark
part was checked against the documentation of Spark 4.3.0 and has NOT been run.

Lesson 3.30. A small lazy engine that works like Spark: steps make a plan, actions run it.
It counts work (folders, rows, files), not seconds.

    python code/spark_lab.py            # standard library only
    python code/spark_lab.py --spark    # also the PySpark job: needs pyspark and Java 17 or newer
"""
import argparse
import csv
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from shop_data import TINY, make_shop
from shuffle_lab import add_up, owner, shuffle

DAY = "ordered_on"          # the table is stored in one folder per day
SHUFFLE_TASKS = 8           # tasks after a shuffle. Spark starts from 200


# ---------- 1. Sums for paper ----------

def minutes(costs, actions, cache_after=None):
    """Total time when every action starts again from the first step.

    costs: minutes of each step. actions: how many steps each action needs.
    cache_after: number of steps whose result is kept. Reading the cache is free here.
    """
    total, filled = 0, False
    for needed in actions:
        reaches_cache = cache_after is not None and needed >= cache_after
        start = cache_after if filled and reaches_cache else 0
        total += sum(costs[start:needed])
        filled = filled or reaches_cache
    return total


def task_count(size_mib, piece_mib):
    """One task per piece. The last piece may be smaller."""
    return -(-size_mib // piece_mib)


def rounds(tasks, cores):
    """How many times the cores must be filled, if all tasks take equally long."""
    return -(-tasks // cores)


# ---------- 2. The plan ----------

@dataclass
class Meter:
    folders_read: int = 0
    rows_read: int = 0
    rows_shuffled: int = 0
    files_written: int = 0


@dataclass(frozen=True)
class Test:
    """A filter the engine can read: it has a text, and needs one value only."""
    text: str
    check: Callable


def equals(wanted):
    return Test(f"= {wanted}", lambda value: value == wanted)


def between(low, high):
    return Test(f"between {low} and {high}",
                lambda value: value is not None and low <= value <= high)


@dataclass(eq=False)
class Step:
    kind: str
    text: str
    column: str = ""
    test: Test | None = None        # where
    function: Callable | None = None  # where_python, with_column
    table: dict | None = None       # read: day -> rows. join: key -> row
    keys: tuple = ()                # group_sum
    day_tests: tuple = ()           # read: filters moved here by optimise
    saved: list | None = None       # cache: filled by the first action


def optimise(steps):
    """Move filters on the day into the read, as long as no step is in the way."""
    first, *rest = steps
    day_tests, kept, may_move = [], [], True
    for step in rest:
        if step.kind == "where" and step.column == DAY and may_move:
            day_tests.append(step.test)
            continue
        kept.append(step)
        if (step.kind == "cache"
                or (step.kind == "with_column" and step.column == DAY)
                or (step.kind == "group_sum" and DAY not in step.keys)
                or (step.kind == "join" and any(DAY in row for row in step.table.values()))):
            may_move = False
    return [replace(first, day_tests=tuple(day_tests)), *kept]


class Frame:
    """A plan, not a result. Every method below 'actions' runs the plan."""

    def __init__(self, steps, meter):
        self.steps, self.meter = steps, meter

    def _add(self, *args, **kwargs):
        return Frame([*self.steps, Step(*args, **kwargs)], self.meter)

    def where(self, column, test):
        return self._add("where", f"where {column} {test.text}", column=column, test=test)

    def where_python(self, function):
        return self._add("where_python", "where <python function>", function=function)

    def with_column(self, name, function):
        return self._add("with_column", f"with_column {name}", column=name, function=function)

    def join(self, small, key):
        """Left join with a small table, which every task gets in full (a broadcast)."""
        table = {row[key]: row for row in small}
        if len(table) != len(small):
            raise ValueError(f"{key} is not unique in the small table")
        return self._add("join", f"join on {key} (broadcast)", column=key, table=table)

    def group_sum(self, key, value):
        """key is one column name, or a list of names."""
        keys = (key,) if isinstance(key, str) else tuple(key)
        return self._add("group_sum", f"sum {value} by {', '.join(keys)}",
                         column=value, keys=keys)

    def repartition(self, column):
        """Send all rows with the same value to one task."""
        return self._add("repartition", f"repartition by {column}", column=column)

    def cache(self):
        return self._add("cache", "cache")

    # ----- actions -----

    def count(self):
        return sum(len(part) for part in _run(self))

    def collect(self):
        return [dict(row) for part in _run(self) for row in part]

    def write(self, folder, by, overwrite="static"):
        """One CSV file per task and value of by. static removes every old folder first,
        dynamic only the folders that get new rows."""
        if overwrite not in ("static", "dynamic"):
            raise ValueError("overwrite must be static or dynamic")
        parts, folder = _run(self), Path(folder)
        new = {f"{by}={row[by]}" for part in parts for row in part}
        for old in list(folder.glob(f"{by}=*")):
            if overwrite == "static" or old.name in new:
                shutil.rmtree(old)
        for task, part in enumerate(parts):
            by_value = defaultdict(list)
            for row in part:
                by_value[row[by]].append(row)
            for value, rows in by_value.items():
                path = folder / f"{by}={value}" / f"part-{task:05d}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, [name for name in rows[0] if name != by],
                                            extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(rows)
                self.meter.files_written += 1


def read(folders, meter):
    """folders maps a day to its rows. Nothing is read yet."""
    return Frame([Step("read", f"read {len(folders)} folders", table=folders)], meter)


def explain(frame):
    """The plan that will run, as text, from the read to the last step."""
    first, *rest = optimise(frame.steps)
    lines = [first.text]
    lines += [f"  only folders with {DAY} {test.text}" for test in first.day_tests]
    return "\n".join(lines + [step.text for step in rest])


def stages(frame):
    """The steps of each stage. A new stage starts where rows travel."""
    found = [[]]
    for step in optimise(frame.steps):
        if step.kind == "group_sum":
            found[-1].append("add up in each task")
            found.append([step.text])
        elif step.kind == "repartition":
            found.append([step.text])
        else:
            found[-1].append(step.text)
    return found


# ---------- 3. Running it ----------

def _run(frame):
    """Run the plan. Returns a list of parts, one per task."""
    steps, meter = optimise(frame.steps), frame.meter
    filled = [i for i, step in enumerate(steps) if step.saved is not None]
    start = filled[-1] if filled else 0
    parts = steps[start].saved if filled else _open(steps[0], meter)
    for step in steps[start + 1:]:
        if step.kind == "group_sum":
            parts = _group(parts, step, meter)
        elif step.kind == "repartition":
            outboxes = [[(row[step.column], row) for row in part] for part in parts]
            inboxes, moved, _ = shuffle(outboxes, SHUFFLE_TASKS, owner)
            meter.rows_shuffled += moved
            parts = [[row for _, row in inbox] for inbox in inboxes]
        elif step.kind == "cache":
            step.saved = parts
        else:
            parts = [_simple(part, step) for part in parts]
    return parts


def _open(step, meter):
    parts = []
    for day, rows in step.table.items():
        if not all(test.check(day) for test in step.day_tests):
            continue                      # decided from the folder name
        meter.folders_read += 1
        meter.rows_read += len(rows)
        parts.append([{DAY: day, **row} for row in rows])
    return parts


def _simple(part, step):
    """The steps in which no row needs another row of the big table."""
    if step.kind == "where":
        return [row for row in part if step.test.check(row[step.column])]
    if step.kind == "where_python":
        return [row for row in part if step.function(row)]
    if step.kind == "with_column":
        return [{**row, step.column: step.function(row)} for row in part]
    if step.kind == "join":
        names = {name: None for row in step.table.values() for name in row}
        return [{**names, **step.table.get(row[step.column], {}), **row} for row in part]
    raise ValueError(f"unknown step {step.kind}")


def _group(parts, step, meter):
    outboxes = [add_up((tuple(row[k] for k in step.keys), row[step.column]) for row in part)
                for part in parts]
    inboxes, moved, _ = shuffle(outboxes, SHUFFLE_TASKS, owner)
    meter.rows_shuffled += moved
    return [[{**dict(zip(step.keys, key, strict=True)), step.column: total}
             for key, total in add_up(inbox)] for inbox in inboxes]


# ---------- 4. The shop as folders ----------

def order_folders(shop):
    """One folder per day. Each order carries its value. The day is only in the name."""
    value = defaultdict(int)
    for item in shop["order_items"]:
        value[item["order_id"]] += item["qty"] * item["unit_price_pence"]
    folders = defaultdict(list)
    for order in shop["orders"]:
        folders[order[DAY]].append({
            "order_id": order["order_id"], "customer_id": order["customer_id"],
            "status": order["status"], "value_pence": value[order["order_id"]]})
    return dict(sorted(folders.items()))


def city_table(shop):
    return [{"customer_id": c["customer_id"], "city": c["city"]} for c in shop["customers"]]


def paid_only(orders):
    return orders.where("status", equals("paid"))


def revenue_by_day_and_city(orders, cities):
    return (paid_only(orders).join(cities, "customer_id")
            .group_sum([DAY, "city"], "value_pence"))


def in_order(rows):
    return sorted(rows, key=repr)


# ---------- 5. Hand sums ----------

def check_by_hand():
    steps = [10, 5, 10]                      # read, clean, join
    assert minutes(steps, [1, 2, 3, 3]) == 75
    assert minutes(steps, [1, 2, 3, 3], cache_after=2) == 45
    assert minutes(steps, [3]) == 25
    assert (task_count(10 * 1024, 128), rounds(80, 16)) == (80, 5)
    assert (task_count(2 * 1024, 64), rounds(32, 16)) == (32, 2)
    assert (task_count(48 * 1024, 128), rounds(384, 24)) == (384, 16)

    folders, cities, meter = order_folders(TINY), city_table(TINY), Meter()
    orders = read(folders, meter)
    report = revenue_by_day_and_city(orders, cities)
    assert meter == Meter()                  # a plan costs nothing
    assert in_order(report.collect()) == in_order([
        {DAY: "2026-01-05", "city": "London", "value_pence": 2900},
        {DAY: "2026-01-07", "city": "London", "value_pence": 800},
        {DAY: "2026-01-07", "city": "Leeds", "value_pence": 2500},
        {DAY: "2026-01-12", "city": "London", "value_pence": 3000},
        {DAY: "2026-01-12", "city": None, "value_pence": 2400}])
    assert meter == Meter(folders_read=4, rows_read=6, rows_shuffled=5)
    assert len(stages(report)) == 2 and len(stages(report.repartition(DAY))) == 3

    # A filter on the day moves into the read, but not past a cache or a new day column.
    week = between("2026-01-05", "2026-01-11")
    for frame, opened in ((orders.where(DAY, week), 3),
                          (report.where(DAY, week), 3),
                          (orders.where_python(lambda row: week.check(row[DAY])), 4),
                          (orders.cache().where(DAY, week), 4),
                          (orders.with_column(DAY, lambda row: "2026-01-06")
                           .where(DAY, week), 4)):
        meter.folders_read = 0
        frame.collect()
        assert meter.folders_read == opened

    # Repeating one day: static removes the others, dynamic keeps them.
    with tempfile.TemporaryDirectory() as folder:
        one_day = report.where(DAY, equals("2026-01-07")).repartition(DAY)
        for mode, left in (("dynamic", 3), ("static", 1)):
            report.repartition(DAY).write(folder, DAY)
            assert len(list(Path(folder).glob("*/*.csv"))) == 3
            one_day.write(folder, DAY, overwrite=mode)
            assert len(list(Path(folder).iterdir())) == left


# ---------- 6. The lab ----------

def counts_lab(folders, cities):
    print("\n1. Four actions, or one")
    answers = []
    for name, counting, caching in (("count after every step", True, False),
                                    ("the same, clean rows cached", True, True),
                                    ("no counts", False, False),
                                    ("no counts, clean rows cached", False, True)):
        meter = Meter()
        raw = read(folders, meter)
        clean = paid_only(raw).cache() if caching else paid_only(raw)
        joined = clean.join(cities, "customer_id")
        if counting:
            for frame in (raw, clean, joined):
                frame.count()
        answers.append(in_order(joined.collect()))      # stands for the write
        print(f"   {name}: rows read {meter.rows_read}")
    if any(answer != answers[0] for answer in answers):
        raise AssertionError("the variants give different rows")


def filter_lab(folders):
    print("\n2. One week, asked in three ways")
    week, answers = between("2026-03-01", "2026-03-07"), []
    for name, ask in (
            ("built-in filter", lambda f: f.where(DAY, week)),
            ("python function", lambda f: f.where_python(lambda row: week.check(row[DAY]))),
            ("built-in filter after a cache", lambda f: f.cache().where(DAY, week))):
        meter = Meter()
        frame = ask(paid_only(read(folders, meter)))
        print(f"\n   {name}\n      " + explain(frame).replace("\n", "\n      "))
        answers.append(in_order(frame.collect()))
        print(f"      -> folders read {meter.folders_read}, rows read {meter.rows_read}")
    if any(answer != answers[0] for answer in answers):
        raise AssertionError("the filters give different rows")


def files_lab(folders, cities):
    print("\n3. Writing the report by day")
    answers = []
    for name, together in (("as it comes", False), ("repartition by day", True)):
        meter = Meter()
        report = revenue_by_day_and_city(read(folders, meter), cities)
        if together:
            report = report.repartition(DAY)
        with tempfile.TemporaryDirectory() as folder:
            report.write(folder, DAY)
            rows = []
            for path in Path(folder).glob("*/*.csv"):
                with open(path, newline="", encoding="utf-8") as f:
                    rows += [{DAY: path.parent.name, **row} for row in csv.DictReader(f)]
        answers.append(in_order(rows))
        print(f"   {name}: stages {len(stages(report))}, rows shuffled {meter.rows_shuffled}, "
              f"files {meter.files_written}")
    if answers[0] != answers[1]:
        raise AssertionError("the two folders hold different rows")


# ---------- 7. The same job in PySpark (not run, see the first lines) ----------

ORDERS = ("order_id BIGINT, customer_id BIGINT, status STRING, "
          "value_pence BIGINT, ordered_on DATE")
CITIES = "customer_id BIGINT, city STRING"
REPORT = "ordered_on DATE, city STRING, value_pence BIGINT"


def spark_report(orders, customers):
    """Paid revenue per day and city. Takes DataFrames, returns one, starts nothing."""
    from pyspark.sql import functions as F

    paid = orders.where(F.col("status") == "paid")
    return (
        paid.join(F.broadcast(customers), "customer_id", "left")
        .groupBy("ordered_on", "city")
        .agg(F.sum("value_pence").alias("value_pence"))
    )


def spark_job(spark, orders_path, customers_path, report_path, first, last):
    """Rebuild the days from first to last, and leave all other days alone."""
    from pyspark.sql import functions as F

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


def spark_frames(spark, shop):
    orders = [(row["order_id"], row["customer_id"], row["status"], row["value_pence"],
               date.fromisoformat(day))
              for day, rows in order_folders(shop).items() for row in rows]
    cities = [(row["customer_id"], row["city"]) for row in city_table(shop)]
    return spark.createDataFrame(orders, ORDERS), spark.createDataFrame(cities, CITIES)


def test_spark_report(spark):
    from pyspark.testing import assertDataFrameEqual

    orders, customers = spark_frames(spark, TINY)
    expected = spark.createDataFrame([
        (date(2026, 1, 5), "London", 2900),
        (date(2026, 1, 7), "London", 800),
        (date(2026, 1, 7), "Leeds", 2500),
        (date(2026, 1, 12), "London", 3000),
        (date(2026, 1, 12), None, 2400)], REPORT)
    assertDataFrameEqual(spark_report(orders, customers), expected)


def java_works():
    """macOS has a java command that only says Java is missing, so we start it."""
    home = os.environ.get("JAVA_HOME")
    java = str(Path(home) / "bin" / "java") if home else "java"
    try:
        return subprocess.run([java, "-version"], capture_output=True).returncode == 0
    except OSError:
        return False


def optional_pyspark():
    try:
        from pyspark.sql import SparkSession
    except ImportError:
        print("\nPySpark is missing. Install it with: pip install pyspark")
        return
    if not java_works():
        print("\nJava is missing. Spark 4.3 needs Java 17 or newer, and JAVA_HOME set to it.")
        return
    spark = SparkSession.builder.master("local[2]").appName("shop").getOrCreate()
    try:
        test_spark_report(spark)
        with tempfile.TemporaryDirectory() as folder:
            orders, customers = spark_frames(spark, make_shop())
            paths = [f"{folder}/{name}" for name in ("orders", "customers", "report")]
            orders.repartition("ordered_on").write.partitionBy("ordered_on").parquet(paths[0])
            customers.write.parquet(paths[1])
            spark_job(spark, *paths, date(2026, 3, 1), date(2026, 3, 7))
            spark.read.parquet(paths[2]).orderBy("ordered_on", "city").show(50)
            input("Open http://localhost:4040 for the Spark UI. Press Enter to stop. ")
    finally:
        spark.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spark", action="store_true")
    args = parser.parse_args()
    check_by_hand()
    print("The hand sums hold.")
    shop = make_shop()
    folders, cities = order_folders(shop), city_table(shop)
    counts_lab(folders, cities)
    filter_lab(folders)
    files_lab(folders, cities)
    if args.spark:
        optional_pyspark()


if __name__ == "__main__":
    main()
