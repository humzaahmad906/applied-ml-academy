"""Lab for lesson 3.27. Run at full size on 23 December 2026 without the DuckDB part, which has never been run.

Part 1 computes qty x price for each row in three ways, in memory.
Part 2 answers one question from a large CSV file in up to five ways. Each way runs in
its own process, because the peak memory of a process never goes down again.

    pip install pandas polars duckdb
    python code/fast_lab.py --rows 1000000

DuckDB is left out if it is not installed. Peak memory needs macOS or Linux.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from statistics import median

FIRST_DAY = "2026-10-01"


# ---------- 1. Three ways to compute one column ----------
def line_loop(df):
    out = []
    for _, row in df.iterrows():
        out.append(row["qty"] * row["unit_price_pence"])
    return out


def line_apply(df):
    return df.apply(lambda row: row["qty"] * row["unit_price_pence"], axis=1).tolist()


def line_vector(df):
    return (df["qty"] * df["unit_price_pence"]).tolist()


# ---------- 2. Answers that can be built from chunks ----------
def chunk_mean(chunks):
    """Mean of all values, looking at one chunk at a time."""
    total = count = 0
    for chunk in chunks:
        total += sum(chunk)
        count += len(chunk)
    return total / count


def chunk_median(chunks):
    """Exact median from a count per distinct value. Small only if few values are distinct."""
    counts = Counter()
    for chunk in chunks:
        counts.update(chunk)
    n = sum(counts.values())
    middle = [(n - 1) // 2, n // 2]             # the same position twice when n is odd
    found, seen = [], 0
    for value in sorted(counts):
        seen += counts[value]
        while len(found) < 2 and middle[len(found)] < seen:
            found.append(value)
    return sum(found) / 2


# ---------- 3. One question, five ways: item value per category since FIRST_DAY ----------
def pandas_all(path):
    import pandas as pd
    df = pd.read_csv(path)
    df = df[df["ordered_on"] >= FIRST_DAY]
    value = df["qty"] * df["unit_price_pence"]
    return value.groupby(df["category"]).sum().to_dict()


SMALL = {"category": "category", "ordered_on": "str", "qty": "int8", "unit_price_pence": "int32"}


def pandas_small(path):
    import pandas as pd
    df = pd.read_csv(path, usecols=list(SMALL), dtype=SMALL)
    df = df[df["ordered_on"] >= FIRST_DAY]
    value = df["qty"] * df["unit_price_pence"]
    return value.groupby(df["category"], observed=True).sum().to_dict()


def pandas_chunks(path, chunksize=100_000):
    import pandas as pd
    totals = Counter()
    for df in pd.read_csv(path, usecols=list(SMALL), chunksize=chunksize):
        df = df[df["ordered_on"] >= FIRST_DAY]
        value = df["qty"] * df["unit_price_pence"]
        totals.update(value.groupby(df["category"]).sum().to_dict())
    return dict(totals)


def polars_query(path):
    import polars as pl
    return (
        pl.scan_csv(path)
        .filter(pl.col("ordered_on") >= FIRST_DAY)
        .group_by("category")
        .agg((pl.col("qty") * pl.col("unit_price_pence")).sum().alias("value"))
    )


def polars_lazy(path):
    return dict(polars_query(path).collect(engine="streaming").rows())


def duckdb_sql(path):
    import duckdb
    rows = duckdb.execute(
        """SELECT category, sum(qty * unit_price_pence)
           FROM read_csv(?)
           WHERE ordered_on >= CAST(? AS DATE)
           GROUP BY category""",
        [str(path), FIRST_DAY],
    ).fetchall()
    return dict(rows)


METHODS = {f.__name__: f for f in
           [pandas_all, pandas_small, pandas_chunks, polars_lazy, duckdb_sql]}
LIBRARY = {"polars_lazy": "polars", "duckdb_sql": "duckdb"}


# ---------- 4. The data ----------
def item_frame():
    """Order items of the shop, joined to their order date, product name and category."""
    import pandas as pd
    from shop_data import make_shop
    shop = make_shop()
    items, products, orders = (pd.DataFrame(shop[t]) for t in ["order_items", "products", "orders"])
    items = items.merge(products[["product_id", "name", "category"]],
                        on="product_id", validate="many_to_one")
    return items.merge(orders[["order_id", "ordered_on", "status"]],
                       on="order_id", validate="many_to_one")


def write_big_csv(path, n_rows):
    """Repeat the shop's items, with new order ids, until the file has n_rows rows."""
    base = item_frame()
    step = int(base["order_id"].max())
    written = copy = 0
    while written < n_rows:
        part = base.assign(order_id=base["order_id"] + copy * step).iloc[: n_rows - written]
        part.to_csv(path, mode="a" if copy else "w", header=copy == 0, index=False)
        written += len(part)
        copy += 1


# ---------- 5. Measuring ----------
def peak_mb():
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3   # bytes or kilobytes


def child(*args):
    done = subprocess.run([sys.executable, __file__, *map(str, args)],
                          check=True, capture_output=True, text=True)
    return done.stdout


def run_one(name, path):
    """Runs inside a child process. Libraries are loaded before the clock starts."""
    importlib.import_module(LIBRARY.get(name, "pandas"))
    before = peak_mb()
    start = time.perf_counter()
    answer = METHODS[name](path)
    seconds = time.perf_counter() - start
    print(json.dumps({"answer": {k: int(v) for k, v in sorted(answer.items())},
                      "seconds": seconds, "before_mb": before, "peak_mb": peak_mb()}))


def compare_rows(n_rows, repeats=5):
    df = item_frame()
    df = df.iloc[[i % len(df) for i in range(n_rows)]].reset_index(drop=True)
    truth = line_vector(df)
    for f in [line_loop, line_apply, line_vector]:
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            result = f(df)
            times.append(time.perf_counter() - start)
            if result != truth:
                raise ValueError(f"{f.__name__} gives a different answer")
        print(f"{f.__name__:14} median {median(times):.4f} s   "
              f"range {min(times):.4f} to {max(times):.4f}")


def compare_files(path, repeats=5):
    names = [n for n in METHODS if importlib.util.find_spec(LIBRARY.get(n, "pandas"))]
    truth = json.loads(child("--one", "pandas_all", "--csv", path))["answer"]   # also warms the disk cache
    runs = {name: [] for name in names}
    for turn in range(repeats):
        shift = turn % len(names)
        for name in names[shift:] + names[:shift]:              # nobody is always first
            result = json.loads(child("--one", name, "--csv", path))
            if result["answer"] != truth:
                raise ValueError(f"{name} gives a different answer")
            runs[name].append(result)
    print("answer in pence:", truth)
    for name, results in runs.items():
        times = [r["seconds"] for r in results]
        print(f"{name:14} median {median(times):.3f} s   range {min(times):.3f} to {max(times):.3f}"
              f"   memory before {median(r['before_mb'] for r in results):.0f} MB,"
              f" peak {median(r['peak_mb'] for r in results):.0f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1_000_000, help="rows in the CSV file")
    parser.add_argument("--loop-rows", type=int, default=20_000, help="rows for part 1")
    parser.add_argument("--one", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--write", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--csv", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        return run_one(args.one, args.csv)
    if args.write:
        return write_big_csv(args.csv, args.write)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "items.csv"
        child("--write", args.rows, "--csv", path)
        print(f"Part 2: a CSV file with {args.rows} rows, {path.stat().st_size / 1e6:.0f} MB")
        compare_files(path)                     # before part 1, while this process is small
        if importlib.util.find_spec("polars"):
            print("\nThe plan Polars will follow:\n" + polars_query(path).explain())
    print(f"\nPart 1: one column, {args.loop_rows} rows in memory")
    compare_rows(args.loop_rows)


if __name__ == "__main__":
    main()
