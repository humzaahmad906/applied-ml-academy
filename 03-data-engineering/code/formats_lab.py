"""Lesson 3.14: the same rows as CSV, JSON Lines and Parquet. Run at full size on 24 December 2026; the lesson quotes no results.

First seven awkward values go through each format. Then a table of 200,000 rows
is written three times, and we compare file size and the time to add up two columns.
Needs PyArrow, pandas and shop_data.py.

    python code/formats_lab.py
"""
import json
import random
import tempfile
import time
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv
import pyarrow.json
import pyarrow.parquet as pq

from shop_data import TINY, make_shop, write_csv

AWKWARD = {
    "postcode": "007",                       # text that looks like a number
    "note": "",                              # we asked, and the answer is empty
    "city": None,                            # we do not know
    "weight_kg": 1.0,
    "ordered_on": date(2026, 1, 5),
    "tags": ["gift", "fragile"],
    "parcel": 9007199254740993,              # 2 ** 53 + 1
}


# ---------- 1. Write and read ----------
def json_line(row):
    """One row as compact JSON. A date has no JSON type, so it becomes text."""
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), default=str)


def write_json_lines(rows, path):
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json_line(row) + "\n")


def write_parquet(rows, path):
    pq.write_table(pa.Table.from_pylist(rows), path)


def write_rows(rows, path):
    """The file name decides the format: .csv, .jsonl or .parquet."""
    path = Path(path)
    if path.suffix == ".csv":
        write_csv({path.stem: rows}, path.parent)
    elif path.suffix == ".jsonl":
        write_json_lines(rows, path)
    elif path.suffix == ".parquet":
        write_parquet(rows, path)
    else:
        raise ValueError(f"unknown format: {path.name}")


def read_back(path, guess=False):
    """The rows as a list of dicts. For CSV: all text, or let pandas guess the types."""
    path = Path(path)
    if path.suffix == ".csv":
        if guess:
            frame = pd.read_csv(path).astype(object)
            return frame.where(frame.notna(), None).to_dict("records")
        return pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f]          # one line at a time
    if path.suffix == ".parquet":
        return pq.read_table(path).to_pylist()
    raise ValueError(f"unknown format: {path.name}")


def round_trip(rows, path, guess=False):
    """Write, read again, and list what changed: (row number, column, before, after)."""
    write_rows(rows, path)
    back = read_back(path, guess)
    if len(back) != len(rows):
        raise ValueError(f"{len(rows)} rows went in, {len(back)} came out")
    changed = []
    for number, (before, after) in enumerate(zip(rows, back)):
        for column, value in before.items():
            if type(after[column]) is not type(value) or after[column] != value:
                changed.append((number, column, value, after[column]))
    return changed


# ---------- 2. Read only what a sum needs ----------
def two_columns(path, columns=("qty", "unit_price_pence")):
    """The sum of the products of two columns.

    The same library reads all three formats, so we compare the formats and not three
    different programs. Only Parquet can leave the other columns on the disk.
    """
    path, columns = Path(path), list(columns)
    if path.suffix == ".csv":
        table = pa.csv.read_csv(
            path, convert_options=pa.csv.ConvertOptions(include_columns=columns))
    elif path.suffix == ".jsonl":
        table = pa.json.read_json(path)
    else:
        table = pq.read_table(path, columns=columns)
    return pc.sum(pc.multiply(table[columns[0]], table[columns[1]])).as_py()


# ---------- 3. Checks and lab ----------
def check_by_hand():
    row = {"order_id": 100, "status": "paid"}
    assert len((json_line(row) + "\n").encode()) == 33
    assert len("100,paid\n".encode()) == 9
    assert 5_000_000 * 5 * 8 == 200_000_000 and 5_000_000 * 2 * 8 == 80_000_000
    assert 2_000_000 * 10 * 8 == 160_000_000 and 2_000_000 * 8 == 16_000_000
    assert float(AWKWARD["parcel"]) == AWKWARD["parcel"] - 1
    with tempfile.TemporaryDirectory() as folder:
        for suffix in ["csv", "jsonl", "parquet"]:
            path = Path(folder) / f"items.{suffix}"
            write_rows(TINY["order_items"], path)
            assert two_columns(path) == 12800


def compare(rows, folder, name, repeats=5):
    """Print size and best time for each format. The three sums must agree."""
    print(f"   {name}, {len(rows)} rows")
    sums = set()
    for suffix in ["csv", "jsonl", "parquet"]:
        path = Path(folder) / f"lines.{suffix}"
        write_rows(rows, path)
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            sums.add(two_columns(path))
            times.append(time.perf_counter() - start)
        print(f"      {suffix:8} {path.stat().st_size:>12,} bytes"
              f"   first {times[0] * 1000:8.2f} ms   best {min(times) * 1000:8.2f} ms")
    assert len(sums) == 1


def lab(folder):
    print("1. Which values changed on the way?")
    for name, suffix, guess in [("CSV, read as text", "csv", False),
                                ("CSV, types guessed", "csv", True),
                                ("JSON Lines", "jsonl", False),
                                ("Parquet", "parquet", False)]:
        changed = round_trip([AWKWARD], Path(folder) / f"awkward.{suffix}", guess)
        print(f"   {name}: {len(changed)} of {len(AWKWARD)}")
        for _, column, before, after in changed:
            print(f"      {column}: {before!r} became {after!r}")

    print("2. Size, and time to add up quantity x price")
    lines = make_shop(n_customers=5000, n_orders=100_000)["order_items"][:200_000]
    assert len(lines) == 200_000
    compare(TINY["order_items"], folder, "the small shop")
    compare(lines, folder, "generated order lines")
    rng = random.Random(7)
    noise = [{**line, "order_id": rng.randrange(10**15, 10**16),
              "line_no": rng.randrange(10**15, 10**16),
              "product_id": rng.randrange(10**15, 10**16)} for line in lines]
    compare(noise, folder, "the same, with random numbers in three columns")


if __name__ == "__main__":
    check_by_hand()
    with tempfile.TemporaryDirectory() as folder:
        lab(folder)
