"""Lesson 10.5: a small store that names files by their content.

The experiment has not been run yet. The store functions and both commands were tried on small
made-up order tables only, never on the real workbook.

    python code/data_store_lab.py hand      # the lesson's small examples, no data needed
    python code/data_store_lab.py growth    # 30 daily versions of the shop's orders, three layouts

`growth` needs data/online_retail_II.xlsx (lesson 10.1) and free disk space for its temporary stores.
"""
import hashlib
import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

BLOCK = 1024 * 1024


def object_path(key, store):
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError(f"not a SHA-256 key: {key!r}")
    return Path(store) / key[:2] / key[2:]


def copy_and_hash(source, target):
    """Copies a file in blocks and returns the hash of exactly the bytes it wrote."""
    digest = hashlib.sha256()
    with open(source, "rb") as src, open(target, "wb") as dst:
        while block := src.read(BLOCK):
            digest.update(block)
            dst.write(block)
    return digest.hexdigest()


def temporary_name(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f".part-{uuid.uuid4().hex}"


def put(path, store="store"):
    """Copies a file into the store. Returns its SHA-256 key."""
    part = temporary_name(store)
    try:
        key = copy_and_hash(path, part)
        target = object_path(key, store)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    return key


def get(key, target, store="store"):
    """Restores a file. Nothing appears under `target` unless the bytes match the key."""
    source = object_path(key, store)
    if not source.exists():
        raise FileNotFoundError(f"{key} is not in the store {store}")
    part = temporary_name(Path(target).parent)
    try:
        found = copy_and_hash(source, part)
        if found != key:
            raise ValueError(f"damaged object: expected {key}, found {found}")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def save_folder(folder, pointer, store="store"):
    """Stores every file of a folder and writes a small pointer file. Returns the pointer's key.

    Files whose name starts with a dot are skipped: systems create them by themselves.
    """
    folder = Path(folder)
    files = {}
    for path in sorted(p for p in folder.rglob("*")
                       if p.is_file() and not p.name.startswith(".")):
        files[path.relative_to(folder).as_posix()] = {"key": put(path, store),
                                                      "bytes": path.stat().st_size}
    if not files:
        raise ValueError(f"no files in {folder}")
    Path(pointer).write_text(json.dumps(files, indent=2, sort_keys=True) + "\n")
    return put(pointer, store)


def restore_folder(pointer, folder, store="store"):
    """Rebuilds the folder that a pointer file describes. The folder must be new or empty."""
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"{folder} is not empty: old files would mix with the restored ones")
    for name, entry in json.loads(Path(pointer).read_text()).items():
        target = folder / name
        if not target.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"path leaves the folder: {name}")
        get(entry["key"], target, store)


def table_key(table):
    """A key for the meaning of a table: row order and column order do not matter, repeats do.

    Use it only to compare tables inside one environment. pandas does not promise that its row
    hashes stay the same between versions.
    """
    table = table[sorted(table.columns)]
    rows = np.sort(pd.util.hash_pandas_object(table, index=False).to_numpy())
    names = json.dumps([[name, str(kind)] for name, kind in table.dtypes.items()])
    return hashlib.sha256(names.encode() + rows.tobytes()).hexdigest()


def write_split(orders, folder, layout):
    """Writes the orders as one file ("whole"), or one file per "month" or "day"."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if layout == "whole":
        orders.to_parquet(folder / "orders.parquet", index=False)
        return
    names = orders["time"].dt.strftime({"month": "%Y-%m", "day": "%Y-%m-%d"}[layout])
    for name, part in orders.groupby(names):
        part.to_parquet(folder / f"{name}.parquet", index=False)


def known_times(orders, late_share, seed=0):
    """Invents when each line reached us: at once, or 1 to 45 days late for a share of invoices."""
    rng = np.random.default_rng(seed)
    codes, invoices = pd.factorize(orders["invoice"])
    late = rng.random(len(invoices)) < late_share
    delay = np.where(late, rng.integers(1, 46, len(invoices)), 0)
    return orders["time"] + pd.to_timedelta(delay[codes], unit="D")


def growth(orders, first="2011-03-01", days=30, late_share=0.01):
    """Stores one version per day and reports, per layout, the bytes with and without a store."""
    known = known_times(orders, late_share)
    results = []
    for layout in ("whole", "month", "day"):
        objects, copies, before = {}, 0, 0
        for day in pd.date_range(first, periods=days):
            with tempfile.TemporaryDirectory() as folder:
                write_split(orders[known < day], folder, layout)
                for path in Path(folder).iterdir():
                    size = path.stat().st_size
                    copies += size
                    objects[hashlib.sha256(path.read_bytes()).hexdigest()] = size
            if day == pd.Timestamp(first):
                before = sum(objects.values())
        results.append({"layout": layout, "files": len(objects),
                        "first_version_mb": before / 1e6, "store_mb": sum(objects.values()) / 1e6,
                        "full_copies_mb": copies / 1e6})
    return pd.DataFrame(results)


def hand():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        store, data = folder / "store", folder / "data"
        data.mkdir()
        (data / "2011-02.csv").write_text("invoice,quantity\n1,2\n")
        (data / "2011-03.csv").write_text("invoice,quantity\n2,5\n")
        march = save_folder(data, folder / "march.json", store)
        (data / "2011-03.csv").write_text("invoice,quantity\n2,5\nC2,-5\n")
        april = save_folder(data, folder / "april.json", store)
        print("two versions, two keys:", march[:8], april[:8])
        print("objects in the store:", sum(p.is_file() for p in store.rglob("*")))
        restore_folder(folder / "march.json", folder / "again", store)
        print("the March file, restored:", (folder / "again" / "2011-03.csv").read_text().split())
        key = json.loads((folder / "march.json").read_text())["2011-03.csv"]["key"]
        object_path(key, store).write_text("changed by hand")
        try:
            get(key, folder / "bad.csv", store)
        except ValueError as error:
            print("refused:", error)
    table = pd.DataFrame({"invoice": ["1", "2", "2"], "quantity": [2, 5, 5]})
    print("rows in another order, same table key:", table_key(table) == table_key(table[::-1]))
    print("one repeat removed, same table key:",
          table_key(table) == table_key(table.drop_duplicates()))


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hand":
        hand()
    elif command == "growth":
        from shop_lab import load_orders
        orders = load_orders()
        for late_share in (0.0, 0.01):
            print(f"\nshare of invoices that arrive late: {late_share}")
            print(growth(orders, late_share=late_share).round(1).to_string(index=False))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
