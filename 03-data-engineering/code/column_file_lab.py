"""Lab for lesson 3.16. Not run yet at full size; the functions were checked on tiny inputs only.

A small column file format: row groups, a dictionary with runs, and a footer with the
smallest and largest value of each piece. Then the same questions for real Parquet files.

    pip install pyarrow
    python code/column_file_lab.py --orders 50000

Our format stores whole numbers and text, and no missing values.
"""
import argparse
import csv
import hashlib
import json
import random
import struct
import tempfile
from pathlib import Path

MAGIC = b"MOSS"


# ---------- 1. Encodings ----------
def plain(values):
    """8 bytes per whole number. Text is a 4-byte length followed by its bytes."""
    if isinstance(values[0], int):
        return struct.pack(f"<{len(values)}q", *values)
    parts = [v.encode("utf-8") for v in values]
    return b"".join(struct.pack("<I", len(p)) + p for p in parts)


def unplain(data, kind, n):
    """Return n values and the number of bytes they took."""
    if kind == "int":
        return list(struct.unpack_from(f"<{n}q", data)), 8 * n
    values, at = [], 0
    for _ in range(n):
        size = struct.unpack_from("<I", data, at)[0]
        values.append(data[at + 4: at + 4 + size].decode("utf-8"))
        at += 4 + size
    return values, at


def runs(values, longest=255):
    """[5, 5, 5, 7] becomes [[5, 3], [7, 1]]. A run stops at the longest length one byte can hold."""
    out = []
    for v in values:
        if out and out[-1][0] == v and out[-1][1] < longest:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


def encode(values):
    """Try a dictionary with runs, and keep it only if it is smaller than plain."""
    simple = plain(values)
    words = list(dict.fromkeys(values))              # different values, in order of appearance
    if len(words) > 256:                             # a code must fit in one byte
        return "plain", simple
    code = {word: i for i, word in enumerate(words)}
    body = struct.pack("<H", len(words)) + plain(words)
    body += b"".join(bytes(pair) for pair in runs([code[v] for v in values]))
    return ("dictionary", body) if len(body) < len(simple) else ("plain", simple)


def decode(encoding, data, kind, n):
    if encoding == "plain":
        return unplain(data, kind, n)[0]
    n_words = struct.unpack_from("<H", data)[0]
    words, used = unplain(data[2:], kind, n_words)
    out = []
    for at in range(2 + used, len(data), 2):
        out.extend([words[data[at]]] * data[at + 1])
    return out


# ---------- 2. The file ----------
def write_file(path, rows, group_size):
    """magic, column pieces of group 1, of group 2, ..., footer, footer length, magic"""
    kinds = {c: "int" if isinstance(v, int) else "text" for c, v in rows[0].items()}
    groups = []
    with open(path, "wb") as f:
        f.write(MAGIC)
        for start in range(0, len(rows), group_size):
            part = rows[start: start + group_size]
            pieces = {}
            for column in kinds:
                values = [row[column] for row in part]
                encoding, data = encode(values)
                pieces[column] = {"offset": f.tell(), "size": len(data), "encoding": encoding,
                                  "min": min(values), "max": max(values)}
                f.write(data)
            groups.append({"rows": len(part), "pieces": pieces})
        footer = json.dumps({"kinds": kinds, "groups": groups}).encode("utf-8")
        f.write(footer + struct.pack("<I", len(footer)) + MAGIC)


class ColumnFile:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.bytes_read = self.groups_read = 0
        end = self.f.seek(0, 2)
        tail = self._read(end - 8, 8)
        if tail[4:] != MAGIC:
            raise ValueError("no footer at the end: the file is damaged or was never finished")
        size = struct.unpack("<I", tail[:4])[0]
        self.footer = json.loads(self._read(end - 8 - size, size))

    def _read(self, offset, size):
        self.f.seek(offset)
        self.bytes_read += size
        return self.f.read(size)

    def _column(self, group, name):
        piece = group["pieces"][name]
        data = self._read(piece["offset"], piece["size"])
        return decode(piece["encoding"], data, self.footer["kinds"][name], group["rows"])

    def read(self, columns, where=None):
        """where = (column, low, high), both ends included. Returns a list of values per column."""
        out = {c: [] for c in columns}
        for group in self.footer["groups"]:
            if where:
                name, low, high = where
                piece = group["pieces"][name]
                if piece["max"] < low or piece["min"] > high:
                    continue                          # no row in this group can match
            self.groups_read += 1
            needed = set(columns) | ({where[0]} if where else set())
            data = {c: self._column(group, c) for c in needed}
            keep = [i for i in range(group["rows"])
                    if not where or low <= data[name][i] <= high]
            for c in columns:
                out[c].extend(data[c][i] for i in keep)
        return out

    def close(self):
        self.f.close()


# ---------- 3. The rows ----------
def item_rows(n_orders):
    """One row per order line, in order of order_id, which is also the order of time."""
    from shop_data import make_shop
    shop = make_shop(n_orders=n_orders)
    products = {p["product_id"]: p for p in shop["products"]}
    orders = {o["order_id"]: o for o in shop["orders"]}
    return [{"order_id": i["order_id"],
             "ordered_on": orders[i["order_id"]]["ordered_on"],
             "category": products[i["product_id"]]["category"],
             "product": products[i["product_id"]]["name"],
             "qty": i["qty"],
             "unit_price_pence": i["unit_price_pence"],
             "line_code": hashlib.md5(f"{i['order_id']}-{i['line_no']}".encode()).hexdigest()}
            for i in shop["order_items"]]


# ---------- 4. The experiments ----------
def our_format(rows, mixed, folder, group_size):
    csv_path = folder / "items.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    middle = rows[len(rows) // 2]
    questions = [("sum of qty", None),
                 ("one order", ("order_id", middle["order_id"], middle["order_id"])),
                 ("one day", ("ordered_on", middle["ordered_on"], middle["ordered_on"])),
                 ("one product", ("product", middle["product"], middle["product"]))]
    print(f"CSV: {csv_path.stat().st_size} bytes, all of them read for any question")
    for label, data in [("in order", rows), ("shuffled", mixed)]:
        path = folder / f"{label.replace(' ', '_')}.moss"
        write_file(path, data, group_size)
        print(f"\nour format, rows {label}: {path.stat().st_size} bytes")
        for question, where in questions:
            file = ColumnFile(path)
            got = sum(file.read(["qty"], where)["qty"])
            truth = sum(r["qty"] for r in rows if not where or where[1] <= r[where[0]] <= where[2])
            if got != truth:
                raise ValueError(f"{question}: {got}, but the rows say {truth}")
            print(f"  {question:12} {file.groups_read:4} of {len(file.footer['groups'])} groups,"
                  f" {file.bytes_read} bytes read")
            file.close()


def parquet_cost(path, columns, name, low, high):
    """Groups that the statistics cannot rule out, and the bytes of the needed columns in them."""
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as file:
        meta = file.metadata
        position = {meta.schema.column(i).name: i for i in range(meta.num_columns)}
        kept = size = 0
        for g in range(meta.num_row_groups):
            stats = meta.row_group(g).column(position[name]).statistics
            if stats is not None and stats.has_min_max and (stats.max < low or stats.min > high):
                continue
            kept += 1
            size += sum(meta.row_group(g).column(position[c]).total_compressed_size
                        for c in {*columns, name})
        return kept, meta.num_row_groups, size


def real_parquet(rows, mixed, folder):
    import pyarrow as pa
    import pyarrow.parquet as pq
    order = rows[len(rows) // 2]["order_id"]
    truth = sum(r["qty"] for r in rows if r["order_id"] == order)
    print(f"\nParquet: sum of qty for order {order}")
    for label, data in [("in order", rows), ("shuffled", mixed)]:
        table = pa.Table.from_pylist(data)
        for group_size in [1_000, 10_000, len(rows)]:
            path = folder / "items.parquet"
            pq.write_table(table, path, row_group_size=group_size, compression="zstd")
            found = pq.read_table(path, columns=["qty"], filters=[("order_id", "=", order)])
            if sum(found["qty"].to_pylist()) != truth:
                raise ValueError("Parquet gives a different answer")
            kept, groups, size = parquet_cost(path, ["qty"], "order_id", order, order)
            print(f"  {label:9} groups of {group_size:7}: file {path.stat().st_size} bytes,"
                  f" {kept} of {groups} groups needed, {size} bytes of columns")

    print("\nParquet: bytes per column, rows in order, one group")
    table = pa.Table.from_pylist(rows)
    for use_dictionary in [False, True]:
        for codec in ["none", "zstd"]:
            path = folder / "columns.parquet"
            pq.write_table(table, path, row_group_size=len(rows),
                           use_dictionary=use_dictionary, compression=codec)
            with pq.ParquetFile(path) as file:
                group = file.metadata.row_group(0)
                sizes = {group.column(i).path_in_schema: group.column(i).total_compressed_size
                         for i in range(group.num_columns)}
            print(f"  dictionary {use_dictionary!s:5} codec {codec}: {sizes}")

    print("\nParquet: one file or many")
    for rows_per_file in [len(rows), 1_000, 100]:
        total = files = 0
        for start in range(0, len(rows), rows_per_file):
            path = folder / "part.parquet"
            pq.write_table(table.slice(start, rows_per_file), path, compression="zstd")
            total += path.stat().st_size
            files += 1
        print(f"  {files} files: {total} bytes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orders", type=int, default=50_000)
    parser.add_argument("--group", type=int, default=1_000, help="rows per group in our format")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rows = item_rows(args.orders)
    mixed = rows[:]
    random.Random(args.seed).shuffle(mixed)
    with tempfile.TemporaryDirectory() as folder:
        our_format(rows, mixed, Path(folder), args.group)
        real_parquet(rows, mixed, Path(folder))


if __name__ == "__main__":
    main()
