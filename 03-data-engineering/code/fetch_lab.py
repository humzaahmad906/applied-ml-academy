"""Lesson 3.13: fetch orders from an API, and refuse half a file. Run on 24 December 2026.

The lab starts the small server of shop_api.py on your own computer and stops it at
the end. Lessons 3.15 to 3.17 import the functions of parts 1 to 3.
Needs only Python, shop_api.py and shop_data.py.

    python code/fetch_lab.py            work in a temporary folder
    python code/fetch_lab.py data       keep the files in data/, so that you can open them
"""
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from shop_api import order_documents, serve
from shop_data import TINY


class Incomplete(Exception):
    """Some of the data is missing, or there is too much of it. Do not load it."""


# ---------- 1. Ask, and save the answer as it came ----------
def get_bytes(url):
    """The body of the answer. A bad status, or 10 seconds of silence, raises an error."""
    with urlopen(url, timeout=10) as answer:
        return answer.read()


def get_json(url):
    return json.loads(get_bytes(url))


def write_safely(path, data):
    """Write bytes (or text, as UTF-8) under another name first, then rename."""
    path = Path(path)
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(path.name + ".part")
    with unfinished.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())                 # wait until the disk has it
    os.replace(unfinished, path)


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch_orders(base_url, folder, day=None):
    """Save every page in this folder, then manifest.json. Return the manifest.

    Raises Incomplete, and writes no manifest, if the orders do not match the total.
    """
    folder = Path(folder)
    (folder / "manifest.json").unlink(missing_ok=True)   # from now on: not complete
    for old in folder.glob("page-*.json"):
        old.unlink()
    files, ids, page, pages = {}, [], 1, 1
    while page <= pages:
        query = {"page": page} | ({"day": day} if day else {})
        body = get_bytes(f"{base_url}/orders?{urlencode(query)}")
        path = folder / f"page-{page:04d}.json"
        write_safely(path, body)                         # first save, then read
        files[path.name] = checksum(path)
        answer = json.loads(body)
        if "orders" not in answer or "total" not in answer or "pages" not in answer:
            raise Incomplete(f"page {page} is not a page of orders: {body[:80]!r}")
        ids += [order["order_id"] for order in answer["orders"]]
        pages = answer["pages"]
        page += 1
    if not len(ids) == len(set(ids)) == answer["total"]:
        raise Incomplete(f"the API says {answer['total']} orders, "
                         f"we have {len(ids)}, {len(set(ids))} of them different")
    manifest = {"day": day, "pages": pages, "orders": len(ids), "files": files}
    write_safely(folder / "manifest.json", json.dumps(manifest, indent=2))
    return manifest


def is_complete(folder):
    """True if the manifest is there and names exactly these files with these bytes."""
    folder = Path(folder)
    if not (folder / "manifest.json").exists():
        return False
    files = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["files"]
    return files == {path.name: checksum(path) for path in folder.glob("page-*.json")}


def read_orders(folder):
    """The order documents of a complete raw folder. No network needed."""
    if not is_complete(folder):
        raise Incomplete(f"{folder} is not complete")
    return [order for path in sorted(Path(folder).glob("page-*.json"))
            for order in json.loads(path.read_bytes())["orders"]]


# ---------- 2. One document becomes rows of two tables ----------
def split_order(document):
    """Return one row for orders and a list of rows for order_items.

    "customer": null is a guest. No key "customer" at all is an error.
    """
    if "customer" not in document:
        raise ValueError(f"order {document.get('order_id')} does not say who bought it")
    customer = document["customer"] or {}
    order = {"order_id": document["order_id"], "ordered_on": document["ordered_on"],
             "status": document["status"], "customer_id": customer.get("customer_id"),
             "city": customer.get("city")}
    items = [{"order_id": document["order_id"], "line_no": item["line_no"],
              "product": item["product"], "qty": item["qty"],
              "unit_price_pence": item["unit_price_pence"]} for item in document["items"]]
    return order, items


# ---------- 3. A file that somebody drops ----------
def write_drop(path, rows):
    """What a good sender does: the CSV file first, its manifest last. Return the manifest path."""
    path = Path(path)
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_safely(path, text.getvalue())
    manifest = path.with_suffix(".manifest.json")
    write_safely(manifest, json.dumps({"rows": len(rows), "sha256": checksum(path)}))
    return manifest


def read_drop(path, manifest):
    """Rows of a CSV file, all as text, if it is what its manifest file describes."""
    path, manifest = Path(path), Path(manifest)
    if not path.exists() or not manifest.exists():
        raise Incomplete(f"{path.name} or its manifest is not there yet")
    promised = json.loads(manifest.read_text(encoding="utf-8"))
    data = path.read_bytes()
    try:
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    except UnicodeDecodeError as error:
        raise Incomplete(f"{path.name} is not whole UTF-8 text") from error
    if len(rows) != promised["rows"]:
        raise Incomplete(f"{path.name}: the manifest says {promised['rows']} rows, "
                         f"the file has {len(rows)}")
    if hashlib.sha256(data).hexdigest() != promised["sha256"]:
        raise Incomplete(f"{path.name}: the number of rows is right, the bytes are not")
    return rows


# ---------- 4. Two stop rules that fail ----------
def first_page_only(base_url):
    return get_json(f"{base_url}/orders?page=1")["orders"]


def until_short_page(base_url, ask_for=100):
    """Stops at a page with fewer orders than we asked for. The server may cap the page."""
    orders, page = [], 1
    while True:
        got = get_json(f"{base_url}/orders?page={page}&per_page={ask_for}")["orders"]
        orders += got
        if len(got) < ask_for:
            return orders
        page += 1


# ---------- 5. Checks and lab ----------
def value(orders):
    return sum(i["qty"] * i["unit_price_pence"] for order in orders for i in order["items"])


def refused(action, *args):
    """The message if the action raises Incomplete, otherwise None."""
    try:
        action(*args)
    except Incomplete as error:
        return str(error)
    return None


def check_by_hand():
    documents = order_documents(TINY)
    assert value(documents) == 12800
    assert value(documents[:2]) == 3700 and 12800 - 3700 == 9100
    assert divmod(5000 * 60 // 60, 60) == (83, 20)       # seconds for 5,000 calls, 60 a minute
    order, items = split_order(documents[0])
    assert order == {"order_id": 100, "ordered_on": "2026-01-05", "status": "paid",
                     "customer_id": 1, "city": "London"}
    assert [(i["order_id"], i["line_no"], i["qty"] * i["unit_price_pence"]) for i in items] == [
        (100, 1, 2400), (100, 2, 500)]
    guest, _ = split_order(documents[5])
    assert guest["customer_id"] is None and guest["city"] is None
    line = '102,"Rose, red",1'
    assert len(line.split(",")) == 4 and len(next(csv.reader([line]))) == 3


def lab(home):
    documents = order_documents(TINY)
    raw = home / "raw" / "orders"
    with serve(documents, page_size=2) as base_url:
        print("1. Three ways to stop")
        everything = raw / "all"
        fetch_orders(base_url, everything)
        for name, orders in [("page one only", first_page_only(base_url)),
                             ("until a short page", until_short_page(base_url)),
                             ("count against total", read_orders(everything))]:
            print(f"   {name:20} {len(orders)} orders, {value(orders)} pence")
        assert value(read_orders(everything)) == 12800

        print("2. One day, and a day without orders")
        for day in ["2026-01-07", "2026-01-08"]:
            manifest = fetch_orders(base_url, raw / day, day)
            print(f"   {day}: {manifest['orders']} orders, {manifest['pages']} page,"
                  f" complete: {is_complete(raw / day)}")

    print("3. One byte of a raw page changes")
    page = everything / "page-0002.json"
    before = page.read_bytes()
    page.write_bytes(before.replace(b"1500", b"1600", 1))
    print(f"   complete: {is_complete(everything)}")
    assert not is_complete(everything)
    page.write_bytes(before)
    print(f"   after putting it back: {is_complete(everything)}")
    assert is_complete(everything)

    print("4. A dropped file is cut")
    drop = home / "drop" / "orders-2026-01-12.csv"
    manifest = write_drop(drop, TINY["orders"])
    whole = drop.read_bytes()
    assert len(read_drop(drop, manifest)) == 6
    lines = whole.splitlines(keepends=True)
    for name, data in [("4 of 6 rows", b"".join(lines[:5])),
                       ("half of the bytes", whole[:len(whole) // 2]),
                       ("the last 3 bytes gone", whole[:-3])]:
        drop.write_bytes(data)
        message = refused(read_drop, drop, manifest)
        print(f"   {name}: {message}")
        assert message
    drop.write_bytes(whole)


if __name__ == "__main__":
    check_by_hand()
    if len(sys.argv) > 1:
        lab(Path(sys.argv[1]))
        print(f"The files are in {sys.argv[1]}")
    else:
        with tempfile.TemporaryDirectory() as folder:
            lab(Path(folder))
