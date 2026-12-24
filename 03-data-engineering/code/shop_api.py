"""Lesson 3.13: a small orders API for the invented shop, on your own computer only. Run on 24 December 2026.

    GET /orders?page=1                  all orders, one page at a time
    GET /orders?page=1&day=2026-01-07   the orders of one day
    GET /orders?page=1&per_page=100     you may ask for more, but the server has a limit

Each answer is {"page", "pages", "total", "orders"}. A day without orders has one
empty page and total 0. Lessons 3.15 to 3.17 import order_documents and serve.
Needs only Python and shop_data.py.

    python code/shop_api.py             serve the six small orders until Ctrl+C
    python code/shop_api.py --port 8103   the same, at an address that stays the same
"""
import argparse
import json
import threading
from collections import defaultdict
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from shop_data import TINY


def order_documents(shop):
    """One nested document per order. A guest has customer null."""
    city = {c["customer_id"]: c["city"] for c in shop["customers"]}
    product = {p["product_id"]: p["name"] for p in shop["products"]}
    items = defaultdict(list)
    for item in shop["order_items"]:
        items[item["order_id"]].append({
            "line_no": item["line_no"], "product": product[item["product_id"]],
            "qty": item["qty"], "unit_price_pence": item["unit_price_pence"]})
    documents = []
    for order in shop["orders"]:
        customer_id = order["customer_id"]
        customer = None
        if customer_id is not None:
            customer = {"customer_id": customer_id, "city": city[customer_id]}
        documents.append({
            "order_id": order["order_id"], "ordered_on": order["ordered_on"],
            "status": order["status"], "customer": customer,
            "items": items[order["order_id"]]})
    return documents


def one_page(documents, page, size, day=None):
    """The answer for one page. A page after the last one is empty."""
    if day is not None:
        documents = [d for d in documents if d["ordered_on"] == day]
    pages = max(1, -(-len(documents) // size))           # rounded up
    start = (page - 1) * size
    return {"page": page, "pages": pages, "total": len(documents),
            "orders": documents[start:start + size]}


def _handler(documents, page_size):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            if url.path != "/orders":
                return self._send(404, {"error": "try /orders?page=1"})
            try:
                page = int(query.get("page", ["1"])[0])
                per_page = int(query.get("per_page", [page_size])[0])
            except ValueError:
                page = per_page = 0
            if page < 1 or per_page < 1:
                return self._send(400, {"error": "page and per_page must be whole numbers from 1"})
            day = query.get("day", [None])[0]
            self._send(200, one_page(documents, page, min(per_page, page_size), day))

        def _send(self, status, answer):
            body = json.dumps(answer).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):                    # keep the terminal quiet
            pass

    return Handler


@contextmanager
def serve(documents, page_size=2, port=0):
    """Serve the documents inside a with block, and give the base URL.

    Only this computer can reach it. With port 0 the system picks a free port. The
    server stops when the block ends, also after an error.
    """
    server = ThreadingHTTPServer(("127.0.0.1", port), _handler(documents, page_size))
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def check_by_hand():
    documents = order_documents(TINY)
    first = one_page(documents, 1, 2)
    assert [d["order_id"] for d in first["orders"]] == [100, 101]
    assert (first["pages"], first["total"]) == (3, 6)
    assert one_page(documents, 1, 2, "2026-01-08") == {
        "page": 1, "pages": 1, "total": 0, "orders": []}
    assert documents[0]["customer"] == {"customer_id": 1, "city": "London"}
    assert documents[5]["customer"] is None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve the small shop on this computer.")
    parser.add_argument("--port", type=int, default=0, help="for example 8103; default: a free one")
    port = parser.parse_args().port
    check_by_hand()
    with serve(order_documents(TINY), port=port) as base_url:
        print(f"Open {base_url}/orders?page=1 in a browser. Ctrl+C stops the server.", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            print("stopped")
