"""A local server that fails on a fixed plan (lesson 1.29). This script has not been run yet.

Start it in one terminal and leave it running. Stop it with Ctrl+C.

    uv run code/flaky_server.py

Everything is kept in memory. POST /reset puts it back to the start.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

HOST, PORT = "127.0.0.1", 8024

# For each path: the status of the 1st, 2nd, 3rd ... request. The last one repeats.
PLANS = {
    "/recovers": [503, 503, 200],
    "/busy": [429, 200],
    "/down": [503],
    "/missing": [404],
}


class Store:
    """All the server's memory, in one place."""

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}                       # path -> requests so far
        self.entries = [{"id": n, "note": f"entry {n}"} for n in range(1, 7)]
        self.next_id = 7
        self.posts = 0
        self.answers: dict[str, tuple[dict, dict]] = {}       # key -> (request, reply)


store = Store()
lock = threading.Lock()


def next_status(path: str) -> int:
    """Count this request and look up what the plan says."""
    done = store.calls.get(path, 0)
    store.calls[path] = done + 1
    plan = PLANS[path]
    return plan[min(done, len(plan) - 1)]


def page_by_offset(entries: list[dict], offset: int, limit: int) -> dict:
    return {"items": entries[offset:offset + limit]}


def page_by_cursor(entries: list[dict], after: int, limit: int) -> dict:
    """Entries with an id above `after`. next_cursor is None on the last page."""
    rest = [entry for entry in entries if entry["id"] > after]
    items = rest[:limit]
    return {"items": items, "next_cursor": items[-1]["id"] if len(rest) > limit else None}


def add_entry(entry: dict, key: str | None) -> tuple[int, dict]:
    """Store an entry. A key seen before gives the saved reply and stores nothing."""
    if key in store.answers:
        first_entry, first_reply = store.answers[key]
        if first_entry != entry:
            return 422, {"error": "this key was used for a different entry"}
        return 201, first_reply
    saved = {**entry, "id": store.next_id}
    store.next_id += 1
    store.entries.append(saved)
    if key is not None:
        store.answers[key] = (entry, saved)
    return 201, saved


class Handler(BaseHTTPRequestHandler):
    def reply(self, status: int, payload: dict, extra: dict[str, str] | None = None) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = {name: values[-1] for name, values in parse_qs(url.query).items()}
        if url.path in PLANS:
            with lock:
                status = next_status(url.path)
            extra = {"Retry-After": "2"} if status == 429 else {}
            self.reply(status, {"status": status}, extra)
        elif url.path == "/slow":
            time.sleep(8)                       # silent for longer than the client waits
            self.reply(200, {"status": 200})
        elif url.path == "/drip":
            self.drip()
        elif url.path == "/entries":
            limit = int(query.get("limit", 2))
            with lock:
                if "offset" in query:
                    page = page_by_offset(store.entries, int(query["offset"]), limit)
                else:
                    page = page_by_cursor(store.entries, int(query.get("after", 0)), limit)
            self.reply(200, page)
        else:
            self.reply(404, {"error": "nothing here"})

    def drip(self) -> None:
        """Send one byte every half second, 40 times. Never silent for long."""
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", "40")
        self.end_headers()
        for _ in range(40):
            self.wfile.write(b".")
            self.wfile.flush()
            time.sleep(0.5)

    def do_POST(self) -> None:
        global store
        size = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(size)
        if self.path == "/reset":
            with lock:
                store = Store()
            self.reply(200, {"status": "reset"})
        elif self.path == "/entries":
            with lock:
                store.posts += 1
                lose_reply = store.posts == 1
                status, payload = add_entry(json.loads(body), self.headers.get("Idempotency-Key"))
            if lose_reply:                      # the entry is stored, the client never hears
                self.close_connection = True
                return
            self.reply(status, payload)
        else:
            self.reply(404, {"error": "nothing here"})

    def do_DELETE(self) -> None:
        wanted = self.path.removeprefix("/entries/")
        with lock:
            kept = [entry for entry in store.entries if str(entry["id"]) != wanted]
            found = len(kept) < len(store.entries)
            store.entries = kept
        self.reply(200 if found else 404, {"deleted": found})


if __name__ == "__main__":
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        print(f"listening on http://{HOST}:{PORT}, stop with Ctrl+C")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("stopped")
