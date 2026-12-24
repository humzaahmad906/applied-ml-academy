"""Way 1 of the free path: a small front that is paid per request. Tried with toy copies only, not with containers yet.

    python gate.py --idle 60     listen on 127.0.0.1:18091. Ctrl+C stops it and its copies
    python gate.py --check       try it with pretend copies. Needs no Docker

It starts a container at the first request and holds the request until the copy is ready.
It adds copies up to 6 by the rule in predict.py, and stops a copy that had nothing to do.
Each copy leaves one line in usage.jsonl: start, end, busy seconds, requests.
"""

import argparse
import http.client
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from predict import run_instances  # before "run": see its sys.path

import run  # isort: skip  # noqa: F401  it makes the folder of lab.py known
import lab  # isort: skip

IMAGE, LABEL, ADDRESS = "model-service:1.0.0", "ama-final=gate", "127.0.0.1:18091"
JSON = {"Content-Type": "application/json"}
USAGE = Path(__file__).resolve().parent / "usage.jsonl"
COST_MS, WINDOW, START_LIMIT = 50, 10, 60  # stated work per request; seconds for the rate; seconds to become ready


def write(entry):
    with open(USAGE, "a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")


def start_copy(name):
    lab.run("docker", "run", "-d", "--rm", "--name", name, "--label", LABEL, "--cpus", "1", "--memory", "512m",
            "--read-only", "--tmpfs", "/tmp", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "-p", "127.0.0.1::8080", "-v", f"{lab.SHARED / 'v1'}:/model:ro",
            "-e", f"WORK_MS={COST_MS}", "-e", "DRAIN_SECONDS=5", IMAGE)  # fmt: skip
    return "http://" + lab.run("docker", "port", name, "8080/tcp").splitlines()[0]


def stop_copy(name):
    """SIGTERM, then up to 30 seconds. A copy that is already gone is fine."""
    subprocess.run(["docker", "stop", "-t", "30", name], capture_output=True, check=False)


def is_ready(url):
    try:
        with urllib.request.urlopen(f"{url}/ready", timeout=2) as answer:
            return answer.status == 200
    except OSError:
        return False


class Gate:
    """Starts copies when requests come, and stops them when none do."""

    def __init__(self, idle, start=start_copy, stop=stop_copy, ready=is_ready, write=write):
        self.idle, self.start, self.stop, self.ready, self.write = idle, start, stop, ready, write
        self.all, self.copies = [], []  # every copy that ever lived, and those that may get requests
        self.arrivals, self.waiting = deque(), 0
        self.changed = threading.Condition(threading.RLock())

    def enter(self):
        """Hold the request until a copy is ready. Return the copy with the fewest requests inside."""
        with self.changed:
            self.arrivals.append(time.time())
            self.waiting += 1
            self.tick()
            found = self.changed.wait_for(lambda: any(copy["ready"] for copy in self.copies), START_LIMIT)
            self.waiting -= 1
            if not found:
                raise TimeoutError("no copy became ready")
            copy = min((c for c in self.copies if c["ready"]), key=lambda c: c["inside"])
            if copy["inside"] == 0:
                copy["busy_from"] = time.time()
            copy["inside"] += 1
            copy["requests"] += 1
            return copy

    def leave(self, copy):
        with self.changed:
            copy["inside"] -= 1
            copy["last"] = time.time()
            if copy["inside"] == 0:
                copy["busy"] += copy["last"] - copy["busy_from"]

    def tick(self):
        """Add copies by the rule for processor use. Drop one that had nothing to do for `idle` seconds."""
        with self.changed:
            now = time.time()
            while self.arrivals and self.arrivals[0] <= now - WINDOW:
                self.arrivals.popleft()
            wanted = max(run_instances(len(self.arrivals) / WINDOW, COST_MS), int(self.waiting > 0))
            while len(self.copies) < wanted:
                copy = {"name": f"ama-gate-{int(now)}-{len(self.all)}", "start": now, "end": None, "ready": False,
                        "last": now, "inside": 0, "busy": 0.0, "busy_from": now, "requests": 0}  # fmt: skip
                self.all.append(copy)
                self.copies.append(copy)
                threading.Thread(target=self.watch, args=(copy,), daemon=True).start()
            for copy in list(self.copies):
                if len(self.copies) > wanted and not copy["inside"] and now - copy["last"] >= self.idle:
                    self.retire(copy)

    def watch(self, copy):
        """Start one copy, and ask it every second if it is ready. The first "no" after a "yes" ends its work."""
        try:
            copy["url"] = self.start(copy["name"])
        except RuntimeError as error:
            print(error, flush=True)
            time.sleep(5)
            return self.retire(copy)
        while copy in self.copies:
            ready = self.ready(copy["url"])
            with self.changed:
                if ready and not copy["ready"]:
                    copy["ready"], copy["last"] = True, time.time()
                    self.changed.notify_all()
            if not ready and (copy["ready"] or time.time() - copy["start"] > START_LIMIT):
                return self.retire(copy)
            time.sleep(1 if ready else 0.2)

    def retire(self, copy):
        with self.changed:
            if copy in self.copies:
                self.copies.remove(copy)
                threading.Thread(target=self.finish, args=(copy,)).start()

    def finish(self, copy):
        self.stop(copy["name"])
        copy["end"] = time.time()
        self.write({"copy": copy["name"], "start": copy["start"], "end": copy["end"], "busy": copy["busy"], "requests": copy["requests"]})

    def status(self):
        """Copies now, and three sums over every copy that ever lived."""
        with self.changed:
            now = time.time()
            return {
                "copies": len(self.copies),
                "alive": sum((c["end"] or now) - c["start"] for c in self.all),
                "busy": sum(c["busy"] + (now - c["busy_from"] if c["inside"] else 0) for c in self.all),
                "requests": sum(c["requests"] for c in self.all),
            }


def handler(gate):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, json.dumps(gate.status()).encode())

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            try:
                copy = gate.enter()
            except TimeoutError as error:
                return self.reply(503, json.dumps({"error": str(error)}).encode())
            try:  # no retry: every lost request must be visible
                with urllib.request.urlopen(urllib.request.Request(copy["url"] + self.path, body, JSON), timeout=30) as answer:
                    result = answer.status, answer.read()
            except urllib.error.HTTPError as error:
                result = error.code, error.read()
            except (OSError, http.client.HTTPException) as error:
                result = 502, json.dumps({"error": type(error).__name__}).encode()
            finally:
                gate.leave(copy)
            return self.reply(*result)

        def log_message(self, *args):
            pass

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads, request_queue_size = True, 128


def listen(idle):
    if not (lab.SHARED / "v1" / "model.json").exists():
        raise SystemExit("no model yet: run `python local.py up` first")
    keeper = Gate(idle)
    server = Server(("127.0.0.1", int(ADDRESS.split(":")[1])), handler(keeper))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    seen = None
    try:
        while True:
            keeper.tick()
            if len(keeper.copies) != seen:
                seen = len(keeper.copies)
                print(time.strftime("%H:%M:%S"), "copies:", seen, flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("stopping the copies")
        for copy in list(keeper.copies):
            keeper.retire(copy)  # Python waits for these threads before it ends


def check():
    stopped = []
    toy = Gate(0.2, start=lambda name: name, stop=stopped.append, ready=lambda url: True, write=lambda entry: None)
    copy = toy.enter()
    assert toy.status()["copies"] == 1 and copy["requests"] == 1
    toy.arrivals.extend([time.time()] * 199)  # 200 requests in 10 seconds are 20 a second
    toy.tick()
    assert toy.status()["copies"] == 2
    toy.leave(copy)
    toy.arrivals.clear()
    time.sleep(0.5)
    toy.tick()
    time.sleep(0.2)
    assert toy.status()["copies"] == 0 and len(stopped) == 2
    print("the gate holds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--idle", type=float, default=60, help="seconds without a request until a copy stops")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        listen(args.idle)
