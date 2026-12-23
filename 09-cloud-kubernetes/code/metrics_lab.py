"""Lab for lesson 9.22. Checked for a few seconds with a hand-written toy model; not run as in the lesson yet.

    python metrics_lab.py                              the hand examples
    python metrics_lab.py hunt --case A --model FILE   two copies, traffic, perhaps a fault
    python metrics_lab.py read                         in a second terminal: read the signals
    python metrics_lab.py answers                      what each case was

`hunt` starts two copies of model_service/app.py on this machine, sends them
traffic through a small router and offers the router's metrics on
http://127.0.0.1:9109/metrics in the Prometheus text format. The router writes one
JSON line per request to hunt.log. No containers and no cloud are needed.
"""

import argparse
import bisect
import http.client
import json
import math
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SERVICE = Path(__file__).resolve().parent / "model_service"
COPIES = {"one": 8091, "two": 8092}
METRICS_PORT = 9109
BOUNDS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10]
TIMEOUT = 10

# Do not read this table before you have solved the cases.
CASES = {
    "A": {"two": {"MODEL_PATH": "missing.json"}},
    "B": {"bad_rows": 0.2},
    "C": {},
    "D": {"one": {"WORK_MS": "120"}, "two": {"WORK_MS": "120"}},
    "E": {"one": {"WAIT_MS": "400"}},
}
ANSWERS = {
    "A": "copy two never found its model file, so it is alive but never ready",
    "B": "one caller sends rows with 29 numbers; the service is fine",
    "C": "no fault: the healthy control",
    "D": "both copies get more work than their processor can do",
    "E": "copy one waits 400 ms in every request; copy two is fine",
}


# ---------- the parts that the lesson explains ----------

class Histogram:
    """Counts per bucket. A bound belongs to its bucket: 0.1 counts as "at or under 0.1"."""

    def __init__(self, bounds):
        self.bounds = sorted(bounds)
        self.counts = [0] * (len(self.bounds) + 1)     # the last one is "above every bound"
        self.sum = 0.0

    def observe(self, value):
        self.counts[bisect.bisect_left(self.bounds, value)] += 1
        self.sum += value

    def merge(self, other):
        if self.bounds != other.bounds:
            raise ValueError("histograms with different bounds cannot be added")
        result = Histogram(self.bounds)
        result.counts = [a + b for a, b in zip(self.counts, other.counts)]
        result.sum = self.sum + other.sum
        return result

    def quantile(self, share):
        """Estimate, assuming that values are spread evenly inside a bucket."""
        total = sum(self.counts)
        if total == 0:
            return math.nan
        rank, below = share * total, 0
        for i, count in enumerate(self.counts):
            if count and below + count >= rank:
                if i == len(self.bounds):
                    return self.bounds[-1]             # all we know: above the last bound
                low = self.bounds[i - 1] if i else 0.0
                return low + (self.bounds[i] - low) * (rank - below) / count
            below += count
        return self.bounds[-1]


def exact_quantile(values, share):
    """Nearest rank: the smallest value with at least this share at or under it."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def burn_rate(errors, total, target):
    """How many times faster than allowed the error budget is being used."""
    return 0.0 if total == 0 else (errors / total) / (1 - target)


def should_page(long_window, short_window, target, factor=14.4):
    """Each window is (errors, total). Both must burn too fast."""
    return all(burn_rate(*window, target) > factor for window in (long_window, short_window))


# ---------- the router and its metrics ----------

class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = defaultdict(int)
        self.seconds = {name: Histogram(BOUNDS) for name in COPIES}
        self.in_flight = dict.fromkeys(COPIES, 0)
        self.ready = dict.fromkeys(COPIES, 0)

    def text(self):
        """The Prometheus text format, version 0.0.4."""
        with self.lock:
            lines = ["# TYPE router_requests_total counter"]
            for (copy, code), count in sorted(self.requests.items()):
                lines.append(f'router_requests_total{{copy="{copy}",code="{code}"}} {count}')
            lines.append("# TYPE router_request_duration_seconds histogram")
            for copy, histogram in self.seconds.items():
                running = 0
                for bound, count in zip([*histogram.bounds, "+Inf"], histogram.counts):
                    running += count
                    lines.append(f'router_request_duration_seconds_bucket{{copy="{copy}",le="{bound}"}} {running}')
                lines.append(f'router_request_duration_seconds_sum{{copy="{copy}"}} {histogram.sum}')
                lines.append(f'router_request_duration_seconds_count{{copy="{copy}"}} {running}')
            for name, values in (("router_in_flight", self.in_flight), ("router_copy_ready", self.ready)):
                lines.append(f"# TYPE {name} gauge")
                lines += [f'{name}{{copy="{copy}"}} {value}' for copy, value in values.items()]
        return "\n".join(lines) + "\n"


def call(port, method, path, body=None, headers=None, timeout=TIMEOUT):
    """Return (code, text). Code is the HTTP status, or a word if there was no answer."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(method, path, body, {"Content-Type": "application/json", **(headers or {})})
        response = connection.getresponse()
        return str(response.status), response.read().decode()
    except TimeoutError:
        return "timeout", ""
    except (OSError, http.client.HTTPException) as error:
        return "no_answer", repr(error)
    finally:
        connection.close()


def send(metrics, copy, columns, log):
    trace_id, span_id = secrets.token_hex(16), secrets.token_hex(8)
    with metrics.lock:
        metrics.in_flight[copy] += 1
    start = time.monotonic()
    code, answer = call(COPIES[copy], "POST", "/predict", json.dumps({"rows": [[0.0] * columns]}),
                        {"traceparent": f"00-{trace_id}-{span_id}-01"})
    seconds = time.monotonic() - start
    line = {"time": time.time(), "trace_id": trace_id, "copy": copy, "code": code, "seconds": round(seconds, 4)}
    if code != "200":
        line["answer"] = answer[:300]
    with metrics.lock:
        metrics.in_flight[copy] -= 1
        metrics.requests[copy, code] += 1
        metrics.seconds[copy].observe(seconds)
        log.write(json.dumps(line) + "\n")
        log.flush()


def watch(metrics, copy, done):
    while not done.is_set():
        metrics.ready[copy] = int(call(COPIES[copy], "GET", "/ready", timeout=1)[0] == "200")
        done.wait(1)


def start_copy(name, model, settings):
    environment = {**os.environ, "MODEL_PATH": model, **settings}
    command = [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1",
               "--port", str(COPIES[name]), "--log-level", "critical"]
    return subprocess.Popen(command, cwd=SERVICE, env=environment)


def serve_metrics(metrics):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = metrics.text().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", METRICS_PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def hunt(case, model, rate, seconds, log_path):
    fault, metrics, done = CASES[case], Metrics(), threading.Event()
    server = serve_metrics(metrics)
    processes = [start_copy(name, str(Path(model).resolve()), fault.get(name, {})) for name in COPIES]
    try:
        for name in COPIES:
            threading.Thread(target=watch, args=(metrics, name, done), daemon=True).start()
        time.sleep(5)
        if not any(metrics.ready.values()):
            raise SystemExit("no copy is ready: does --model point to a trained model file?")
        every = round(1 / fault["bad_rows"]) if "bad_rows" in fault else 0
        start = time.monotonic()
        with open(log_path, "w", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=400) as pool:
            for number in range(int(rate * seconds)):
                time.sleep(max(0, start + number / rate - time.monotonic()))
                open_copies = [name for name in COPIES if metrics.ready[name]]
                if not open_copies:
                    with metrics.lock:
                        metrics.requests["none", "no_ready_copy"] += 1
                    continue
                columns = 29 if every and number // 2 % every == 0 else 30
                pool.submit(send, metrics, open_copies[number % len(open_copies)], columns, log)
    finally:
        done.set()
        server.shutdown()
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait()


# ---------- a very small Prometheus: scrape twice and compare ----------

SAMPLE = re.compile(r'^(\w+)\{(.*)\} (\S+)$')


def scrape():
    code, text = call(METRICS_PORT, "GET", "/metrics")
    if code != "200":
        raise SystemExit("no metrics: is `hunt` running in another terminal?")
    samples = {}
    for line in text.splitlines():
        if match := SAMPLE.match(line):
            name, labels, value = match.groups()
            samples[name, tuple(sorted(re.findall(r'(\w+)="([^"]*)"', labels)))] = float(value)
    return samples


def compare(before, after, seconds):
    """One line per copy, from the difference between two scrapes."""
    lines = [f"{'copy':6}{'ready':>6}{'in flight':>11}{'per s':>8}{'p95 s':>8}  codes"]
    everything = Histogram(BOUNDS)

    def value(name, **labels):
        return after.get((name, tuple(sorted(labels.items()))), 0)

    for copy in COPIES:
        histogram, below = Histogram(BOUNDS), 0
        for i, bound in enumerate([*BOUNDS, "+Inf"]):
            key = "router_request_duration_seconds_bucket", (("copy", copy), ("le", str(bound)))
            growth = after.get(key, 0) - before.get(key, 0)
            histogram.counts[i], below = int(growth - below), growth
        everything = everything.merge(histogram)
        codes = {dict(labels)["code"]: int(count - before.get((name, labels), 0))
                 for (name, labels), count in after.items()
                 if name == "router_requests_total" and dict(labels)["copy"] == copy}
        lines.append(f"{copy:6}{value('router_copy_ready', copy=copy):6.0f}{value('router_in_flight', copy=copy):11.0f}"
                     f"{below / seconds:8.1f}{histogram.quantile(0.95):8.3f}  {codes}")
    lines.append(f"{'both':6}{'':25}{everything.quantile(0.95):8.3f}")
    refused = "router_requests_total", (("code", "no_ready_copy"), ("copy", "none"))
    if after.get(refused, 0) > before.get(refused, 0):
        lines.append(f"no ready copy: {after[refused] - before.get(refused, 0):.0f} requests")
    return "\n".join(lines)


def examples():
    replicas = [[0.1] * 900, [1.0] * 100]
    mean = sum(exact_quantile(values, 0.95) for values in replicas) / 2
    together = exact_quantile(replicas[0] + replicas[1], 0.95)
    histogram = Histogram([0.1, 0.25, 0.5])
    histogram.counts = [60, 30, 8, 2]
    return (f"mean of two p95 values {mean:.3f} s, true p95 {together:.3f} s\n"
            f"p95 from the buckets {histogram.quantile(0.95):.3f} s\n"
            f"burn rate at 2% errors with a 99.9% target {burn_rate(2, 100, 0.999):.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="examples", choices=["examples", "hunt", "read", "answers"])
    parser.add_argument("--case", choices=sorted(CASES), default="C")
    parser.add_argument("--model", default="model.json")
    parser.add_argument("--rate", type=float, default=20, help="requests per second, both copies together")
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--window", type=float, default=15, help="seconds between the two scrapes of `read`")
    parser.add_argument("--log", default="hunt.log")
    args = parser.parse_args()
    if args.command == "hunt":
        hunt(args.case, args.model, args.rate, args.seconds, args.log)
    elif args.command == "read":
        first = scrape()
        time.sleep(args.window)
        sys.stdout.write(compare(first, scrape(), args.window) + "\n")
    elif args.command == "answers":
        sys.stdout.write("\n".join(f"{case}: {text}" for case, text in ANSWERS.items()) + "\n")
    else:
        sys.stdout.write(examples() + "\n")
