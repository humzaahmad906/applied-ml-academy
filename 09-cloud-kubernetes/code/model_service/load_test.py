"""Send steady traffic through a small router and count lost requests. Pure parts checked; not run on containers yet.

    python load_test.py --rate 30 --seconds 20 --targets one=8081
    python load_test.py --rate 10 --seconds 30 --stop one

The router asks every target for /ready once per second and sends requests
only to targets that said yes. It never retries, so every loss is visible.
Standard library only.
"""

import argparse
import http.client
import json
import math
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BODY = json.dumps({"rows": [[0.0] * 30]})
TIMEOUT = 10


def call(port, method, path, body=None, timeout=TIMEOUT):
    """Make one request on a new connection. Return "ok" or the reason it failed."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(method, path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        response.read()
        return "ok" if response.status == 200 else f"status {response.status}"
    except ConnectionRefusedError:
        return "refused"
    except TimeoutError:
        return "timeout"
    except (OSError, http.client.HTTPException):
        return "connection cut"
    finally:
        connection.close()


def choose(targets, ready, number):
    """Round robin over the ready targets. None if there is no ready target."""
    candidates = [name for name in targets if ready.get(name)]
    return candidates[number % len(candidates)] if candidates else None


def percentile(values, share):
    """Nearest rank: the smallest value with at least this share at or under it."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def watch(name, port, ready, done):
    """Keep ready[name] up to date, once per second."""
    while not done.is_set():
        ready[name] = call(port, "GET", "/ready", timeout=1) == "ok"
        done.wait(1)


def run(targets, rate, seconds, stop=None, grace=10):
    """Return one (scheduled second, target, reason, waiting time) per request."""
    ready, done, results = {}, threading.Event(), []
    for name, port in targets.items():
        threading.Thread(target=watch, args=(name, port, ready, done), daemon=True).start()
    time.sleep(2)
    start = time.monotonic()

    def one_request(number, planned):
        name = choose(targets, ready, number)
        reason = call(targets[name], "POST", "/predict", BODY) if name else "no ready target"
        # Count from the planned time: waiting in a queue is waiting too.
        results.append((planned, name, reason, time.monotonic() - start - planned))

    def stop_target():
        time.sleep(seconds / 2)
        subprocess.run(
            ["docker", "compose", "stop", "--timeout", str(grace), stop], cwd=HERE, check=True
        )

    stopper = threading.Thread(target=stop_target)
    if stop:
        stopper.start()
    with ThreadPoolExecutor(max_workers=300) as pool:
        for number in range(int(rate * seconds)):
            planned = number / rate
            time.sleep(max(0, start + planned - time.monotonic()))
            pool.submit(one_request, number, planned)
    if stop:
        stopper.join()
    done.set()
    return results


def report(results):
    reasons = Counter((name or "-", reason) for _, name, reason, _ in results)
    lines = [f"{name:8} {reason:18} {count}" for (name, reason), count in sorted(reasons.items())]
    waits = [wait for _, _, reason, wait in results if reason == "ok"]
    lost = len(results) - len(waits)
    lines.append(f"sent {len(results)}, lost {lost}")
    if waits:
        lines.append(f"seconds: p50 {percentile(waits, 0.5):.3f}, p95 {percentile(waits, 0.95):.3f}")
    failed = [planned for planned, _, reason, _ in results if reason != "ok"]
    if failed:
        lines.append(f"failed requests were planned from {min(failed):.1f} s to {max(failed):.1f} s")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", nargs="+", default=["one=8081", "two=8082"], metavar="NAME=PORT")
    parser.add_argument("--rate", type=float, default=10, help="requests per second, all targets together")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--stop", help="service to stop halfway")
    parser.add_argument("--grace", type=int, default=10, help="seconds between SIGTERM and SIGKILL")
    args = parser.parse_args()
    ports = {name: int(port) for name, port in (item.split("=") for item in args.targets)}
    sys.stdout.write(report(run(ports, args.rate, args.seconds, args.stop, args.grace)) + "\n")
