"""Send a steady stream of requests and find the gap. Tried against the service on a laptop, not through a real server.

    python watch.py http://ADDRESS --rate 10 --seconds 60

Start it, then release in a second terminal. Standard library only.
"""

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BODY = json.dumps({"rows": [[0.0] * 30]}).encode()


def ask(url):
    """True if one prediction came back in time. Never tries twice."""
    call = urllib.request.Request(f"{url}/predict", BODY, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(call, timeout=5) as response:
            return "predictions" in json.load(response)
    except (OSError, ValueError):
        return False


def watch(url, rate, seconds):
    """Send at fixed times, whether or not earlier answers are back. Return [(planned second, worked)]."""
    begin = time.monotonic()
    planned = [number / rate for number in range(int(rate * seconds))]

    def one(second):
        time.sleep(max(0, begin + second - time.monotonic()))
        return second, ask(url)

    # Enough threads for requests that all wait the full 5 seconds.
    with ThreadPoolExecutor(max_workers=int(rate * 6) + 1) as pool:
        return list(pool.map(one, planned))


def gaps(results):
    """Return [(start, length, failed)] for each row of failures.

    The length goes from the first failure to the next success. A gap that is still
    open at the end counts up to the last request, so it is really longer.
    """
    found = []
    start, failed = None, 0
    for second, worked in results:
        if not worked:
            start = second if start is None else start
            failed += 1
        elif start is not None:
            found.append((start, round(second - start, 3), failed))
            start, failed = None, 0
    if start is not None:
        found.append((start, round(results[-1][0] - start, 3), failed))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--rate", type=float, default=10)
    parser.add_argument("--seconds", type=float, default=60)
    args = parser.parse_args()
    results = watch(args.url.rstrip("/"), args.rate, args.seconds)
    found = gaps(results)
    sys.stdout.write(f"{len(results)} requests, {sum(not worked for _, worked in results)} failed\n")
    for start, length, failed in found:
        sys.stdout.write(f"gap at second {start:.1f}: {length:.1f} s, {failed} failed\n")
    if results and not results[-1][1]:
        sys.stdout.write("The last request failed too, so the last gap is not over.\n")


if __name__ == "__main__":
    # A hand-made case: 10 requests a second, away from second 2 to second 8.
    example = [(n / 10, not 20 <= n < 80) for n in range(100)]
    assert gaps(example) == [(2.0, 6.0, 60)]
    main()
