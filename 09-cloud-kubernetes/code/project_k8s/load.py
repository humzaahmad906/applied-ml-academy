"""Send steady traffic and count every loss. Tried against a toy server, not in a cluster yet.

    HOST=front.example python code/project_k8s/load.py 20 60      20 requests per second for 60 seconds

Runs inside the cluster. It sends on a fixed schedule, opens a new connection for
each request and never retries. The last line it writes is a JSON summary.
"""

import http.client
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

BODY = json.dumps({"rows": [[0.0] * 30]})


def one_request(host, planned, start):
    """Return (planned second, version or None, reason, seconds since it was planned)."""
    version, reason = None, "ok"
    connection = http.client.HTTPConnection(host, timeout=10)
    try:
        connection.request("POST", "/predict", BODY, {"Content-Type": "application/json"})
        response = connection.getresponse()
        answer = response.read()
        if response.status == 200:
            version = json.loads(answer)["version"]
        else:
            reason = f"status {response.status}"
    except (OSError, http.client.HTTPException, ValueError) as error:
        reason = type(error).__name__
    finally:
        connection.close()
    return planned, version, reason, time.monotonic() - start - planned


def summary(results):
    failed = [planned for planned, _, reason, _ in results if reason != "ok"]
    waits = sorted(wait for _, _, reason, wait in results if reason == "ok")
    return {
        "sent": len(results),
        "lost": len(failed),
        "reasons": dict(Counter(reason for _, _, reason, _ in results if reason != "ok")),
        "versions": dict(Counter(version for _, version, _, _ in results if version)),
        "lost_from": min(failed, default=None),
        "lost_to": max(failed, default=None),
        "p95": round(waits[math.ceil(0.95 * len(waits)) - 1], 3) if waits else None,
    }


def run(host, rate, seconds):
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=200) as pool:
        jobs = []
        for number in range(int(rate * seconds)):
            planned = number / rate
            time.sleep(max(0, start + planned - time.monotonic()))
            jobs.append(pool.submit(one_request, host, planned, start))
    return summary([job.result() for job in jobs])


if __name__ == "__main__":
    sys.stdout.write("started\n")
    sys.stdout.flush()
    result = run(os.environ["HOST"], float(sys.argv[1]), float(sys.argv[2]))
    sys.stdout.write(json.dumps(result) + "\n")
