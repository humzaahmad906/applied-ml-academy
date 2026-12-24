"""Lab for lesson 9.31. The simulation was checked on toy traffic only; "ask" was never sent to a real endpoint.

    python code/endpoint_lab.py                      four shapes, three kinds of traffic
    python code/endpoint_lab.py --instances 3        more machines behind the online endpoint
    python code/endpoint_lab.py ask --requests 200   count the answers of a real endpoint

"ask" reads ENDPOINT_URL and ENDPOINT_TOKEN from the environment.
Times and prices are inputs. The defaults are the example values of the lesson.
"""

import argparse
import heapq
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from pathlib import Path

DAY = 24 * 3600


def instances_needed(rate, seconds, slots, target=0.6):
    """Machines for `rate` requests per second, when each slot may be busy `target` of the time."""
    return math.ceil(round(rate * seconds / (slots * target), 9))


def quota_cores(instances, cores):
    """Azure keeps 20% extra for upgrades on most sizes: ceil(1.2 x instances) x cores."""
    return math.ceil(instances * 12 / 10) * cores


def split_range(requests, share):
    """About 95% of the counts that a fair split would give (mean and two standard deviations)."""
    mean = requests * share
    spread = 2 * math.sqrt(requests * share * (1 - share))
    return mean - spread, mean + spread


# ---------- traffic: arrival times in seconds, over one day ----------

def poisson(rate, start, end, rng):
    """Random arrivals with `rate` per second on average."""
    times, now = [], start
    while (now := now + rng.expovariate(rate)) < end:
        times.append(now)
    return times


def traffic(seed=0):
    rng = random.Random(seed)
    bursts = [time_ for hour in (8, 11, 14, 17)
              for time_ in poisson(50, hour * 3600, hour * 3600 + 60, rng)]
    return {
        "rare": poisson(10 / DAY, 0, DAY, rng),
        "steady": poisson(5, 0, DAY, rng),
        "bursts": bursts,
    }


# ---------- four shapes: each returns (seconds until each answer, cost) ----------

def online(arrivals, seconds, slots, instances, hourly):
    """Machines that always run. A request takes the first free slot."""
    free = [0.0] * (slots * instances)
    answers = []
    for now in arrivals:
        end = max(now, heapq.heappop(free)) + seconds
        heapq.heappush(free, end)
        answers.append(end - now)
    return answers, instances * 24 * hourly


def serverless(arrivals, seconds, cold, keep_warm, per_second):
    """One container per request. A container stays warm for a while and is used again.

    Only the time of the answers is billed here. Whether the start is billed too
    depends on the service: check its price page.
    """
    busy, idle = [], deque()              # end times; idle is ordered, oldest first
    answers = []
    for now in arrivals:
        while busy and busy[0] <= now:
            idle.append(heapq.heappop(busy))
        while idle and now - idle[0] > keep_warm:
            idle.popleft()
        if idle:
            idle.pop()
            wait = 0.0
        else:
            wait = cold
        heapq.heappush(busy, now + wait + seconds)
        answers.append(wait + seconds)
    return answers, len(arrivals) * seconds * per_second


def asynchronous(arrivals, seconds, slots, boot, cooldown, hourly):
    """A queue and one machine. It starts on the first request and stops after `cooldown` idle seconds."""
    answers, paid = [], 0.0
    started, last_end, free = None, 0.0, []
    for now in arrivals:
        if started is None or now > last_end + cooldown:
            if started is not None:
                paid += last_end + cooldown - started
            started, free = now, [now + boot] * slots
        end = max(now, heapq.heappop(free)) + seconds
        heapq.heappush(free, end)
        last_end = max(last_end, end)
        answers.append(end - now)
    if started is not None:
        paid += last_end + cooldown - started
    return answers, paid / 3600 * hourly


def batch(arrivals, seconds, slots, boot, hourly):
    """Collect everything and score it once, at the end of the day."""
    if not arrivals:
        return [], 0.0
    run = boot + math.ceil(len(arrivals) / slots) * seconds
    return [DAY + run - now for now in arrivals], run / 3600 * hourly


# ---------- report ----------

def percentile(values, share):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def compare(args):
    seconds, slots = args.seconds, args.slots
    for name, arrivals in traffic(args.seed).items():
        results = {
            "online": online(arrivals, seconds, slots, args.instances, args.hourly),
            "serverless": serverless(arrivals, seconds, args.cold, args.keep_warm, args.per_second),
            "asynchronous": asynchronous(arrivals, seconds, slots, args.boot, args.cooldown, args.hourly),
            "batch": batch(arrivals, seconds, slots, args.boot, args.hourly),
        }
        print(f"\n{name}: {len(arrivals)} requests in a day")
        print(f"  {'shape':<14}{'median s':>10}{'p95 s':>10}{'over limit':>12}{'cost a day':>12}")
        for shape, (answers, cost) in results.items():
            late = sum(answer > args.limit for answer in answers) / len(answers)
            print(f"  {shape:<14}{percentile(answers, 0.5):>10.2f}{percentile(answers, 0.95):>10.2f}"
                  f"{late:>12.1%}{cost:>12.5f}")


def ask(args):
    """Send requests one after another. Count versions, and check each answer with the local models."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "model_service"))
    from model import load, predict

    row = [[0.0] * 30]
    expected = {}
    for path in args.models:
        model = load(path)
        expected[model["version"]] = predict(model, row)[0]
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['ENDPOINT_TOKEN']}"}
    if args.deployment:
        headers["azureml-model-deployment"] = args.deployment
    call = urllib.request.Request(os.environ["ENDPOINT_URL"], json.dumps({"rows": row}).encode(), headers)

    seen, wrong, times = Counter(), 0, []
    for _ in range(args.requests):
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(call, timeout=10) as response:
                answer = json.load(response)
        except urllib.error.HTTPError as error:
            seen[f"status {error.code}"] += 1
            continue
        except OSError:
            seen["no answer"] += 1
            continue
        times.append(time.perf_counter() - start)
        seen[answer["version"]] += 1
        if answer["version"] in expected:
            wrong += not math.isclose(answer["predictions"][0], expected[answer["version"]], abs_tol=1e-9)
    print("answers:", dict(seen))
    if expected:
        print("answers that differ from the local model:", wrong)
    if times:
        print(f"seconds: median {percentile(times, 0.5):.3f}, p95 {percentile(times, 0.95):.3f}")
    if not args.deployment:
        low, high = split_range(args.requests, 0.1)
        print(f"a fair split of 10% would give about {max(0, low):.0f} to {high:.0f} of {args.requests}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=0.12, help="work for one request")
    parser.add_argument("--slots", type=int, default=4, help="requests at once on one machine")
    parser.add_argument("--instances", type=int, default=1, help="machines of the online endpoint")
    parser.add_argument("--cold", type=float, default=8, help="start of a serverless container")
    parser.add_argument("--keep-warm", type=float, default=300)
    parser.add_argument("--boot", type=float, default=300, help="start of a machine")
    parser.add_argument("--cooldown", type=float, default=600)
    parser.add_argument("--limit", type=float, default=5, help="seconds until a user gives up")
    parser.add_argument("--hourly", type=float, default=0.115)
    parser.add_argument("--per-second", type=float, default=0.00004)
    parser.set_defaults(action=compare)
    commands = parser.add_subparsers()
    real = commands.add_parser("ask", help="send requests to a real endpoint")
    real.add_argument("--requests", type=int, default=200)
    real.add_argument("--deployment", help="ask one deployment directly")
    real.add_argument("--models", nargs="*", default=[], help="model files to check the answers with")
    real.set_defaults(action=ask)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
