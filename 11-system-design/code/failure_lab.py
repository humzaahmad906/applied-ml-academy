"""Not run in full for the lesson. A service in trouble and callers that retry, simulated (lesson 11.7).

python code/failure_lab.py          # all three experiments, plain Python, no packages

Only toy checks were made: the functions on a few calls, and the experiments with very short settings.
The simulation has one service and no network. Use it to compare rules, never to predict a real outage.
"""
import heapq
import itertools
import random
import time
from collections import deque
from dataclasses import dataclass

from queue_lab import poisson_arrivals

SEEDS = range(5)


# ---------- 1. Sums ----------
def in_a_row(*shares: float) -> float:
    """All parts are needed, and they fail independently."""
    up = 1.0
    for share in shares:
        up *= share
    return up


def copies(share: float, count: int, together: float = 0.0) -> float:
    """One copy is enough. `together`: share of time when a common cause takes all copies down at once."""
    alone = (1 - share - together) / (1 - together)      # a copy's own faults, outside the common ones
    if alone < 0:
        raise ValueError("together cannot be larger than 1 - share")
    return (1 - together) * (1 - alone ** count)


# ---------- 2. A switch that stops calls to a failing service ----------
class Breaker:
    """After `limit` failures in a row, refuse calls for `rest` seconds. Then let one call through as a test."""

    def __init__(self, limit: int = 5, rest: float = 10.0, clock=time.monotonic):
        self.limit, self.rest, self.clock = limit, rest, clock
        self.failures, self.opened_at, self.testing = 0, None, False

    def allows(self) -> bool:
        if self.opened_at is None:
            return True
        if not self.testing and self.clock() - self.opened_at >= self.rest:
            self.testing = True                    # exactly one test call
            return True
        return False

    def record(self, ok: bool) -> None:
        """Call this once after every call that was allowed."""
        self.testing = False
        if ok:
            self.failures, self.opened_at = 0, None
            return
        self.failures += 1
        if self.opened_at is not None or self.failures >= self.limit:
            self.opened_at = self.clock()


# ---------- 3. The simulation ----------
@dataclass
class Rules:
    """How callers behave, and what the service does with late calls."""
    tries: int = 1                                 # the first call included
    wait: float = 0.0                              # base of the random, growing wait. 0: retry at once
    budget: float | None = None                    # retries allowed for each new request. None: no limit
    skip_late: bool = False                        # the service drops calls that it cannot finish in time


def simulate(arrivals, rules, servers=10, work=0.1, patience=1.0, trouble=(60, 70), slower=10, seed=0):
    """Calls take `work` seconds, and `slower` times as long if they start during `trouble`.

    A caller gives up after `patience` seconds. Unless skip_late is set, the service does the work anyway.
    (skip_late compares the time left with the normal work time. The service does not know that it is slow.)
    Returns (answered, sent): for each request True or False, and the time of every call that was sent.
    """
    rng, order = random.Random(seed), itertools.count()
    events = [(t, next(order), "send", (i, 0)) for i, t in enumerate(arrivals)]
    heapq.heapify(events)
    line, free = deque(), servers
    answered, sent = [False] * len(arrivals), []
    tokens = 10.0                                  # a small start, so that a quiet service may retry too

    while events:
        now, _, kind, call = heapq.heappop(events)
        request, attempt = call[:2]
        if kind == "send":
            if attempt == 0 and rules.budget is not None:
                tokens = min(10.0, tokens + rules.budget)
            sent.append(now)
            line.append((request, attempt, now + patience))
            heapq.heappush(events, (now + patience, next(order), "give up", call))
        elif kind == "done":
            free += 1
            if now <= call[2]:
                answered[request] = True
        elif kind == "give up" and not answered[request] and attempt + 1 < rules.tries:
            if rules.budget is None or tokens >= 1:
                if rules.budget is not None:
                    tokens -= 1
                pause = rng.uniform(0, rules.wait * 2 ** attempt)
                heapq.heappush(events, (now + pause, next(order), "send", (request, attempt + 1)))
        while free and line:
            waiting = line.popleft()
            if rules.skip_late and now + work > waiting[2]:
                continue
            free -= 1
            took = work * (slower if trouble[0] <= now < trouble[1] else 1)
            heapq.heappush(events, (now + took, next(order), "done", waiting))
    return answered, sent


# ---------- 4. Experiments ----------
def share_between(arrivals, answered, start, end):
    inside = [ok for t, ok in zip(arrivals, answered) if start <= t < end]
    return sum(inside) / len(inside) if inside else float("nan")


RULES = {
    "never retry": Rules(),
    "3 tries at once": Rules(tries=3),
    "3 tries, random waits": Rules(tries=3, wait=1.0),
    "random waits, budget 10%": Rules(tries=3, wait=1.0, budget=0.1),
    "3 tries at once, skip late": Rules(tries=3, skip_late=True),
    "all repairs": Rules(tries=3, wait=1.0, budget=0.1, skip_late=True),
}


def experiment_trouble(rate=80, seconds=300, trouble=(60, 70)):
    end = trouble[1]
    windows = [(0, trouble[0]), trouble, (end, end + 30), (seconds - 60, seconds)]
    print(f"1. Room for 100 calls a second, {rate} requests a second, trouble from second {trouble[0]} to {end}")
    print("Requests answered in time, lowest and highest of the runs, and the calls sent for each request")
    print(f"{'':28}" + "".join(f"{f'{a} to {b} s':>16}" for a, b in windows) + f"{'calls':>14}")
    for name, rules in RULES.items():
        rows, calls = [], []
        for seed in SEEDS:
            arrivals = poisson_arrivals(rate, seconds, seed)
            answered, sent = simulate(arrivals, rules, trouble=trouble, seed=seed)
            rows.append([share_between(arrivals, answered, a, b) for a, b in windows])
            calls.append(len(sent) / len(arrivals))
        cells = [f"{min(c):.0%} to {max(c):.0%}" for c in zip(*rows)]
        print(f"{name:28}" + "".join(f"{c:>16}" for c in cells) + f"{min(calls):>7.2f}-{max(calls):.2f}")


def experiment_load(seconds=300, trouble=(60, 70)):
    print("\n2. Same trouble, three tries at once, other loads. Requests answered in the last minute")
    for rate in (30, 50, 70, 80, 90):
        last = []
        for seed in SEEDS:
            arrivals = poisson_arrivals(rate, seconds, seed)
            answered, _ = simulate(arrivals, RULES["3 tries at once"], trouble=trouble, seed=seed)
            last.append(share_between(arrivals, answered, seconds - 60, seconds))
        print(f"{rate:>4} a second: {min(last):.0%} to {max(last):.0%}")


def experiment_fan_out(pages=20_000, slow=0.01, seed=0):
    print("\n3. Share of pages that meet at least one slow call (1 call in 100 is slow): formula, simulated,")
    print("   and simulated when a slow call gets a second copy that is slow independently")
    rng = random.Random(seed)
    for parts in (1, 10, 100):
        plain = sum(any(rng.random() < slow for _ in range(parts)) for _ in range(pages)) / pages
        twice = sum(any(rng.random() < slow and rng.random() < slow for _ in range(parts))
                    for _ in range(pages)) / pages
        print(f"{parts:>4} calls: {1 - (1 - slow) ** parts:.1%}  {plain:.1%}  {twice:.1%}")


if __name__ == "__main__":
    experiment_trouble()
    experiment_load()
    experiment_fan_out()
