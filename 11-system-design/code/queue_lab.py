"""Not run in full for the lesson. A waiting line simulated with the standard library only (lesson 11.5).

python code/queue_lab.py            # all four experiments, plain Python, no packages

Only toy checks were made: the functions on a few requests, and the experiments on one minute of traffic.
Other lessons import poisson_arrivals, simulate_queue and percentile. All times are in seconds.
"""
import heapq
import math
import random


# ---------- 1. The parts that other lessons use ----------
def poisson_arrivals(rate: float, seconds: float, seed: int) -> list[float]:
    """Arrival times between 0 and `seconds`: `rate` a second on average, each independent of the others."""
    if rate <= 0:
        raise ValueError("rate must be above 0")
    rng = random.Random(seed)
    times, now = [], rng.expovariate(rate)
    while now < seconds:
        times.append(now)
        now += rng.expovariate(rate)
    return times


def simulate_queue(arrivals: list[float], service: list[float], servers: int) -> list[float]:
    """The wait of each request before its work starts. One line, first come first served."""
    if len(arrivals) != len(service):
        raise ValueError("give one service time for each arrival")
    if servers < 1:
        raise ValueError("servers must be at least 1")
    if any(later < earlier for earlier, later in zip(arrivals, arrivals[1:])):
        raise ValueError("arrivals must be sorted")
    free_at = [0.0] * servers                      # a heap: the server that is free first is on top
    waits = []
    for arrived, work in zip(arrivals, service):
        start = max(arrived, free_at[0])
        waits.append(start - arrived)
        heapq.heapreplace(free_at, start + work)
    return waits


def percentile(values: list[float], q: float) -> float:
    """The smallest value that has at least q percent of all values at or below it (nearest rank)."""
    if not values:
        raise ValueError("no values")
    if not 0 <= q <= 100:
        raise ValueError("q must be from 0 to 100")
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered) / 100)) - 1]


# ---------- 2. Three kinds of work with the same average ----------
def work_times(kind: str, count: int, mean: float, seed: int) -> list[float]:
    """even: all the same. random: exponential. mixed: nine in ten short, one in ten eleven times as long."""
    rng = random.Random(seed)
    if kind == "even":
        return [mean] * count
    if kind == "random":
        return [rng.expovariate(1 / mean) for _ in range(count)]
    if kind == "mixed":
        return [mean * (5.5 if rng.random() < 0.1 else 0.5) for _ in range(count)]
    raise ValueError(f"unknown kind of work: {kind}")


# ---------- 3. The formulas from the lesson ----------
def paper_wait(busy: float, mean: float, mean_left: float) -> float:
    """Average wait with one server. mean_left: what is left, on average, of a job in progress."""
    return busy * mean_left / (1 - busy)


# ---------- 4. A line with a limit ----------
def simulate_limited(arrivals: list[float], service: list[float], servers: int, max_line: int) -> list[float | None]:
    """Like simulate_queue, but a request that finds max_line others waiting is refused (None)."""
    free_at = [0.0] * servers
    starts: list[float] = []                       # start times of accepted requests, in order
    first_waiting = 0                              # everything before this index has started
    waits: list[float | None] = []
    for arrived, work in zip(arrivals, service):
        while first_waiting < len(starts) and starts[first_waiting] <= arrived:
            first_waiting += 1
        start = max(arrived, free_at[0])
        if start > arrived and len(starts) - first_waiting >= max_line:
            waits.append(None)
            continue
        waits.append(start - arrived)
        starts.append(start)
        heapq.heapreplace(free_at, start + work)
    return waits


# ---------- 5. Experiments ----------
MEAN = 0.1                                         # average work: 100 ms
SEEDS = range(5)
SECONDS, WARM_UP = 20_000, 2_000                   # the line starts empty, so the first part is not counted


def after_warm_up(arrivals, waits):
    return [w for a, w in zip(arrivals, waits) if a >= WARM_UP]


def spread(values, digits=0):
    """Lowest and highest of the runs, in milliseconds."""
    return f"{min(values) * 1000:.{digits}f} to {max(values) * 1000:.{digits}f}"


def one_setting(busy, servers, kind):
    """Average, middle and 99th percentile wait for each seed."""
    rows = []
    for seed in SEEDS:
        arrivals = poisson_arrivals(busy * servers / MEAN, SECONDS / servers + WARM_UP, seed)
        waits = after_warm_up(arrivals, simulate_queue(
            arrivals, work_times(kind, len(arrivals), MEAN, seed + 1000), servers))
        rows.append((sum(waits) / len(waits), percentile(waits, 50), percentile(waits, 99)))
    return list(zip(*rows))


def show(title, settings):
    print(f"\n{title}\n{'':34}{'average ms':>20}{'middle ms':>20}{'slowest 1% ms':>20}")
    for label, busy, servers, kind in settings:
        average, middle, slow = one_setting(busy, servers, kind)
        print(f"{label:34}{spread(average):>20}{spread(middle):>20}{spread(slow):>20}")


def experiment_busy():
    show("1. One server, random work", [
        (f"{busy:.0%} busy (formula {paper_wait(busy, MEAN, MEAN) * 1000:.0f} on average)", busy, 1, "random")
        for busy in (0.5, 0.8, 0.9, 0.95)])


def experiment_servers():
    show("2. Same load for each server, one shared line, 90% busy", [
        ("1 server (formula 900)", 0.9, 1, "random"),
        ("2 servers (formula 426)", 0.9, 2, "random"),
        ("10 servers", 0.9, 10, "random")])


def experiment_work():
    left = {"even": MEAN / 2, "random": MEAN, "mixed": 1.625 * MEAN}
    show("3. Same average work, one server, 80% busy", [
        (f"{kind} (formula {paper_wait(0.8, MEAN, left[kind]) * 1000:.0f})", 0.8, 1, kind) for kind in left])


def experiment_limit(patience=2.0):
    """20% too much load for ten minutes. How many requests get an answer that starts within `patience`?"""
    print(f"\n4. One server, 12 requests a second, room for 10. Users wait {patience:g} s")
    print(f"{'':20}{'refused':>16}{'started in time':>20}")
    for label, max_line in (("no limit", 10**9), ("limit 20", 20), ("limit 5", 5)):
        refused, in_time = [], []
        for seed in SEEDS:
            arrivals = poisson_arrivals(12, 600, seed)
            waits = simulate_limited(arrivals, work_times("random", len(arrivals), MEAN, seed + 1000), 1, max_line)
            refused.append(waits.count(None) / len(waits))
            in_time.append(sum(w is not None and w <= patience for w in waits) / len(waits))
        print(f"{label:20}{min(refused):>8.0%} to {max(refused):<4.0%}{min(in_time):>12.0%} to {max(in_time):<4.0%}")


if __name__ == "__main__":
    experiment_busy()
    experiment_servers()
    experiment_work()
    experiment_limit()
