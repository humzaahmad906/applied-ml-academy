"""Lab for lesson 9.21. Run in full on a laptop. The traffic is invented, so the ranking is too.

    python code/autoscaler_lab.py                      compare three metrics with a fixed number of pods
    python code/autoscaler_lab.py --cold-start 390     the same, when a new pod needs 390 seconds

A small model of a Deployment under a HorizontalPodAutoscaler (HPA), in steps of one
second. It is simpler than the real controller: pods are all equal, nothing crashes,
and a removed pod disappears without losing requests (lesson 9.23 covers that).
"""

import argparse
import math
import random
from collections import deque

SYNC = 15                   # seconds between two looks of the autoscaler
SLOTS = 4                   # requests that one pod works on at once
REQUEST_SECONDS = 0.5       # how long one request takes, once it has a slot
CPU_SECONDS = 0.05          # how much of that time uses the processor
PER_POD = SLOTS / REQUEST_SECONDS           # 8 requests per second

# (seconds, requests per second): calm, doubled, calm, a short spike, calm.
TRAFFIC = [(600, 24), (1200, 48), (900, 24), (60, 96), (840, 24)]
TARGETS = {                 # the metric, always per pod, and the targets to try
    "cpu": [0.20, 0.25, 0.30, 0.60],        # cores, with a request of one core
    "queue": [0.5, 1, 2, 4],                # requests that wait for a slot
    "in flight": [2, 2.5, 3, 3.5],          # waiting plus running
}


def desired_replicas(current: int, metric: float, target: float, low: int, high: int,
                     tolerance: float = 0.1) -> int:
    """The HPA rule. `metric` is the average per replica, in the same unit as `target`."""
    if target <= 0 or low > high:
        raise ValueError("target must be above zero, and low must not be above high")
    ratio = metric / target
    # The tiny extra keeps 1.1 inside a tolerance of 0.1, whatever the rounding does.
    wanted = current if abs(ratio - 1) <= tolerance + 1e-9 else math.ceil(current * ratio - 1e-9)
    return max(low, min(high, wanted))


def cold_start(steps, extra_per_second):
    """Seconds until a new pod helps, and the requests that pile up until then."""
    seconds = sum(steps.values())
    return seconds, seconds * extra_per_second


def arrivals(plan, seed):
    """Requests per second as whole numbers, with random gaps between them."""
    rng = random.Random(seed)
    counts = []
    for seconds, rate in plan:
        for _ in range(seconds):
            count, clock = 0, rng.expovariate(rate)
            while clock < 1:
                count, clock = count + 1, clock + rng.expovariate(rate)
            counts.append(count)
    return counts


def simulate(trace, metric=None, target=None, start=4, low=2, high=30, delay=60, window=300):
    """Play one trace. With metric=None the number of pods stays at `start`.

    Returns the share of late requests (over 2 seconds of waiting, or never started),
    the pod-hours paid for, and the largest number of pods.
    """
    ready_at = [0] * start                  # for each pod, the second at which it can work
    waiting = deque()                       # [second of arrival, how many]
    recent = deque(maxlen=SYNC)             # the last 15 seconds of each signal
    wishes = deque([(0, start)])            # (second, wanted) for the stabilization window
    late = pod_seconds = 0
    most = start
    for now, count in enumerate(trace):
        ready = sum(moment <= now for moment in ready_at)
        if count:
            waiting.append([now, count])
        room = served = int(ready * PER_POD)
        while room and waiting:
            arrived, group = waiting[0]
            taken = min(room, group)
            room -= taken
            late += taken * (now - arrived > 2)
            if taken == group:
                waiting.popleft()
            else:
                waiting[0][1] -= taken
        served -= room
        queue = sum(group for _, group in waiting)
        recent.append({"cpu": served * CPU_SECONDS, "queue": queue,
                       "in flight": queue + served * REQUEST_SECONDS})
        pod_seconds += len(ready_at)        # a pod that is still starting costs money too

        if metric is None or now == 0 or now % SYNC:
            continue
        current = len(ready_at)
        # Dividing by all pods counts those still starting as zero. For CPU, the real
        # controller does this only on the way up. The window below hides the difference.
        average = sum(signal[metric] for signal in recent) / len(recent) / current
        wishes.append((now, desired_replicas(current, average, target, low, high)))
        while len(wishes) > 1 and wishes[0][0] <= now - window:
            wishes.popleft()
        wanted = wishes[-1][1]
        if wanted > current:                # up: at once, at most 4 pods or 100% per look
            wanted = min(wanted, current + max(4, current))
            ready_at += [now + delay] * (wanted - current)
        elif wanted < current:              # down: only to the highest wish in the window
            wanted = min(current, max(wish for _, wish in wishes))
            ready_at = sorted(ready_at)[:wanted]        # the newest pods go first
        most = max(most, len(ready_at))
    late += sum(group for _, group in waiting)
    return late / max(1, sum(trace)), pod_seconds / 3600, most


def average(rows):
    return [sum(column) / len(rows) for column in zip(*rows)]


def compare(seeds, delay, window, high):
    """For each metric and target: the autoscaler, and fixed pods that cost at least as much."""
    traces = [arrivals(TRAFFIC, seed) for seed in seeds]
    for metric, targets in TARGETS.items():
        for target in targets:
            scaled, fixed = [], []
            for trace in traces:
                row = simulate(trace, metric, target, delay=delay, window=window, high=high)
                pods = math.ceil(row[1] * 3600 / len(trace))        # rounding up helps the baseline
                scaled.append(row)
                fixed.append(simulate(trace, start=pods))
            worse = sum(a[0] >= b[0] for a, b in zip(scaled, fixed))
            yield metric, target, average(scaled), average(fixed), worse


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cold-start", type=int, default=60, help="seconds until a new pod works")
    parser.add_argument("--window", type=int, default=300, help="scale-down stabilization in seconds")
    parser.add_argument("--max", type=int, default=30, help="maxReplicas")
    parser.add_argument("--traces", type=int, default=20, help="random versions of the same traffic")
    args = parser.parse_args()

    print("                     autoscaled                    fixed, same cost or more")
    print("metric     target    late  pod-hours  most pods    late  pod-hours   not better in")
    for metric, target, scaled, fixed, worse in compare(
            range(args.traces), args.cold_start, args.window, args.max):
        print(f"{metric:<10} {target:>5}  {scaled[0]:>6.1%} {scaled[1]:>10.2f} {scaled[2]:>10.1f}"
              f"  {fixed[0]:>6.1%} {fixed[1]:>10.2f}   {worse} of {args.traces}")


if __name__ == "__main__":
    main()
