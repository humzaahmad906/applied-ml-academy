"""Lab for lesson 11.27. Not run yet at full size: its functions were checked on toy inputs,
and short trial runs only showed that it starts and ends.

    python code/checkpoint_lab.py

Simulates a long training run on many GPUs that fails at random moments, and
compares ways to save its state. The defaults are the example of the lesson, not
measurements: replace them with your own. All times inside the code are in minutes.
Only the standard library is needed.
"""

import argparse
import math
import random


def compute_minutes(weights, tokens, gpus, busy_share, peak=990e12):
    """Minutes of pure training: 6 operations per weight per token."""
    return 6 * weights * tokens / (gpus * peak * busy_share) / 60


def best_interval(pause, mean_gap):
    """Work between two saves that loses the least time (first-order rule)."""
    return math.sqrt(2 * pause * mean_gap)


def paper_overhead(interval, pause, upload, restart, mean_gap):
    """Extra time per minute of work, first-order rule. Only for interval far below mean_gap."""
    return pause / interval + (interval / 2 + upload + restart) / mean_gap


def exact_overhead(interval, pause, restart, mean_gap):
    """The same without the shortcut: failures at random, also during saves and restarts.

    It is for a save that is safe as soon as the pause ends (upload = 0).
    """
    segment = mean_gap * math.exp(restart / mean_gap) * math.expm1((interval + pause) / mean_gap)
    return segment / interval - 1


def simulate(work, interval, pause, upload, restart, mean_gap, rng, limit):
    """Minutes until the run is done, or None if it is not done within `limit`.

    Training stops for `pause` minutes at each save. The save counts only after
    another `upload` minutes, while training goes on. `upload` must be shorter than `interval`.
    """
    if upload >= interval:
        raise ValueError("the upload must finish before the next save starts")
    clock = safe = 0.0
    starting = 0.0                                   # restart time still to pay in this attempt
    while clock < limit:
        gap = rng.expovariate(1 / mean_gap)
        running = gap - starting                     # minutes this attempt can train and save
        left = work - safe
        saves = math.ceil(round(left / interval, 9))
        needed = left + saves * pause + upload
        if running >= needed:
            return clock + starting + needed
        finished = max(0, math.floor((running - upload) / (interval + pause)))
        safe += finished * interval
        clock += gap
        starting = restart
    return None


def quantile(values, share):
    """Nearest-rank quantile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=float, default=8e9)
    p.add_argument("--tokens", type=float, default=1e12)
    p.add_argument("--gpus", type=int, default=256)
    p.add_argument("--busy-share", type=float, default=0.4, help="share of the paper speed you reach")
    p.add_argument("--mean-gap", type=float, default=24, help="hours between failures of the whole job")
    p.add_argument("--pause", type=float, default=5, help="minutes training stops for one save")
    p.add_argument("--upload", type=float, default=0, help="more minutes until the save is safe")
    p.add_argument("--restart", type=float, default=15, help="minutes from a failure to the first new step")
    p.add_argument("--price", type=float, default=3.0, help="dollars per GPU-hour")
    p.add_argument("--runs", type=int, default=500)
    p.add_argument("--limit-days", type=float, default=60)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    work = compute_minutes(a.weights, a.tokens, a.gpus, a.busy_share)
    gap = a.mean_gap * 60
    best = best_interval(a.pause, gap)
    print(f"pure training: {work / 60:,.1f} hours, {work / 60 * a.gpus:,.0f} GPU-hours")
    print(f"work between saves by the rule: {best:,.0f} minutes\n")

    choices = {"best": best, "best / 4": best / 4, "best x 4": best * 4,
               "hourly": 60.0, "daily": 1440.0, "never": work}
    print(f"{'save':<10}{'minutes':>9}{'paper':>8}{'median':>8}{'10% to 90%':>16}"
          f"{'median $':>12}{'unfinished':>12}")
    for name, interval in choices.items():
        if a.upload >= interval:
            print(f"{name:<10}{interval:>9,.0f}   skipped: the upload takes longer than the interval")
            continue
        totals = []
        for run in range(a.runs):                    # the same failure times for every choice
            rng = random.Random(a.seed * 1_000_003 + run)
            total = simulate(work, interval, a.pause, a.upload, a.restart, gap, rng,
                             a.limit_days * 1440)
            totals.append(math.inf if total is None else total)
        low, middle, high = (quantile(totals, q) / work - 1 for q in (0.1, 0.5, 0.9))
        paper = (f"{paper_overhead(interval, a.pause, a.upload, a.restart, gap):.1%}"
                 if interval <= gap / 2 else "n/a")
        dollars = (1 + middle) * work / 60 * a.gpus * a.price
        print(f"{name:<10}{interval:>9,.0f}{paper:>8}{middle:>8.1%}{low:>8.1%}{high:>8.1%}"
              f"{dollars:>12,.0f}{sum(map(math.isinf, totals)) / a.runs:>12.0%}")


if __name__ == "__main__":
    main()
