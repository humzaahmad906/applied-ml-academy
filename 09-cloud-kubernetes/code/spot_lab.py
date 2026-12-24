"""Lab for lesson 9.9. Not run yet as a whole: only its functions were checked on toy inputs.

    python code/spot_lab.py

Simulates a job on a spot machine that is taken away at random moments,
and searches for the best time between checkpoints. All times are in minutes.
"""

import argparse
import math
import random
import statistics

INTERVALS = [5, 10, 15, 22, 30, 45, 60, 120, 240]


def fixed_total(work, interval, save, restart, stops):
    """The sum from the lesson: a known number of stops, half an interval lost each time."""
    return work + work / interval * save + stops * (restart + interval / 2)


def young_interval(save, mean_gap):
    """Young's rule for the time between checkpoints."""
    return math.sqrt(2 * save * mean_gap)


def expected_segment(segment, restart, mean_gap):
    """Average time to get one segment (work plus its save) done, stops being random."""
    return mean_gap * math.exp(restart / mean_gap) * (math.exp(segment / mean_gap) - 1)


def simulate(work, interval, save, restart, mean_gap, rng, limit=60 * 24 * 60):
    """Minutes until the job is done, or None if it is not done within `limit`.

    A stop can arrive at any moment, also during a save or a restart. It throws away
    everything since the last finished save.
    """
    clock = done = 0.0
    next_stop = rng.expovariate(1 / mean_gap)
    starting = 0.0                              # minutes of restart still to do
    while done < work:
        if clock > limit:
            return None
        piece = min(interval, work - done)
        end = clock + starting + piece + save
        if end <= next_stop:                    # the save finished in time
            clock, done, starting = end, done + piece, 0.0
        else:                                   # stopped: lose the piece, start again
            clock = next_stop
            next_stop = clock + rng.expovariate(1 / mean_gap)
            starting = restart
    return clock


def compare(args):
    """For each interval: hours on average, hours that 9 of 10 runs stay under, unfinished runs."""
    rows = []
    for interval in args.intervals:
        times = []
        for trial in range(args.trials):
            # The same seed gives each interval the same moments at which the machine is taken.
            rng = random.Random(args.seed * 1_000_003 + trial)
            times.append(simulate(args.work, interval, args.save, args.restart,
                                  args.mean_gap, rng))
        finished = sorted(t for t in times if t is not None)
        unfinished = len(times) - len(finished)
        if unfinished:                          # an average without them would flatter the interval
            rows.append((interval, None, None, unfinished))
        else:
            p90 = finished[math.ceil(0.9 * len(finished)) - 1]
            rows.append((interval, statistics.mean(finished) / 60, p90 / 60, 0))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=float, default=600, help="minutes of real work")
    parser.add_argument("--save", type=float, default=2, help="minutes per checkpoint")
    parser.add_argument("--restart", type=float, default=6, help="minutes to get going again")
    parser.add_argument("--mean-gap", type=float, default=120, help="average minutes between stops")
    parser.add_argument("--spot", type=float, default=1.20, help="example spot price per hour")
    parser.add_argument("--on-demand", type=float, default=4.00, help="example full price per hour")
    parser.add_argument("--intervals", type=float, nargs="+", default=INTERVALS)
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print(f"on demand, no stops: {args.work / 60:.1f} h, ${args.work / 60 * args.on_demand:.2f}")
    print(f"Young's rule: a checkpoint every {young_interval(args.save, args.mean_gap):.0f} min")
    print("interval   mean h    p90 h   mean cost   unfinished")
    for interval, mean, p90, unfinished in compare(args):
        if mean is None:
            print(f"{interval:>8.0f}        -        -           -   {unfinished:>10}")
        else:
            print(f"{interval:>8.0f} {mean:>8.1f} {p90:>8.1f} {mean * args.spot:>11.2f} {0:>12}")


if __name__ == "__main__":
    main()
