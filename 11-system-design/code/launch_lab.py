"""Not run in full for the lesson. Sums and small experiments for owning a design (lesson 11.9).

python code/launch_lab.py           # everything, plain Python, no packages

Only toy checks were made: the hand sums of the lesson, and the experiments with few draws.
All loads, prices and "measured" values are invented examples. Put in your own.
"""
import math
import random

from queue_lab import percentile
from sums_lab import machines, monthly_cost, peak_rate, swings

SEEDS = range(5)
FAST, SLOW, SLOW_SHARE = 10, 100, 0.10             # milliseconds, and how often a part is slow

# The numbers of the lesson. Leave these three as they are, because the check of the hand sums uses them.
# The register of guesses: (low, middle, high). The names are the inputs of sums_lab.
LESSON_GUESSES = {
    "users": (1.5e6, 2e6, 3e6),
    "requests_per_user": (22, 24, 30),
    "peak_factor": (2, 3, 5),
    "per_machine": (180, 200, 220),
    "dollars_per_hour": (1.00, 1.00, 1.00),        # known from the bill
}
LESSON_PLANNED = {"users": 2e6, "requests_per_user": 24, "peak_factor": 3, "per_machine": 200, "dollars_per_hour": 1.0}
LESSON_MEASURED = {**LESSON_PLANNED, "requests_per_user": 34, "peak_factor": 2.4}

# Change these. The experiments use them.
GUESSES = {**LESSON_GUESSES}
PLANNED = {**LESSON_PLANNED}
MEASURED = {**LESSON_MEASURED}


# ---------- 1. The promise ----------
def bad_allowed(total: float, promise: float) -> int:
    """How many of `total` may fail if a share `promise` must work."""
    return math.floor(round(total * (1 - promise), 6))


def stage_can_tell(people: int, saves_each: float, promise: float) -> int:
    """Bad saves that the promise allows on one day in a launch stage. At 0 or 1, the stage cannot test it."""
    return bad_allowed(people * saves_each, promise)


# ---------- 2. Time shared between two parts ----------
def slowest(values: list[float], share: float) -> float:
    """The time that `share` of the values (0.95: 95 of 100) do not exceed."""
    return percentile(values, share * 100)


def two_parts(runs: int, together: float, seed: int, slow_share: float = SLOW_SHARE) -> dict[str, float]:
    """Two parts in a row, each slow in `slow_share` of the runs.

    `together`: the chance that one common cause sets the speed of both. 0: independent. 1: always alike.
    """
    rng = random.Random(seed)
    first, second = [], []
    for _ in range(runs):
        a_slow = rng.random() < slow_share
        b_slow = a_slow if rng.random() < together else rng.random() < slow_share
        first.append(SLOW if a_slow else FAST)
        second.append(SLOW if b_slow else FAST)
    parts = slowest(first, 0.95), slowest(second, 0.95)
    return {"first": parts[0], "second": parts[1], "sum of the two": sum(parts),
            "whole": slowest([a + b for a, b in zip(first, second)], 0.95)}


# ---------- 3. Two devices that were offline ----------
def merge_last_list(lists: list[list[str]]) -> list[str]:
    """Each device sends its whole list. The last one to arrive wins."""
    return list(lists[-1])


def merge_events(start: list[str], events: list[tuple[str, str]]) -> list[str]:
    """Each device sends what happened, as ("add", article) or ("remove", article), in the order received."""
    merged = dict.fromkeys(start)                  # a dict keeps the order and holds each article once
    for what, article in events:
        if what == "add":
            merged[article] = None
        elif what == "remove":
            merged.pop(article, None)
        else:
            raise ValueError(f"unknown event: {what}")
    return list(merged)


def lost_articles(rounds: int, seed: int) -> tuple[int, int]:
    """Random offline edits on two devices. Count articles that vanish although nobody removed them.

    Returns (lost with whole lists, lost with events).
    """
    rng = random.Random(seed)
    lost = [0, 0]
    for _ in range(rounds):
        start = [f"old{i}" for i in range(4)]
        lists, events = [], []
        for device in ("phone", "tablet"):
            own = list(start)
            for step in range(rng.randint(0, 3)):
                if own and rng.random() < 0.5:
                    event = ("remove", rng.choice(own))
                else:
                    event = ("add", f"{device}{step}")
                own = merge_events(own, [event])
                events.append(event)
            lists.append(own)
        removed = {article for what, article in events if what == "remove"}
        wanted = {*start, *(article for what, article in events if what == "add")} - removed
        for i, merged in enumerate((merge_last_list(lists), merge_events(start, events))):
            lost[i] += len(wanted - set(merged))
    return lost[0], lost[1]


# ---------- 4. Four weeks later ----------
def plan(inputs: dict[str, float]) -> tuple[float, int, float]:
    """Peak in requests a second, machines, dollars a month."""
    peak = peak_rate(inputs["users"] * inputs["requests_per_user"], inputs["peak_factor"])
    count = machines(peak, inputs["per_machine"])
    return peak, count, monthly_cost(count, inputs["dollars_per_hour"])


def compare_guesses(planned: dict[str, float], measured: dict[str, float]) -> dict[str, tuple[float, int, float]]:
    """The plan, the measured world, and the plan with one guess at a time replaced by its measured value."""
    rows = {"as planned": plan(planned), "as measured": plan(measured)}
    for name, value in measured.items():
        if value != planned[name]:
            rows[f"only {name}"] = plan({**planned, name: value})
    return rows


# ---------- 5. The hand sums of the lesson ----------
def check_hand_sums() -> None:
    peak, count, dollars = plan(LESSON_PLANNED)
    assert (round(peak), count, dollars) == (1667, 15, 10_950)
    peak, count, dollars = plan(LESSON_MEASURED)
    assert (round(peak), count, dollars) == (1889, 17, 12_410)
    alone = compare_guesses(LESSON_PLANNED, LESSON_MEASURED)
    assert alone["only requests_per_user"][1:] == (21, 15_330)
    assert alone["only peak_factor"][1:] == (13, 9_490)
    assert bad_allowed(56e6, 0.995) == 280_000 and bad_allowed(14e6, 0.999) == 14_000
    assert [stage_can_tell(n, 1, 0.995) for n in (200, 20_000, 200_000, 2_000_000)] == [1, 100, 1_000, 10_000]
    hundred = [20] * 81 + [110] * 18 + [200]
    assert slowest(hundred, 0.95) == 110 and sum(hundred) / 100 == 38
    assert merge_last_list([["A", "B", "C"], ["B", "D"]]) == ["B", "D"]
    assert merge_events(["A", "B"], [("add", "C"), ("remove", "A"), ("add", "D")]) == ["B", "C", "D"]
    assert merge_events(["A"], [("remove", "A"), ("add", "B")]) == ["B"]
    bills = {name: (low, high) for name, low, high in swings(LESSON_GUESSES)}
    assert list(bills)[:4] == ["peak_factor", "users", "requests_per_user", "per_machine"]
    assert bills["peak_factor"] == (8_030, 18_250) and bills["users"] == (8_760, 16_060)
    assert bills["requests_per_user"] == (10_220, 13_870) and bills["per_machine"] == (10_220, 12_410)


def main() -> None:
    check_hand_sums()
    print("The hand sums of the lesson hold.\n\n1. The register, widest swing first: dollars a month")
    for name, low, high in swings(GUESSES):
        print(f"{name:<20}{low:>10,.0f} to {high:>10,.0f}")

    print("\n2. Two parts, 95 of 100 runs are at most this fast (ms). Lowest and highest of five seeds")
    for slow_share in (SLOW_SHARE, 0.04):
        for together in (0, 0.2, 0.4, 0.5, 0.8, 1):
            runs = [two_parts(100_000, together, seed, slow_share) for seed in SEEDS]
            cells = [f"{key} {min(r[key] for r in runs)}-{max(r[key] for r in runs)}" for key in runs[0]]
            print(f"slow {slow_share:.0%}, together {together:<4}" + "   ".join(cells))

    print("\n3. Articles lost in 10,000 random offline meetings (whole lists, events)")
    for seed in SEEDS:
        print(f"seed {seed}: {lost_articles(10_000, seed)}")

    print("\n4. Four weeks later: peak, machines, dollars a month")
    for name, (peak, count, dollars) in compare_guesses(PLANNED, MEASURED).items():
        print(f"{name:<26}{peak:>8,.0f}{count:>5}{dollars:>10,.0f}")


if __name__ == "__main__":
    main()
