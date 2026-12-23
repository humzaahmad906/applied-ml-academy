"""Sums on paper: this script has not been run in full yet; only small checks of its functions were made.

Lesson 11.2. It turns a guess about users into requests a second, machines,
storage and money, and then shows which guess matters most.

All inputs in RANGES are example values, not measurements. Replace them.
Other lessons import peak_rate, machines and monthly_cost from this file.
Only the standard library is needed.
"""

import math
import random

SECONDS_PER_DAY = 86_400
HOURS_PER_MONTH = 730
SEED = 0

# name: (low, middle, high)
RANGES = {
    "users": (1e6, 2e6, 4e6),
    "requests_per_user": (10, 20, 30),
    "peak_factor": (2, 3, 5),
    "per_machine": (100, 200, 300),
    "dollars_per_hour": (0.80, 1.00, 1.20),
}


def peak_rate(per_day: float, peak_factor: float) -> float:
    """Requests a second at the busiest time."""
    return per_day / SECONDS_PER_DAY * peak_factor


def machines(peak: float, per_machine: float, target_busy: float = 0.6, spare: int = 1) -> int:
    """Machines needed for `peak` requests a second, rounded up, plus the spare."""
    if per_machine <= 0 or not 0 < target_busy <= 1:
        raise ValueError("per_machine must be above 0 and target_busy between 0 and 1")
    needed = peak / (per_machine * target_busy)
    # round() first: 176.4 million a day, factor 3, 350 at 70% gives 25.000000000000004, not 25.
    return math.ceil(round(needed, 9)) + spare


def monthly_cost(count: int, dollars_per_hour: float) -> float:
    """Dollars for `count` machines that run all month."""
    return count * dollars_per_hour * HOURS_PER_MONTH


def stored_bytes(per_day: float, bytes_each: float, days: float, copies: int = 3) -> float:
    """Bytes on disk once `days` days are kept, counting every copy."""
    return per_day * bytes_each * days * copies


def plan_cost(inputs: dict[str, float]) -> float:
    """Monthly machine cost for one full set of inputs."""
    peak = peak_rate(inputs["users"] * inputs["requests_per_user"], inputs["peak_factor"])
    return monthly_cost(machines(peak, inputs["per_machine"]), inputs["dollars_per_hour"])


def swings(ranges: dict[str, tuple[float, float, float]]) -> list[tuple[str, float, float]]:
    """Move one input at a time. Return (name, lowest cost, highest cost), widest first."""
    middle = {name: values[1] for name, values in ranges.items()}
    rows = []
    for name, (low, _, high) in ranges.items():
        costs = [plan_cost({**middle, name: value}) for value in (low, high)]
        rows.append((name, min(costs), max(costs)))
    return sorted(rows, key=lambda row: row[1] - row[2])


def sampled_costs(ranges: dict[str, tuple[float, float, float]], draws: int, seed: int) -> list[float]:
    """Draw every input at random between its low and high, and sort the costs."""
    rng = random.Random(seed)
    costs = []
    for _ in range(draws):
        inputs = {name: rng.triangular(low, high, middle)
                  for name, (low, middle, high) in ranges.items()}
        costs.append(plan_cost(inputs))
    return sorted(costs)


def main() -> None:
    middle = {name: values[1] for name, values in RANGES.items()}
    per_day = middle["users"] * middle["requests_per_user"]
    peak = peak_rate(per_day, middle["peak_factor"])
    count = machines(peak, middle["per_machine"])
    print(f"requests a day      {per_day:,.0f}")
    print(f"requests a second   {peak_rate(per_day, 1):,.0f} on average, {peak:,.0f} at peak")
    print(f"machines            {count}")
    print(f"dollars a month     {plan_cost(middle):,.0f}")
    print(f"logs after a year   {stored_bytes(per_day, 2_000, 365) / 1e12:,.1f} TB in three copies")

    print("\none input moved, the others in the middle: dollars a month")
    for name, low, high in swings(RANGES):
        print(f"{name:<20}{low:>10,.0f} to {high:>10,.0f}")

    costs = sampled_costs(RANGES, draws=10_000, seed=SEED)
    print("\nall inputs drawn at random: dollars a month")
    for share in (0.1, 0.5, 0.9):
        print(f"{share:.0%} of draws cost at most {costs[int(share * len(costs)) - 1]:>10,.0f}")


if __name__ == "__main__":
    main()
