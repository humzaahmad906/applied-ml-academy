"""The sums of lesson 11.12, product search: sums only. The sums were checked against the lesson, no load test was run.

It works out memory, machines and money for three designs, then moves one guess
at a time. No search engine and no model is used here.

Every value in EXAMPLE and RANGES is an example, not a measurement. Replace them
with the results of your own load tests. Needs sums_lab.py from lesson 11.4.
"""

import math

from sums_lab import HOURS_PER_MONTH, machines, monthly_cost

EXAMPLE = {
    "products": 20e6,
    "numbers": 384,             # numbers in one product vector
    "searches": 5_000,          # a second, at peak
    "peak_factor": 3,           # peak divided by average
    "stored": 0.60,             # share of searches answered from stored results
    "shortlist": 50,            # products the large model reads for one search
    "sent": 0.30,               # share of the other searches that design C sends on
    "pairs_per_gpu": 5_000,     # query-product pairs a second
    "keyword_rate": 250,        # searches a second for one keyword machine
    "vector_rate": 500,         # searches a second for one vector machine
    "small_list": 200,          # products the small ranking model scores
    "small_rate": 100_000,      # products a second for one ranking machine
    "cpu_price": 1.0,           # dollars an hour
    "gpu_price": 2.0,
    "margin": 5.0,              # dollars earned on one order
}

RANGES = {
    "stored": (0.40, 0.70),
    "shortlist": (20, 100),
    "pairs_per_gpu": (2_500, 10_000),
    "sent": (0.10, 0.50),
    "gpu_price": (1.0, 4.0),
}


def vector_gb(count: float, numbers: int, bytes_each: float) -> float:
    return count * numbers * bytes_each / 1e9


def link_gb(count: float, links: int = 16) -> float:
    """HNSW links: 2 x M on the lowest level, 4 bytes each (lesson 7.12)."""
    return count * 2 * links * 4 / 1e9


def plan(design: str, values: dict[str, float]) -> dict[str, float]:
    """Machines and monthly dollars. Designs: A small ranker, B rerank all, C rerank some."""
    if design not in ("A", "B", "C"):
        raise ValueError("design must be A, B or C")
    v = values
    fresh = v["searches"] * (1 - v["stored"])            # searches that need real work
    large = {"A": 0.0, "B": fresh, "C": fresh * v["sent"]}[design]

    cpus = machines(fresh, v["keyword_rate"])
    if design != "B":
        cpus += machines(fresh * v["small_list"], v["small_rate"])
    gpus = 0
    if large:
        cpus += machines(large, v["vector_rate"])
        gpus = machines(large * v["shortlist"], v["pairs_per_gpu"])
    dollars = monthly_cost(cpus, v["cpu_price"]) + monthly_cost(gpus, v["gpu_price"])
    return {"cpus": cpus, "gpus": gpus, "dollars": dollars}


def searches_per_extra_order(extra_dollars: float, values: dict[str, float]) -> float:
    """One more order in this many searches pays for the extra machines."""
    monthly = values["searches"] / values["peak_factor"] * HOURS_PER_MONTH * 3600
    return monthly / (extra_dollars / values["margin"])


def longest_shortlist(gpus: int, fresh: float, pairs_per_gpu: float, busy: float = 0.6) -> int:
    """Products per search that the GPUs can carry at the chosen level of use."""
    return math.floor(round(gpus * pairs_per_gpu * busy / fresh, 9))


def main() -> None:
    v = EXAMPLE
    print("memory in GB")
    for name, size in (("4 bytes a number", 4), ("1 byte a number", 1)):
        print(f"  {name:<18}{vector_gb(v['products'], v['numbers'], size):6.1f}")
    print(f"  {'links':<18}{link_gb(v['products']):6.1f}")

    base = plan("A", v)
    print("\ndesign  cpus  gpus  dollars a month  searches per extra order")
    for design in "ABC":
        row = plan(design, v)
        extra = row["dollars"] - base["dollars"]
        needed = f"{searches_per_extra_order(extra, v):,.0f}" if extra > 0 else "-"
        print(f"{design:<8}{row['cpus']:4}{row['gpus']:6}{row['dollars']:17,.0f}{needed:>26}")

    print("\none guess moved, the others as above: dollars a month")
    for name, ends in RANGES.items():
        for design in "BC":
            costs = [plan(design, {**v, name: end})["dollars"] for end in ends]
            print(f"  {name:<14}{design}  {min(costs):>9,.0f} to {max(costs):>9,.0f}")

    gpus = plan("B", v)["gpus"]
    print("\nstored results lost, design B, same GPUs")
    print(f"  longest shortlist at 60% use: {longest_shortlist(gpus, v['searches'], v['pairs_per_gpu'])}")


if __name__ == "__main__":
    main()
