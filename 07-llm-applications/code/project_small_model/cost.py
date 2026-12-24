"""Not run yet with measured values. The cost sum of lesson 7.40. The settings are examples: put in your own.

python code/project_small_model/cost.py        (no model needed)
"""

READ, WRITE, CACHED = 0.30, 1.20, 0.006     # dollars per million tokens, the DeepSeek V4.1 Flash row of lesson 7.18
LONG, REUSED, WRITTEN = 1200, 1100, 25      # tokens in the long prompt, the part that never changes, the answer
GPU_HOUR, PER_SECOND, BUSY = 0.80, 20, 0.25     # example: rent, requests a second when busy, share of time busy
LABEL_HOURS, LABEL_WAGE = 4.8, 25           # example: 288 messages at one minute each
TRAIN_HOURS, WORK_HOURS, WORK_WAGE = 1.5, 8, 60     # example: three runs of half an hour, one day of work


def api_cost(read, written, cached=0):
    """Dollars for one request."""
    return ((read - cached) * READ + cached * CACHED + written * WRITE) / 1e6


def own_cost(gpu_hour, per_second, busy):
    """Dollars for one request on a rented GPU."""
    return gpu_hour / (per_second * 3600 * busy)


def break_even(fixed, old, new):
    """Requests needed to pay back the fixed cost, or None if the new system is not cheaper."""
    return fixed / (old - new) if old > new else None


if __name__ == "__main__":
    fixed = LABEL_HOURS * LABEL_WAGE + TRAIN_HOURS * GPU_HOUR + WORK_HOURS * WORK_WAGE
    small = own_cost(GPU_HOUR, PER_SECOND, BUSY)
    print(f"fixed ${fixed:.2f}, small ${small * 1e6:.2f} per million")
    for name, cached in (("no cache", 0), ("prompt cached", REUSED)):
        large = api_cost(LONG, WRITTEN, cached)
        n = break_even(fixed, large, small)
        print(f"{name}: large ${large * 1e6:.2f} per million, break-even {f'{n:,.0f} requests' if n else 'never'}")
    print(f"requests a day that pay for a GPU left on: {24 * GPU_HOUR / api_cost(LONG, WRITTEN):,.0f}")
