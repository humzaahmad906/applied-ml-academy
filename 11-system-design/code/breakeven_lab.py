"""Lab for lesson 11.21. Tried once to see that it works, and its functions were checked on the hand sums.
The lesson quotes no result of the simulation. Every input below is an example, so the output is too.

    python code/breakeven_lab.py        plain Python, no packages, no model, no network

Prices and usage are example values from the lesson. Put in your own.
"""
import math
import random

HOURS = 730                       # an average month
GPU_HOUR = 5.49                   # one H100, https://www.together.ai/pricing, read on 23 December 2026
API_PRICE = 0.004                 # dollars per request, an example value
PEOPLE = 20_000                   # dollars a month to look after the machines, an example value
PER_MACHINE = 4_000_000           # requests a month one machine carries, peak already counted, an example

PRICE = 10.0                      # dollars per customer and month
# (low, middle, high) for each input that we do not know well. All are example values.
GUESSES = {
    "fixed": (1.5, 2.0, 3.0),                  # payment and support, dollars per customer
    "per_request": (0.012, 0.02, 0.035),       # dollars
    "light_requests": (60, 100, 150),          # requests a month
    "heavy_requests": (1000, 2000, 4000),
    "heavy_share": (0.05, 0.10, 0.20),
}


# ---------- 1. Payback. Other lessons import these two ----------
def cumulative(one_time, monthly):
    """Total spent by the end of each month, with `one_time` paid at the start."""
    totals, spent = [], one_time
    for cost in monthly:
        spent += cost
        totals.append(spent)
    return totals


def payback_month(new, old):
    """First month, counted from 1, after which `new` stays at or below `old` to the end. None if never."""
    if len(new) != len(old):
        raise ValueError("both lists must cover the same months")
    month = None
    for i in range(len(new) - 1, -1, -1):              # walk back from the end
        if new[i] > old[i] and not math.isclose(new[i], old[i]):
            break
        month = i + 1
    return month


# ---------- 2. One customer ----------
def margin(price, fixed, per_request, requests):
    """Dollars left from one customer in one month."""
    return price - fixed - per_request * requests


def plan_margin(price, fixed, per_request, light_requests, heavy_requests, heavy_share):
    """Dollars left from the average customer, when a share of them are heavy users."""
    average = (1 - heavy_share) * light_requests + heavy_share * heavy_requests
    return margin(price, fixed, per_request, average)


# ---------- 3. Costs that rise in steps ----------
def own_monthly(requests, per_machine=PER_MACHINE, machine=GPU_HOUR * HOURS, people=PEOPLE, spare=1):
    """Your own machines for a month: enough to carry the requests, plus spares, plus people."""
    return people + machine * (math.ceil(requests / per_machine) + spare)


def crossover(api_price, limit=60_000_000, step=10_000, **own):
    """Smallest volume from which your own machines stay cheaper, up to `limit`. None if there is none."""
    volumes = range(step, limit + 1, step)
    mine = [own_monthly(v, **own) for v in volumes]
    month = payback_month(mine, [api_price * v for v in volumes])      # same question, volumes for months
    return None if month is None else month * step


def moving(start, growth, months=24, one_time=50_000, overlap=2, api_price=API_PRICE):
    """Total spent with your own machines and with the API, while the volume grows by `growth` a month."""
    volumes = [start + growth * m for m in range(months)]
    api = [api_price * v for v in volumes]
    own = [own_monthly(v) + (api[m] if m < overlap else 0) for m, v in enumerate(volumes)]
    return cumulative(one_time, own), cumulative(0, api)


# ---------- 4. The chance that the plan loses money ----------
def draw(rng, fixed_inputs=()):
    """One possible world: each guess drawn between its low and high value, most often near the middle."""
    return {name: middle if name in fixed_inputs else rng.triangular(low, high, middle)
            for name, (low, middle, high) in GUESSES.items()}


def simulate(customers, runs=4000, seed=0, fixed_inputs=()):
    """Dollars left per customer in each run. `fixed_inputs` keep their middle value."""
    rng = random.Random(seed)
    results = []
    for _ in range(runs):
        world = draw(rng, fixed_inputs)
        heavy = sum(rng.random() < world["heavy_share"] for _ in range(customers))
        world["heavy_share"] = heavy / customers       # the share we happen to get
        results.append(plan_margin(PRICE, **world))
    return results


def chance_of_loss(results):
    return sum(r < 0 for r in results) / len(results)


def main():
    middle = {name: values[1] for name, values in GUESSES.items()}
    print(f"middle guesses: {plan_margin(PRICE, **middle):.2f} dollars left per customer")
    print("\nOne input at a time, at its low and its high value")
    for name, (low, _, high) in GUESSES.items():
        ends = [plan_margin(PRICE, **{**middle, name: value}) for value in (low, high)]
        print(f"  {name:<16} {ends[0]:7.2f} {ends[1]:7.2f}")

    print("\nAll inputs uncertain")
    for customers in (50, 500):
        results = sorted(simulate(customers))
        p5, p50, p95 = (results[int(q * len(results))] for q in (0.05, 0.50, 0.95))
        print(f"  {customers} customers: 5% {p5:.2f}   middle {p50:.2f}   95% {p95:.2f}   "
              f"chance of a loss {chance_of_loss(results):.0%}")
    print("\nChance of a loss with 500 customers, if one input were known to have its middle value")
    for name in GUESSES:
        print(f"  {name:<16} {chance_of_loss(simulate(500, fixed_inputs=(name,))):.0%}")

    print("\nOwn machines become cheaper for good at this many requests a month")
    for price in (0.005, API_PRICE, 0.003, 0.002):
        print(f"  API at {price}: {crossover(price)}")
    print("\nMonth in which the move has paid for itself, over 24 months")
    for start, growth in ((6e6, 0), (6e6, 250_000), (6e6, 500_000), (12e6, 0)):
        print(f"  start {start:,.0f}, growth {growth:,} a month: {payback_month(*moving(start, growth))}")


if __name__ == "__main__":
    main()
