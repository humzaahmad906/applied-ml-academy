"""Lab for lesson 9.28. Not run yet as a whole: only its functions were checked on toy inputs.

    python code/cost_lab.py                          the worked examples from the lesson
    python code/cost_lab.py --template design.json   write an empty price form for three clouds
    python code/cost_lab.py design.json              cost and sensitivity for a filled form

Every price is an input. The examples use the invented prices of the lesson.
The script never contacts a cloud.
"""

import argparse
import json
import statistics
from pathlib import Path

HOURS_PER_MONTH = 730          # 365 days x 24 hours / 12 months


def monthly_cost(items):
    """Cost per name, plus "total". Each item has name, unit_price and units."""
    costs = {}
    for item in items:
        name = item["name"]
        if name == "total" or name in costs:
            raise ValueError(f"every item needs its own name, and not 'total': {name!r}")
        costs[name] = item["unit_price"] * item["units"]
    costs["total"] = sum(costs.values())
    return costs


def break_even_requests(hourly, per_request, hours=730):
    """Requests in `hours` at which a machine costs the same as paying per request."""
    if per_request <= 0:
        raise ValueError("per_request must be above zero")
    return hourly * hours / per_request


def needed_utilisation(hourly, per_request, requests_per_second):
    """Share of a machine's full speed it must reach, on average, to match a price per request."""
    return hourly / (requests_per_second * 3600 * per_request)


def sensitivity(items, factor=2.0):
    """How much the total grows if one line's units are multiplied by `factor`.

    Returns (name, extra cost, extra as a share of the total), largest first.
    """
    costs = monthly_cost(items)
    total = costs.pop("total")
    rows = [(name, cost * (factor - 1), cost * (factor - 1) / total if total else 0.0)
            for name, cost in costs.items()]
    return sorted(rows, key=lambda row: -abs(row[1]))


def commitment_cost(usage, committed, on_demand, discount):
    """Cost of a list of hourly machine counts, when `committed` machines are paid always."""
    cost = 0.0
    for machines in usage:
        cost += committed * on_demand * (1 - discount)
        cost += max(0, machines - committed) * on_demand
    return cost


def best_commitment(usage, on_demand, discount):
    """The number of committed machines with the lowest cost, and that cost."""
    choices = range(max(usage) + 1)
    best = min(choices, key=lambda c: commitment_cost(usage, c, on_demand, discount))
    return best, commitment_cost(usage, best, on_demand, discount)


def anomalies(daily, window=7, ratio=1.5, floor=5.0):
    """Days that cost over `ratio` times the median of the days before, and `floor` more.

    Returns a list of (day index, cost, median of the window before it).
    """
    found = []
    for day in range(window, len(daily)):
        usual = statistics.median(daily[day - window:day])
        if daily[day] > ratio * usual and daily[day] - usual > floor:
            found.append((day, daily[day], usual))
    return found


# One small design. The units are ours. The prices must come from the reader.
DESIGN = {
    "machine, hours": 730,
    "disk, GB-months": 100,
    "public address, hours": 730,
    "NAT, hours": 730,
    "NAT, GB processed": 300,
    "object storage, GB-months": 500,
    "traffic to the internet, GB": 200,
    "logs taken in, GB": 50,
}


def write_template(path):
    """Write the form with empty prices. Refuse to replace a filled one."""
    form = {cloud: [{"name": name, "units": units, "unit_price": None, "source": "", "date": ""}
                    for name, units in DESIGN.items()]
            for cloud in ("aws", "azure", "google")}
    with open(path, "x") as f:
        json.dump(form, f, indent=2)


def report(form):
    for cloud, items in form.items():
        missing = [item["name"] for item in items if item["unit_price"] is None]
        if missing:
            print(f"{cloud}: skipped, no price for {', '.join(missing)}")
            continue
        costs = monthly_cost(items)
        print(f"{cloud}: total {costs['total']:.2f} a month")
        for name, extra, share in sensitivity(items):
            print(f"  {name:<30} {costs[name]:>10.2f}   doubling it adds {share:.0%}")


def examples():
    print("machine for a month:", monthly_cost(
        [{"name": "vm", "unit_price": 1.2, "units": HOURS_PER_MONTH}]))
    print("break-even requests:", break_even_requests(1.2, 0.0004))
    print("needed utilisation:", needed_utilisation(1.2, 0.0004, 2))
    day = [2] * 16 + [10] * 8
    for committed in (0, 2, 5, 10):
        print(f"commit to {committed}:", commitment_cost(day, committed, 1.0, 0.4))
    print("best commitment:", best_commitment(day, 1.0, 0.4))
    daily = [20, 21, 19, 20, 22, 20, 21, 20, 49, 49]
    print("unusual days:", anomalies(daily))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("form", nargs="?", help="a filled price form")
    parser.add_argument("--template", help="write an empty price form to this path")
    args = parser.parse_args()
    if args.template:
        write_template(args.template)
    elif args.form:
        report(json.loads(Path(args.form).read_text()))
    else:
        examples()


if __name__ == "__main__":
    main()
