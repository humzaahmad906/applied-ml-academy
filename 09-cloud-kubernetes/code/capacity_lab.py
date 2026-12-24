"""Lab for lesson 9.29. Checked on the example of the lesson only: no cluster, no cloud, no load test.

    python code/capacity_lab.py                          check the sums, print the page
    python code/capacity_lab.py --nodes 5                the same page with another number of nodes
    python code/capacity_lab.py --growth 0.03 --lead 3   other guesses for growth and order time

Every number in EXAMPLE is invented. Write your own numbers into MINE.
Plain Python, no packages.
"""

import argparse
import math

HOURS_PER_MONTH = 730          # 365 days x 24 hours / 12 months

EXAMPLE = {
    "peak": 120,               # requests a second in the busiest hour, today
    "cores_per_pod": 0.5,
    "busy": 0.6,               # share of its cores that a pod should use
    "seconds": 0.05,           # processor time for one request
    "cores_free": 3.5,         # what a node has left for pods
    "node_price": 0.10,        # dollars an hour
    "zones": 3,
    "cores_per_node": 4,       # what the quota counts
    "memory_pods": 10,         # pods that fit into the memory of one node
    "gpu_rate": 15,            # requests a second that one GPU answers
    "gpu_share": 0.10,         # share of the requests that need a GPU
    "gpu_nodes": 3,            # one GPU in each
    "max_nodes": 8,            # upper limit of the node autoscaler
    "quota_cores": 32,
    "addresses": 59,           # usable in the subnet that all nodes share
    "connections": 100,        # that the database accepts from this service
    "connections_per_pod": 5,
}
MINE = {}                      # your numbers; they replace the example, such as {"peak": 80}


def round_up(value):
    """ceil, without the tiny errors of decimal numbers (3.0000000000000004 is 3)."""
    return math.ceil(round(value, 9))


def round_down(value):
    return math.floor(round(value, 9))


def pod_rate(cores, target, seconds):
    """Requests a second for one pod that uses `target` of its cores."""
    return cores * target / seconds


def pods_per_node(cores_free, cores_per_pod):
    return round_down(cores_free / cores_per_pod)


def spread(nodes, zones):
    """Nodes in each zone, as even as possible: spread(5, 3) is [2, 2, 1]."""
    return [nodes // zones + (zone < nodes % zones) for zone in range(zones)]


def left_after_zone(nodes, zones):
    """Nodes that are left when the fullest zone fails."""
    return nodes - max(spread(nodes, zones))


def nodes_needed(pods, per_node, zones, lose_zone=True):
    """Smallest number of nodes with room for `pods`, also after the loss of a zone if asked."""
    if lose_zone and zones < 2:
        raise ValueError("with one zone nothing is left after its loss")
    nodes = 0
    while (left_after_zone(nodes, zones) if lose_zone else nodes) * per_node < pods:
        nodes += 1
    return nodes


def months_until(limit, now, growth):
    """Months until `now` reaches `limit`, if it grows by the share `growth` each month."""
    if now >= limit:
        return 0.0
    if growth <= 0:
        return math.inf
    return math.log(limit / now) / math.log(1 + growth)


def order_in(months, lead):
    """Months from today to the last day for the order. Below zero: it is late."""
    return months - lead


def first_limit(limits):
    """limits: name -> requests a second. Return the smallest as (name, rate)."""
    return min(limits.items(), key=lambda item: item[1])


def budget(target, rate, days):
    """Requests that may fail in `days`, for a promise such as 0.999."""
    return round((1 - target) * rate * days * 86_400, 6)


def spent(events, budget):
    """events: name -> failed requests. Return the share of the budget for each, plus "total"."""
    if "total" in events:
        raise ValueError("no event may be called 'total'")
    shares = {name: failed / budget for name, failed in events.items()}
    shares["total"] = sum(shares.values())
    return shares


def limits(plan, nodes, lose_zone=True):
    """Every limit of the plan as requests a second, with all zones or after the loss of one."""
    def left(count):
        return left_after_zone(count, plan["zones"]) if lose_zone else count

    rate = pod_rate(plan["cores_per_pod"], plan["busy"], plan["seconds"])
    per_node = pods_per_node(plan["cores_free"], plan["cores_per_pod"])
    pods = {
        "processor": left(nodes) * per_node,
        "memory": left(nodes) * plan["memory_pods"],
        "autoscaler, most nodes": left(plan["max_nodes"]) * per_node,
        "quota of the account": left(plan["quota_cores"] // plan["cores_per_node"]) * per_node,
        "addresses": left(plan["addresses"] // (1 + per_node)) * per_node,
        "database connections": plan["connections"] // plan["connections_per_pod"],
    }
    found = {name: round(count * rate, 6) for name, count in pods.items()}
    found["GPUs"] = round(left(plan["gpu_nodes"]) * plan["gpu_rate"] / plan["gpu_share"], 6)
    return found


def when(months):
    if math.isinf(months):
        return "never at this growth"
    return "reached" if months <= 0 else f"in {months:.1f} months"


def page(plan, nodes, growth, lead):
    """The one-page plan as lines of text."""
    peak, zones = plan["peak"], plan["zones"]
    rate = pod_rate(plan["cores_per_pod"], plan["busy"], plan["seconds"])
    per_node = pods_per_node(plan["cores_free"], plan["cores_per_pod"])
    pods = round_up(peak / rate)
    needed = nodes_needed(pods, per_node, zones)
    found = limits(plan, nodes)
    lines = [
        f"Peak today       {peak:g} requests a second",
        f"One pod          {rate:.1f} requests a second, {per_node} pods on a node",
        f"Needed           {pods} pods; {needed} nodes on {zones} zones to survive the loss of one",
        f"Planned          {nodes} nodes, {' + '.join(map(str, spread(nodes, zones)))}, "
        f"${nodes * plan['node_price'] * HOURS_PER_MONTH:.2f} a month",
        "",
        f"Limits with one zone gone, growth {growth:.0%} a month",
    ]
    for name, limit in sorted(found.items(), key=lambda item: item[1]):
        lines.append(f"  {name:24}{limit:7.0f}   {when(months_until(limit, peak, growth))}")
    name, limit = first_limit(found)
    lines += [f"First limit      {name}, {limit:.0f} requests a second", ""]
    lines.append(f"Processor: when to order, if an order takes {lead:g} months")
    for guess in sorted({0.03, growth, 0.10}):
        months = months_until(found["processor"], peak, guess)
        decide = order_in(months, lead)
        if math.isinf(months):
            advice = "no order needed"
        elif decide < 0:
            advice = f"late by {-decide:.1f} months"
        else:
            advice = f"decide by month {decide:.1f}"
        lines.append(f"  growth {guess:4.0%}   full: {when(months)}, {advice}")
    lines += ["", "Owner of the order: ________   Next look: ________"]
    return "\n".join(lines)


def check():
    """The hand sums of the lesson."""
    assert math.isclose(pod_rate(0.5, 0.6, 0.05), 6)
    assert math.isclose(pod_rate(1, 0.5, 0.04), 12.5)
    assert pods_per_node(3.5, 0.5) == 7
    assert spread(5, 3) == [2, 2, 1]
    assert [left_after_zone(nodes, 3) * 7 * 6 for nodes in (3, 4, 5, 6)] == [84, 84, 126, 168]
    assert nodes_needed(20, 7, 3, lose_zone=False) == 3
    assert nodes_needed(20, 7, 3) == 5
    assert nodes_needed(20, 7, 2) == 6
    assert round(months_until(168, 120, 0.06), 1) == 5.8
    assert round(months_until(126, 120, 0.06), 1) == 0.8
    assert round(order_in(months_until(168, 120, 0.03), 2), 1) == 9.4
    assert round(order_in(months_until(168, 120, 0.10), 2), 1) == 1.5
    assert nodes_needed(round_up(120 * 1.06 ** 12 / 6), 7, 3) == 9
    assert limits(EXAMPLE, 6, lose_zone=False) == {
        "processor": 252, "memory": 360, "autoscaler, most nodes": 336, "quota of the account": 336,
        "addresses": 294, "database connections": 120, "GPUs": 450}
    assert limits(EXAMPLE, 6) == {
        "processor": 168, "memory": 240, "autoscaler, most nodes": 210, "quota of the account": 210,
        "addresses": 168, "database connections": 120, "GPUs": 300}
    assert first_limit(limits(EXAMPLE, 6)) == ("database connections", 120)
    allowed = budget(0.999, 50, 30)
    assert allowed == 129_600 == budget(0.995, 10, 30)
    shares = spent({"outage": 50 * 20 * 60, "releases": 12 * 300}, allowed)
    assert [round(100 * share, 1) for share in shares.values()] == [46.3, 2.8, 49.1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=6)
    parser.add_argument("--growth", type=float, default=0.06, help="share per month, 0.06 is 6%%")
    parser.add_argument("--lead", type=float, default=2, help="months from the decision to the machines")
    args = parser.parse_args()
    if MINE.keys() - EXAMPLE.keys():
        parser.error(f"unknown names in MINE: {sorted(MINE.keys() - EXAMPLE.keys())}")
    if args.nodes < 1 or args.growth < 0 or args.lead < 0:
        parser.error("--nodes must be at least 1, --growth and --lead not below 0")
    check()
    print("The sums of the lesson hold.\n")
    print(page(EXAMPLE | MINE, args.nodes, args.growth, args.lead))


if __name__ == "__main__":
    main()
