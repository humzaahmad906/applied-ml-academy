"""Lab for lesson 9.20. Tried only on small toy settings to check the code.

    python code/scheduler_lab.py

A small copy of what the Kubernetes scheduler decides: which node gets which pod.
It knows CPU cores, whole GPUs, one taint per node, two ways to score, and groups
that must start together. It does not know memory, priorities or pods that end.
"""

import argparse
import random
import statistics


def refusal(pod, node, free):
    """Filter: why this node cannot take the pod, or None if it can."""
    taint = node.get("taint")
    if taint and taint not in pod.get("tolerates", ()):
        return f"untolerated taint {taint}"
    for resource in ("cpu", "gpu"):
        if pod[resource] > free[resource]:
            return f"insufficient {resource}"
    return None


def used_share(pod, node, free):
    """Score: how full the node would be with this pod, averaged over what the pod asks for."""
    shares = [1 - (free[r] - pod[r]) / node[r] for r in ("cpu", "gpu") if pod[r] > 0]
    return sum(shares) / len(shares) if shares else 0.0


def pick(pod, nodes, free, policy):
    """The best node that passes the filter, or None. Ties go to the first node in the list."""
    fitting = [n for n in nodes if refusal(pod, n, free[n["name"]]) is None]
    if not fitting:
        return None
    sign = 1 if policy == "pack" else -1
    return max(fitting, key=lambda n: sign * used_share(pod, n, free[n["name"]]))["name"]


def schedule(pods, nodes, policy="pack", gang=False):
    """Pod name -> node name, or None if the pod waits. Pods are taken in the given order.

    A pod has name, cpu, gpu, group (None for a pod on its own), and may have tolerates.
    A node has name, cpu, gpu, and may have a taint.
    With gang=True a group gets all its places or none.
    """
    if policy not in ("pack", "spread"):
        raise ValueError(f"unknown policy: {policy}")
    free = {n["name"]: {"cpu": n["cpu"], "gpu": n["gpu"]} for n in nodes}
    units = {}                                       # what is placed in one go
    for pod in pods:
        group = pod.get("group") if gang else None
        key = ("group", group) if group is not None else ("pod", pod["name"])
        units.setdefault(key, []).append(pod)

    placed = {}
    for unit in units.values():
        trial = {name: dict(left) for name, left in free.items()}
        places = {}
        for pod in unit:
            node = pick(pod, nodes, trial, policy)
            places[pod["name"]] = node
            if node is not None:
                trial[node]["cpu"] -= pod["cpu"]
                trial[node]["gpu"] -= pod["gpu"]
        if gang and None in places.values():
            placed.update(dict.fromkeys(places))     # all wait, and free stays as it was
        else:
            placed.update(places)
            free = trial
    return placed


def explain(pod, pods, nodes, placed):
    """Why a pod waits: one reason per node, like the event in `kubectl describe pod`."""
    by_name = {p["name"]: p for p in pods}
    free = {n["name"]: {"cpu": n["cpu"], "gpu": n["gpu"]} for n in nodes}
    for name, node in placed.items():
        if node is not None:
            for resource in ("cpu", "gpu"):
                free[node][resource] -= by_name[name][resource]
    return {n["name"]: refusal(pod, n, free[n["name"]]) or "fits" for n in nodes}


def make_pods(sizes, prefix="p", cpu_per_gpu=2):
    return [{"name": f"{prefix}{i}", "cpu": max(1, g * cpu_per_gpu), "gpu": g, "group": None}
            for i, g in enumerate(sizes)]


def make_nodes(count, gpus=4, cpus=32):
    return [{"name": f"node{i}", "cpu": cpus, "gpu": gpus} for i in range(count)]


def waiting_gpus(pods, placed):
    return sum(p["gpu"] for p in pods if placed[p["name"]] is None)


def compare(trials, node_count, seed=0):
    """Same random pods, both policies. Returns one (pack, spread) pair of waiting GPUs per trial.

    The pods ask for exactly as many GPUs as the cluster has, so every waiting GPU
    is one that stays idle because of the placement.
    """
    rng = random.Random(seed)
    nodes = make_nodes(node_count)
    pairs = []
    for _ in range(trials):
        sizes = []
        for _ in range(node_count):                  # each node's worth can be filled exactly
            sizes += rng.choice([[4], [2, 2], [2, 1, 1], [1, 3], [1, 1, 1, 1]])
        rng.shuffle(sizes)
        pods = make_pods(sizes)
        pairs.append(tuple(waiting_gpus(pods, schedule(pods, nodes, p))
                           for p in ("pack", "spread")))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--nodes", type=int, default=8)
    args = parser.parse_args()

    nodes, pods = make_nodes(2), make_pods([1, 1, 4])
    for policy in ("spread", "pack"):
        placed = schedule(pods, nodes, policy)
        print(policy, placed)
        for pod in pods:
            if placed[pod["name"]] is None:
                print("  ", pod["name"], "waits:", explain(pod, pods, nodes, placed))

    print("\ntwo jobs of six pods, taken in turns, on eight GPUs")
    jobs = [{"name": f"{job}{i}", "cpu": 2, "gpu": 1, "group": job}
            for i in range(6) for job in ("a", "b")]
    for gang in (False, True):
        placed = schedule(jobs, nodes, "pack", gang)
        running = {job: sum(placed[f"{job}{i}"] is not None for i in range(6)) for job in "ab"}
        print("gang" if gang else "one by one", running)

    pairs = compare(args.trials, args.nodes)
    pack, spread = (sum(column) / len(pairs) for column in zip(*pairs))
    gains = [s - p for p, s in pairs]
    middle, margin = statistics.mean(gains), 1.96 * statistics.stdev(gains) / len(gains) ** 0.5
    print(f"\nmean idle GPUs of {args.nodes * 4}: pack {pack:.2f}, spread {spread:.2f}")
    print(f"GPUs saved by packing, 95% range: {middle - margin:.2f} to {middle + margin:.2f}")
    print("trials where pack is better, equal, worse:",
          sum(p < s for p, s in pairs), sum(p == s for p, s in pairs), sum(p > s for p, s in pairs))


if __name__ == "__main__":
    main()
