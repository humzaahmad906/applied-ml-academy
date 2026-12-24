"""Predict placement and replicas before you apply. Checked on toy input; no cluster was used yet.

    python code/project_k8s/predict.py                       replicas for the load in the lesson
    python code/project_k8s/predict.py --rate 30 --cost-ms 60
    python code/project_k8s/predict.py --cluster             also read the nodes and predict where pods go

It uses the scheduler from lesson 9.20 and the autoscaler rule from lesson 9.21.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoscaler_lab import desired_replicas  # noqa: E402
from scheduler_lab import schedule  # noqa: E402

REQUEST = 0.5  # cores that one serving pod asks for, as in serve.yaml
TARGET = 60  # percent of that request
LOW, HIGH = 2, 6


def settle(rate, cost_ms, start=LOW):
    """Apply the autoscaler rule until the number stays the same. Return every step."""
    cores = rate * cost_ms / 1000
    steps = [start]
    while True:
        busy = 100 * cores / (steps[-1] * REQUEST)
        wanted = desired_replicas(steps[-1], busy, TARGET, LOW, HIGH)
        if wanted == steps[-1]:
            return steps
        if wanted in steps:
            raise RuntimeError(f"it swings between {steps} and never settles")
        steps.append(wanted)


def cores(text):
    """Kubernetes writes half a core as "500m" and two cores as "2"."""
    return float(text[:-1]) / 1000 if text.endswith("m") else float(text)


def free_nodes(nodes, pods):
    """CPU that is not yet requested on each node that takes normal pods."""
    free = {}
    for node in nodes["items"]:
        taints = node["spec"].get("taints", [])
        if not any(taint["effect"] in ("NoSchedule", "NoExecute") for taint in taints):
            free[node["metadata"]["name"]] = cores(node["status"]["allocatable"]["cpu"])
    for pod in pods["items"]:
        name = pod["spec"].get("nodeName")
        if name in free and pod["status"]["phase"] not in ("Succeeded", "Failed"):
            for container in pod["spec"]["containers"]:
                asked = container.get("resources", {}).get("requests", {})
                free[name] -= cores(asked.get("cpu", "0"))
    return [{"name": name, "cpu": left, "gpu": 0} for name, left in free.items()]


def per_node(count, nodes):
    """How many new serving pods land on each node, and how many wait (None)."""
    pods = [{"name": f"new-{i}", "cpu": REQUEST, "gpu": 0, "group": None} for i in range(count)]
    return dict(Counter(schedule(pods, nodes, "spread").values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, default=20, help="requests per second")
    parser.add_argument("--cost-ms", type=float, default=50, help="processor time per request")
    parser.add_argument("--cluster", action="store_true")
    args = parser.parse_args()
    steps = settle(args.rate, args.cost_ms)
    sys.stdout.write(f"replicas: {steps}\n")
    if args.cluster:
        from lab import get

        nodes = free_nodes(get("nodes"), get("pods", "--all-namespaces"))
        sys.stdout.write(f"free CPU: {nodes}\nnew pods per node: {per_node(steps[-1] - steps[0], nodes)}\n")
