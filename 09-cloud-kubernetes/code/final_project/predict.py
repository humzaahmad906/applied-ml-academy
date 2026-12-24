"""Predict cost and replicas before anything exists. Checked by hand sums; no bill was seen yet.

    python predict.py                      the design in the lesson
    python predict.py --busy-hours 400     more busy hours per month

Prices are for us-central1, read on 23 December 2026. Look them up again:
https://cloud.google.com/run/pricing and https://cloud.google.com/kubernetes-engine/pricing
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoscaler_lab import desired_replicas  # noqa: E402
from cost_lab import HOURS_PER_MONTH, monthly_cost  # noqa: E402

RUN_CPU, RUN_MEMORY, RUN_REQUEST = 0.000024, 0.0000025, 0.40 / 1e6  # vCPU-second, GiB-second, request
GKE_CPU, GKE_MEMORY, GKE_DISK = 0.0445, 0.0049225, 0.0001389  # vCPU-hour, GiB-hour, GiB-hour
GKE_FEE = 0.10  # per hour. A monthly credit of $74.40 can cover it.

INSTANCE = {"cpu": 1.0, "memory": 0.5}  # Cloud Run
POD = {"cpu": 0.6, "memory": 0.625, "disk": 2.0}  # both containers of a pod together
POD_REQUEST = 0.5  # CPU request of our own container: the autoscaler looks only at this one
TARGET, LOW, HIGH = 60, 2, 6


def run_instances(rate, cost_ms):
    """Cloud Run's rule for CPU, as its documentation states it."""
    return min(HIGH, math.ceil(rate * cost_ms / 1000 / INSTANCE["cpu"] / (TARGET / 100) - 1e-9))


def gke_pods(rate, cost_ms):
    """One step of the autoscaler rule, starting from the minimum."""
    busy = 100 * rate * cost_ms / 1000 / (LOW * POD_REQUEST)
    return desired_replicas(LOW, busy, TARGET, LOW, HIGH)


def run_bill(seconds, requests):
    """Priced lines for instance-seconds and requests."""
    return [
        {"name": "run cpu", "unit_price": RUN_CPU, "units": seconds * INSTANCE["cpu"]},
        {"name": "run memory", "unit_price": RUN_MEMORY, "units": seconds * INSTANCE["memory"]},
        {"name": "run requests", "unit_price": RUN_REQUEST, "units": requests},
    ]


def gke_bill(pod_hours):
    """Priced lines for one month of the cluster with this many pod-hours."""
    return [
        {"name": "gke fee", "unit_price": GKE_FEE, "units": HOURS_PER_MONTH},
        {"name": "gke cpu", "unit_price": GKE_CPU, "units": pod_hours * POD["cpu"]},
        {"name": "gke memory", "unit_price": GKE_MEMORY, "units": pod_hours * POD["memory"]},
        {"name": "gke disk", "unit_price": GKE_DISK, "units": pod_hours * POD["disk"]},
    ]


def run_items(rate, cost_ms, busy_hours):
    """Upper bound: as if every instance had a request in work during every busy second."""
    busy = busy_hours * 3600
    return run_bill(run_instances(rate, cost_ms) * busy, rate * busy)


def gke_items(rate, cost_ms, busy_hours):
    return gke_bill(gke_pods(rate, cost_ms) * busy_hours + LOW * (HOURS_PER_MONTH - busy_hours))


def crossover(rate, cost_ms, fee=GKE_FEE):
    """Busy hours per month above which GKE is cheaper. None if a month is too short."""

    def gap(busy):
        gke = monthly_cost(gke_items(rate, cost_ms, busy))["total"] - (GKE_FEE - fee) * HOURS_PER_MONTH
        return gke - monthly_cost(run_items(rate, cost_ms, busy))["total"]

    start, slope = gap(0), gap(1) - gap(0)  # both costs are straight lines
    hours = -start / slope if slope < 0 else math.inf
    return hours if hours <= HOURS_PER_MONTH else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, default=20, help="requests per second in busy hours")
    parser.add_argument("--cost-ms", type=float, default=50, help="processor time per request")
    parser.add_argument("--busy-hours", type=float, default=176, help="busy hours per month")
    args = parser.parse_args()
    design = (args.rate, args.cost_ms)
    lines = [f"instances {run_instances(*design)}, pods {gke_pods(*design)}"]
    for items in (run_items(*design, args.busy_hours), gke_items(*design, args.busy_hours)):
        lines += [f"{name:14} {cost:9.2f}" for name, cost in monthly_cost(items).items()]
    for label, fee in (("with the cluster fee", GKE_FEE), ("fee covered by the credit", 0.0)):
        lines.append(f"GKE is cheaper above {crossover(*design, fee=fee)} busy hours, {label}")
    sys.stdout.write("\n".join(lines) + "\n")
