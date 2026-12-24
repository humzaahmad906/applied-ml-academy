"""Lab for lesson 9.38. The sums were tried on toy input; no cluster was upgraded or created yet.

    python code/upgrade_lab.py                      check the sums of the lesson, then show four paths and the add-ons
    python code/upgrade_lab.py path 1.35 1.33 1.37  your own path: control plane, nodes, target
    python code/upgrade_lab.py removed 1.37 DIR     search the YAML files in DIR for forms that 1.37 refuses
    python code/upgrade_lab.py answers 8081         send 20 fixed rows to the service on this port, print the answers

Inside the functions a version is its second number: 1.37 is 37.
Left out: patch versions, several API servers, and every change of behaviour that is not in REMOVED.
Read the release notes for those. REMOVED holds six lines of the official list, not all of it.
"""

import argparse
import json
import math
import random
import re
import sys
import urllib.request
from pathlib import Path

OLDEST = 3                      # a kubelet may be up to three minor versions behind the API server

# name, version, oldest and newest Kubernetes (None: the project names no newest one).
# For each name: first the version that runs today, then the one that you want.
ADDONS = [
    ("gateway", "1.8", 32, 35),          # Envoy Gateway, from its own table
    ("gateway", "1.10", 34, 37),
    ("metrics-server", "0.8", 31, None),  # from its README
    ("metrics-server", "0.9", 34, None),
    ("report-tool", "4", 32, 34),        # invented, to show a gap
    ("report-tool", "5", 35, 37),
]

# (old form, kind): (first version that refuses it, new form)
REMOVED = {
    ("networking.k8s.io/v1beta1", "Ingress"): (22, "networking.k8s.io/v1"),
    ("batch/v1beta1", "CronJob"): (25, "batch/v1"),
    ("policy/v1beta1", "PodDisruptionBudget"): (25, "policy/v1"),
    ("autoscaling/v2beta1", "HorizontalPodAutoscaler"): (25, "autoscaling/v2"),
    ("autoscaling/v2beta2", "HorizontalPodAutoscaler"): (26, "autoscaling/v2"),
    ("flowcontrol.apiserver.k8s.io/v1beta3", "FlowSchema"): (32, "flowcontrol.apiserver.k8s.io/v1"),
}


def skew_ok(control, node):
    """May a node of this version work under this control plane?"""
    return 0 <= control - node <= OLDEST


def path(control, node, target):
    """Steps as (what moves, control plane, nodes). The nodes move as late as the rule allows."""
    if not skew_ok(control, node):
        raise ValueError("this cluster already breaks the rule: repair that first")
    if target < control:
        raise ValueError("this function plans only the way up")
    steps = [("start", control, node)]
    while control < target:
        if not skew_ok(control + 1, node):
            node = control
            steps.append(("nodes", control, node))
        control += 1
        steps.append(("control plane", control, node))
    if node < target:
        steps.append(("nodes", control, target))
    return steps


def addon_order(addons, control, target):
    """For each add-on: (first, last) control plane version at which both its versions fit.

    Move it inside that window. "last" is None if nothing forces the move on this path.
    The value is None if no version fits both: you need a release in between, or another plan.
    """
    versions = {}
    for name, _, oldest, newest in addons:
        versions.setdefault(name, []).append((oldest, math.inf if newest is None else newest))
    windows = {}
    for name, (now, new) in versions.items():
        first = max(control, now[0], new[0])
        last = min(target, now[1], new[1])
        windows[name] = None if first > last else (first, None if now[1] >= target else last)
    return windows


def removed(manifests, version):
    """manifests: {file name: YAML text}. Return (file, kind, old form, new form) that `version` refuses.

    Finds objects whose apiVersion and kind start a line. Forms made by a template engine need rendering first.
    """
    found = []
    for file, text in manifests.items():
        for document in re.split(r"(?m)^---.*$", text):
            form = re.search(r"(?m)^apiVersion:\s*[\"']?([\w./-]+)", document)
            kind = re.search(r"(?m)^kind:\s*[\"']?(\w+)", document)
            if form and kind:
                since, new = REMOVED.get((form[1], kind[1]), (math.inf, None))
                if version >= since:
                    found.append((file, kind[1], form[1], new))
    return found


def drain_rounds(pods, min_available):
    """Rounds of evictions until all pods have moved. None: a drain waits for ever."""
    if pods == 0:
        return 0
    allowed = pods - min_available
    return None if allowed <= 0 else math.ceil(pods / allowed)


def window(nodes, minutes, group=1):
    """Minutes to replace all nodes, `group` at a time."""
    return math.ceil(nodes / group) * minutes


def two_clusters(days, nodes, price, fee):
    """Dollars for a second cluster that runs next to the first one."""
    return 24 * days * (nodes * price + fee)


def answers(port, rows=20, seed=0):
    """The predictions for fixed rows. Two clusters with the same model must agree."""
    rng = random.Random(seed)
    body = json.dumps({"rows": [[round(rng.uniform(0, 30), 3) for _ in range(30)] for _ in range(rows)]})
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/predict", body.encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)["predictions"]


def minor(text):
    """"1.37" -> 37"""
    match = re.fullmatch(r"v?1\.(\d+)(\.\d+)?", text)
    if not match:
        raise argparse.ArgumentTypeError(f"{text!r} is not a version such as 1.37")
    return int(match[1])


def show_path(control, node, target):
    print(f"\ncontrol plane 1.{control}, nodes 1.{node}, target 1.{target}")
    for number, (what, now, nodes) in enumerate(path(control, node, target)):
        print(f"  {number}  {what:14} control plane 1.{now}   nodes 1.{nodes}   distance {now - nodes}")


def check():
    """The hand sums of the lesson."""
    assert skew_ok(37, 34) and not skew_ok(37, 33) and not skew_ok(36, 37)
    assert [step[1:] for step in path(34, 34, 37)] == [(34, 34), (35, 34), (36, 34), (37, 34), (37, 37)]
    assert [step[1:] for step in path(35, 33, 37)] == [(35, 33), (36, 33), (36, 36), (37, 36), (37, 37)]
    assert addon_order(ADDONS, 34, 37) == {
        "gateway": (34, 35), "metrics-server": (34, None), "report-tool": None}
    old = {"scale.yaml": "apiVersion: autoscaling/v2beta2\nkind: HorizontalPodAutoscaler\n"}
    assert removed(old, 25) == [] and removed(old, 26)[0][3] == "autoscaling/v2"
    assert [drain_rounds(*case) for case in ((4, 3), (6, 5), (3, 2), (2, 2), (1, 1))] == [4, 6, 3, None, None]
    assert (window(12, 10), window(12, 10, 3), window(20, 8, 4)) == (120, 40, 40)
    assert math.isclose(two_clusters(3, 6, 0.10, 0.10), 50.40)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parts = parser.add_subparsers(dest="part")
    one = parts.add_parser("path")
    for name in ("control", "nodes", "target"):
        one.add_argument(name, type=minor)
    two = parts.add_parser("removed")
    two.add_argument("version", type=minor)
    two.add_argument("folder", type=Path)
    three = parts.add_parser("answers")
    three.add_argument("port", type=int)
    args = parser.parse_args()

    check()
    if args.part == "path":
        try:
            show_path(args.control, args.nodes, args.target)
        except ValueError as error:
            sys.exit(str(error))
    elif args.part == "removed":
        files = sorted(f for f in args.folder.rglob("*") if f.suffix in (".yaml", ".yml"))
        if not files:
            sys.exit(f"no YAML files in {args.folder}")
        found = removed({str(f): f.read_text(encoding="utf-8") for f in files}, args.version)
        for file, kind, old, new in found:
            print(f"{file}: {kind} {old} -> {new}")
        print(f"{len(files)} files read, {len(found)} objects with an old form")
    elif args.part == "answers":
        for value in answers(args.port):
            print(value)
    else:
        print("The sums of the lesson are right.")
        for case in ((34, 34, 37), (34, 33, 37), (35, 33, 37), (32, 30, 37)):
            show_path(*case)
        print("\nadd-ons on the way from 1.34 to 1.37")
        for name, span in addon_order(ADDONS, 34, 37).items():
            if span is None:
                print(f"  {name:15} no version of Kubernetes fits both releases")
            elif span[1] is None:
                print(f"  {name:15} from 1.{span[0]} on, no deadline on this path")
            else:
                print(f"  {name:15} from 1.{span[0]} on, and before the control plane goes to 1.{span[1] + 1}")


if __name__ == "__main__":
    main()
