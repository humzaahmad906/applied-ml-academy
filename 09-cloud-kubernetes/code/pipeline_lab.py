"""Lab for lesson 9.17. The hand sums were checked on a laptop. Nothing here was run on GitHub, on a cloud
or against a real container.

A small model of a pipeline: names for images, one lane, rights, approved plans, drift.

    python code/pipeline_lab.py                                the four parts of the lesson
    python code/pipeline_lab.py model FILE                     write a toy model with a known answer
    python code/pipeline_lab.py smoke http://127.0.0.1:8080    ask a running service three questions

The workflow pipeline_lab.yaml uses the last two. Standard library only. It imports
mini_terraform.py (lesson 9.11) and iam_lab.py (lesson 9.10), which must lie beside it.
"""

import argparse
import copy
import hashlib
import json
import math
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from iam_lab import can_assume
from mini_terraform import FIRST, SECOND, FakeCloud, apply, load_state, plan, show

FEATURES = 30

# Name, minute in which the run starts, minutes that it needs. A is the oldest change, C the newest.
A, B, C = ("A", 0, 12), ("B", 3, 5), ("C", 5, 4)
RULES = ("all at once", "one lane", "refuse older")


def digest(files, base, day):
    """A hash over everything that goes into the image, the day of the build included."""
    content = json.dumps([files, base, day], sort_keys=True).encode()
    return "sha256:" + hashlib.sha256(content).hexdigest()


def live(runs, rule):
    """List of (minute, version): what goes live, and when. A later start means a newer change."""
    runs = sorted(runs, key=lambda run: run[1])
    if rule == "one lane":
        result, free, waiting = [], 0, None
        for name, start, minutes in runs:
            if waiting and free <= start:           # the lane was free before this run came
                free += waiting[1]
                result.append((free, waiting[0]))
                waiting = None
            if free <= start:
                free = start + minutes
                result.append((free, name))
            else:
                waiting = (name, minutes)           # the newer run takes the place of the one that waits
        if waiting:
            result.append((free + waiting[1], waiting[0]))
        return result

    if rule not in RULES:
        raise ValueError(f"unknown rule: {rule}")
    result, newest = [], -1
    for minute, age, name in sorted((start + need, age, name) for age, (name, start, need) in enumerate(runs)):
        if rule == "refuse older" and age < newest:
            continue
        newest = age
        result.append((minute, name))
    return result


def bad_release(changes, share):
    """Chance that a release holds at least one bad change, if changes are bad independently."""
    return 1 - (1 - share) ** changes


HOST = "token.actions.githubusercontent.com"
PROVIDER = f"arn:aws:iam::111122223333:oidc-provider/{HOST}"


def trust(pattern):
    """Trust policy for GitHub jobs whose subject fits the pattern, as in lesson 9.15."""
    return {"Statement": [{
        "Effect": "Allow", "Principal": {"Federated": PROVIDER},
        "Action": "sts:AssumeRoleWithWebIdentity",
        "Condition": {"StringEquals": {f"{HOST}:aud": "sts.amazonaws.com"},
                      "StringLike": {f"{HOST}:sub": pattern}}}]}


TRUST = {
    "plan": trust("repo:team/shop:pull_request"),
    "test": trust("repo:team/shop:ref:refs/heads/main"),
    "production": trust("repo:team/shop:environment:production"),
}
SUBJECTS = ("repo:team/shop:pull_request", "repo:team/shop:ref:refs/heads/try",
            "repo:team/shop:ref:refs/heads/main", "repo:team/shop:environment:production")


def who_may(subject, policies=TRUST):
    """Names of the roles that a job with this subject may take."""
    context = {f"{HOST}:aud": "sts.amazonaws.com", f"{HOST}:sub": subject}
    return [role for role, policy in policies.items()
            if can_assume(policy, ("Federated", PROVIDER), "sts:AssumeRoleWithWebIdentity", context)]


class Gate:
    """Plans wait here for an approval. The serial counts the versions of the state."""

    def __init__(self, state_path, cloud):
        self.state_path, self.cloud = state_path, cloud
        self.serial, self.plans = 0, []

    def propose(self, config):
        """Store a plan and return its number."""
        steps = plan(config, load_state(self.state_path), self.cloud)
        self.plans.append({"config": copy.deepcopy(config), "steps": steps,
                           "serial": self.serial, "approved": False})
        return len(self.plans) - 1

    def approve(self, number):
        self.plans[number]["approved"] = True

    def apply(self, number):
        chosen = self.plans[number]
        if not chosen["approved"]:
            raise PermissionError(f"plan {number} has no approval")
        if chosen["serial"] != self.serial:
            raise ValueError(f"plan {number} was made for state {chosen['serial']}, "
                             f"and the state is now {self.serial}: plan again")
        self.serial += 1            # before the work: an apply that dies halfway has changed the state too
        apply(chosen["steps"], chosen["config"], self.state_path, self.cloud)


def drift(config, state, cloud):
    """0 if code and cloud agree, 2 if they differ, like terraform plan -detailed-exitcode."""
    return 2 if plan(config, state, cloud) else 0


def toy_model():
    """Only the first number counts, so the answer can be worked out by hand: 0 gives 1/2, ln 3 gives 3/4."""
    return {"weights": [1.0] + [0.0] * (FEATURES - 1), "bias": 0.0, "mean": [0.0] * FEATURES,
            "scale": [1.0] * FEATURES, "version": "toy"}


def ask(url, body=None):
    """Return (status, answer). The status is 0 if nobody answered."""
    data = None if body is None else json.dumps(body).encode()
    call = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(call, timeout=5) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, None
    except (OSError, ValueError):
        return 0, None


def smoke(url, seconds=60):
    """Return the list of problems. An empty list means that all three questions were answered well."""
    end = time.monotonic() + seconds
    while ask(f"{url}/ready")[0] != 200:
        if time.monotonic() > end:
            return [f"/ready did not say 200 within {seconds} seconds"]
        time.sleep(0.5)
    problems = []
    status, answer = ask(f"{url}/predict", {"rows": [[math.log(3)] + [0.0] * (FEATURES - 1)]})
    if status != 200 or not math.isclose(answer["predictions"][0], 0.75, abs_tol=1e-9):
        problems.append(f"the known request should give 0.75, and gave {status} {answer}")
    status, _ = ask(f"{url}/predict", {"rows": [[0.0] * (FEATURES - 1)]})
    if status != 422:
        problems.append(f"a row with {FEATURES - 1} numbers should be refused with 422, and gave {status}")
    return problems


def check():
    """The sums of the lesson."""
    assert live([A, B], "all at once") == [(8, "B"), (12, "A")]
    assert live([A, B], "one lane") == [(12, "A"), (17, "B")]
    assert live([A, B], "refuse older") == [(8, "B")]
    assert live([A, B, C], "all at once") == [(8, "B"), (9, "C"), (12, "A")]
    assert live([A, B, C], "one lane") == [(12, "A"), (16, "C")]
    assert live([A, B, C], "refuse older") == [(8, "B"), (9, "C")]
    assert [round(100 * bad_release(n, 0.05), 1) for n in (1, 5, 20)] == [5.0, 22.6, 64.2]
    assert [who_may(subject) for subject in SUBJECTS] == [["plan"], [], ["test"], ["production"]]


def demo(folder):
    print("1. One commit, built on two days")
    files = {"app.py": "print('shop')"}
    for day in ("Monday", "Tuesday"):
        print(f"  {day:<8} {digest(files, 'python:3.13', day)}")

    print("\n2. What goes live, in minutes after 10:00")
    for runs in ([A, B], [A, B, C]):
        for rule in RULES:
            print(f"  {' '.join(run[0] for run in runs):<6} {rule:<13} {live(runs, rule)}")

    print("\n3. Which roles may a job take?")
    loose = {**TRUST, "production": trust("repo:team/shop:*")}
    for subject in SUBJECTS:
        print(f"  {subject:<40} tight: {who_may(subject)}  loose: {who_may(subject, loose)}")

    print("\n4. Two open plans")
    path, cloud = folder / "state.json", FakeCloud()
    gate = Gate(path, cloud)
    first = gate.propose(FIRST)
    for label in ("without approval", "after the approval"):
        try:
            gate.apply(first)
            print(f"  {label}: plan {first} was applied")
        except PermissionError as error:
            print(f"  {label}: {error}")
        gate.approve(first)

    other = {**FIRST, "queue.mail": {"name": "ml-mail"}}
    one, two = gate.propose(SECOND), gate.propose(other)
    show(f"Plan {one}", gate.plans[one]["steps"])
    show(f"Plan {two}", gate.plans[two]["steps"])
    gate.approve(one)
    gate.approve(two)
    gate.apply(one)
    try:
        gate.apply(two)
    except ValueError as error:
        print(f"\n  {error}")
    show("The same code as plan 2, planned again", gate.plans[gate.propose(other)]["steps"])

    print(f"\n  drift before a change by hand: {drift(SECOND, load_state(path), cloud)}")
    bucket = load_state(path)["bucket.data"]["id"]
    cloud.things[bucket]["attrs"]["team"] = "by hand"
    print(f"  drift after it: {drift(SECOND, load_state(path), cloud)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("model").add_argument("file", type=Path)
    commands.add_parser("smoke").add_argument("url")
    args = parser.parse_args()
    if args.command == "model":
        args.file.parent.mkdir(parents=True, exist_ok=True)
        args.file.write_text(json.dumps(toy_model()))
    elif args.command == "smoke":
        problems = smoke(args.url.rstrip("/"))
        raise SystemExit("\n".join(problems) or 0)
    else:
        check()
        with tempfile.TemporaryDirectory() as name:
            demo(Path(name))


if __name__ == "__main__":
    main()
