"""Lab for lesson 9.11. The lab has not been run yet: only its functions were checked on toy inputs.

A small copy of the idea behind Terraform: compare code, state and cloud, print a plan, apply it.

    python code/mini_terraform.py            the worked example, a rename, drift, and two crashes

The "cloud" is a dictionary in memory. Nothing here contacts a real cloud.

What it leaves out on purpose: providers, modules, parallel work, expressions, and
"create the new one before you destroy the old one".
"""

import copy
import json
import re
import tempfile
from pathlib import Path

REFERENCE = re.compile(r"\$\{([\w.]+)\.id\}")
UNKNOWN = "(known after apply)"

# Attributes that the cloud cannot change on a living resource. A new value means a new resource.
FORCES_NEW = {"bucket": {"name"}, "queue": {"name"}, "role": {"name"}, "service": {"name", "role"}}


class Crash(Exception):
    """The machine that runs apply dies."""


class FakeCloud:
    """Resources by id. Names are unique per type, as they are for many real resources."""

    def __init__(self):
        self.things = {}
        self.counter = 0

    def create(self, kind, attrs):
        for thing in self.things.values():
            if thing["type"] == kind and thing["attrs"]["name"] == attrs["name"]:
                raise ValueError(f"{kind} named {attrs['name']!r} already exists")
        self.counter += 1
        new_id = f"{kind}-{self.counter}"
        self.things[new_id] = {"type": kind, "attrs": copy.deepcopy(attrs)}
        return new_id

    def read(self, thing_id):
        thing = self.things.get(thing_id)
        return copy.deepcopy(thing["attrs"]) if thing else None

    def update(self, thing_id, attrs):
        self.things[thing_id]["attrs"] = copy.deepcopy(attrs)

    def delete(self, thing_id):
        self.things.pop(thing_id, None)


def load_state(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def save_state(path, state):
    """Write to a temporary name, then rename, so a crash never leaves half a file."""
    temporary = Path(path).with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(path)


def references(attrs):
    """Addresses that these attributes point to, for example {"bucket.data"}."""
    return set(REFERENCE.findall(json.dumps(attrs)))


def topological_order(needs):
    """Every address after everything it needs. `needs` maps address -> set of addresses."""
    waiting = {address: set(deps) & set(needs) for address, deps in needs.items()}
    order = []
    while waiting:
        ready = sorted(address for address, deps in waiting.items() if not deps)
        if not ready:
            raise ValueError(f"these resources need each other: {sorted(waiting)}")
        for address in ready:
            order.append(address)
            del waiting[address]
        for deps in waiting.values():
            deps.difference_update(ready)
    return order


def resolve(attrs, ids):
    """Replace every ${address.id} by the real id."""
    return {key: REFERENCE.sub(lambda m: ids[m.group(1)], value) if isinstance(value, str) else value
            for key, value in attrs.items()}


def refresh(state, cloud):
    """State with the attributes that the cloud has now. Vanished resources drop out."""
    fresh = {}
    for address, entry in state.items():
        attrs = cloud.read(entry["id"])
        if attrs is not None:
            fresh[address] = {**entry, "attrs": attrs}
    return fresh


def plan(config, state, cloud):
    """List of steps in the order apply will take them. Changes nothing.

    config: address -> attributes. The type is the part of the address before the dot.
    Each step is (action, address, names of the attributes that differ).
    """
    for address, attrs in config.items():
        missing = references(attrs) - set(config)
        if missing:
            raise ValueError(f"{address} points to {sorted(missing)}, which the code does not have")

    now = refresh(state, cloud)
    ids = {address: entry["id"] for address, entry in now.items()}
    destroys, others = [], []
    for address in topological_order({a: references(attrs) for a, attrs in config.items()}):
        if address not in now:
            ids[address] = UNKNOWN
            others.append(("create", address, []))
            continue
        wanted, actual = resolve(config[address], ids), now[address]["attrs"]
        changed = sorted(k for k in wanted.keys() | actual.keys() if wanted.get(k) != actual.get(k))
        if not changed:
            continue
        if FORCES_NEW[address.split(".")[0]] & set(changed):
            ids[address] = UNKNOWN              # so resources that point here see a change too
            destroys.append(("destroy", address, changed))
            others.append(("create", address, changed))
        else:
            others.append(("update", address, changed))
    destroys += [("destroy", address, []) for address in now if address not in config]

    # Destroy backwards: first the resource that uses, then the resource that is used.
    position = {a: i for i, a in enumerate(topological_order({a: set(now[a]["needs"]) for a in now}))}
    destroys.sort(key=lambda step: -position[step[1]])
    return destroys + others


def apply(steps, config, state_path, cloud, crash_after=None, crash_before_save=None):
    """Carry out the steps and save the state after each one.

    crash_after=n         die after n finished steps
    crash_before_save=n   die in step n, after the cloud changed and before the state is saved
    """
    state = refresh(load_state(state_path), cloud)
    save_state(state_path, state)
    for number, (action, address, _) in enumerate(steps, start=1):
        if action == "destroy":
            cloud.delete(state.pop(address)["id"])
        else:
            attrs = resolve(config[address], {a: entry["id"] for a, entry in state.items()})
            if action == "create":
                thing_id = cloud.create(address.split(".")[0], attrs)
            else:
                thing_id = state[address]["id"]
                cloud.update(thing_id, attrs)
            state[address] = {"id": thing_id, "attrs": attrs, "needs": sorted(references(config[address]))}
        if crash_before_save == number:
            raise Crash(f"died in step {number}, before the state was saved")
        save_state(state_path, state)
        if crash_after == number:
            raise Crash(f"died after step {number}")


def import_resource(address, thing_id, config, state_path, cloud):
    """Tell the state about a resource that already exists. The cloud does not change."""
    state = load_state(state_path)
    attrs = cloud.read(thing_id)
    if address in state or attrs is None:
        raise ValueError(f"cannot import {thing_id!r} as {address!r}")
    state[address] = {"id": thing_id, "attrs": attrs, "needs": sorted(references(config[address]))}
    save_state(state_path, state)


def move(old, new, state_path):
    """Give a resource a new address in the state. The cloud does not change."""
    state = load_state(state_path)
    if new in state:
        raise ValueError(f"{new!r} is already in the state")
    state[new] = state.pop(old)
    for entry in state.values():
        entry["needs"] = sorted(new if need == old else need for need in entry["needs"])
    save_state(state_path, state)


def show(title, steps):
    print(f"\n{title}")
    for action, address, changed in steps:
        print(f"  {action:<8} {address:<16} {', '.join(changed)}")
    if not steps:
        print("  nothing to do")


FIRST = {
    "bucket.data": {"name": "ml-data", "team": "search"},
    "role.reader": {"name": "ml-reader", "may_read": "${bucket.data.id}"},
}
SECOND = {
    "bucket.data": {"name": "ml-data", "team": "ranking"},
    "queue.work": {"name": "ml-work"},
}
CHAIN = {
    "service.api": {"name": "api", "role": "${role.reader.id}"},
    "role.reader": {"name": "ml-reader", "may_read": "${bucket.data.id}"},
    "bucket.data": {"name": "ml-data", "team": "search"},
}


def built(config, path):
    """A new cloud in which this config was applied."""
    cloud = FakeCloud()
    apply(plan(config, {}, cloud), config, path, cloud)
    return cloud


def demo(folder):
    path = folder / "hand.json"
    cloud = built(FIRST, path)
    show("Worked example: new tag, new queue, no role", plan(SECOND, load_state(path), cloud))

    path = folder / "rename.json"
    cloud = built(CHAIN, path)
    renamed = copy.deepcopy(CHAIN)
    renamed["role.reader"]["name"] = "ml-data-reader"
    show("A new name for the role", plan(renamed, load_state(path), cloud))

    path = folder / "address.json"
    cloud = built(FIRST, path)
    new_label = {"bucket.training": FIRST["bucket.data"],
                 "role.reader": {"name": "ml-reader", "may_read": "${bucket.training.id}"}}
    show("Only the label in the code changed", plan(new_label, load_state(path), cloud))
    move("bucket.data", "bucket.training", path)
    show("The same, after a move in the state", plan(new_label, load_state(path), cloud))

    path = folder / "drift.json"
    cloud = built(FIRST, path)
    bucket_id = load_state(path)["bucket.data"]["id"]
    cloud.things[bucket_id]["attrs"]["team"] = "changed by hand"
    cloud.create("queue", {"name": "made-by-hand"})
    show("Drift: a changed tag and a new queue, both by hand", plan(FIRST, load_state(path), cloud))

    path = folder / "crash.json"
    cloud = FakeCloud()
    try:
        apply(plan(CHAIN, {}, cloud), CHAIN, path, cloud, crash_after=1)
    except Crash as error:
        print(f"\n{error}")
    show("Plan after a crash between two steps", plan(CHAIN, load_state(path), cloud))

    path = folder / "orphan.json"
    cloud = FakeCloud()
    try:
        apply(plan(CHAIN, {}, cloud), CHAIN, path, cloud, crash_before_save=1)
    except Crash as error:
        print(f"\n{error}")
    steps = plan(CHAIN, load_state(path), cloud)
    show("Plan after a crash inside a step", steps)
    try:
        apply(steps, CHAIN, path, cloud)
    except ValueError as error:
        print(f"  apply stops: {error}")
    orphan = next(iter(cloud.things))
    import_resource("bucket.data", orphan, CHAIN, path, cloud)
    show("Plan after the import", plan(CHAIN, load_state(path), cloud))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        demo(Path(name))
