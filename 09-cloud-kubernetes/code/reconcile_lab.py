"""Lab for lesson 9.19. Tried only on small toy settings to check the code.

    python code/reconcile_lab.py

A cluster made of Python dictionaries. Two controllers, a scheduler and a kubelet share
one store and never call each other. Kill pods, change the image, lose messages, and
watch the store come back to what was asked for. Time is counted in ticks.
"""

import argparse
import itertools
import random


class Store:
    """The API server and its database in one: objects by name, and a list of names to look at."""

    def __init__(self, loss=0.0, seed=0):
        self.objects, self.to_check, self.history = {}, {}, []
        self.now, self.loss, self.rng = 0, loss, random.Random(seed)
        self.numbers = itertools.count(1)

    def tell(self, name):
        """Notify whoever looks after `name`. With loss > 0 the message may vanish."""
        if name is not None and self.rng.random() >= self.loss:
            self.to_check[name] = True

    def save(self, who, name, **fields):
        new = name not in self.objects
        self.objects.setdefault(name, {"name": name, "owner": None}).update(fields)
        self.history.append((self.now, who, "creates" if new else "changes", name, fields))
        self.tell(name)
        self.tell(self.objects[name]["owner"])

    def delete(self, who, name):
        gone = self.objects.pop(name)
        self.history.append((self.now, who, "deletes", name, {}))
        self.tell(gone["owner"])

    def every(self, kind, owner=None):
        return [o for o in self.objects.values()
                if o["kind"] == kind and (owner is None or o["owner"] == owner)]


def replicaset_controller(store, name):
    """Make the number of pods equal to the number asked for. Then report how many are ready."""
    me = store.objects[name]
    pods = store.every("Pod", owner=name)
    for _ in range(me["replicas"] - len(pods)):
        store.save("replicaset controller", f"{name}-{next(store.numbers)}", kind="Pod",
                   owner=name, image=me["image"], node=None, age=0, ready=False)
    pods.sort(key=lambda p: p["ready"])                       # pods that are not ready go first
    for pod in pods[:max(0, len(pods) - me["replicas"])]:
        store.delete("replicaset controller", pod["name"])
    available = sum(p["ready"] for p in store.every("Pod", owner=name))
    if available != me["available"]:
        store.save("replicaset controller", name, available=available)


def deployment_controller(store, name):
    """Move the replicas from the old sets to the set with today's image, inside two limits."""
    me = store.objects[name]
    who, wanted = "deployment controller", me["replicas"]
    current = f"{name}-{me['image']}"
    if current not in store.objects:
        store.save(who, current, kind="ReplicaSet", owner=name, image=me["image"],
                   replicas=0, available=0)
    new = store.objects[current]
    old = [s for s in store.every("ReplicaSet", owner=name) if s is not new]

    total = new["replicas"] + sum(s["replicas"] for s in old)
    grow = min(wanted + me["surge"] - total, wanted - new["replicas"])
    if grow > 0 or new["replicas"] > wanted:
        store.save(who, current, replicas=min(wanted, new["replicas"] + max(grow, 0)))
        total = new["replicas"] + sum(s["replicas"] for s in old)

    floor = wanted - me["unavailable"]
    removable = total - floor - max(0, new["replicas"] - new["available"])
    spare = new["available"] + sum(s["available"] for s in old) - floor
    for s in old:
        broken = min(max(0, s["replicas"] - s["available"]), max(0, removable))
        healthy = min(s["replicas"] - broken, max(0, spare), max(0, removable - broken))
        if broken + healthy > 0:
            store.save(who, s["name"], replicas=s["replicas"] - broken - healthy)
            removable, spare = removable - broken - healthy, spare - healthy


def scheduler(store):
    """Give each pod without a node the emptiest node that still has a slot."""
    for pod in store.every("Pod"):
        if pod["node"] is None:
            used = {n["name"]: 0 for n in store.every("Node")}
            for other in store.every("Pod"):
                if other["node"] in used:
                    used[other["node"]] += 1
            free = [n for n in store.every("Node") if used[n["name"]] < n["slots"]]
            if free:
                best = min(free, key=lambda n: used[n["name"]])
                store.save("scheduler", pod["name"], node=best["name"])


def kubelet(store, start_ticks):
    """Start the pods that have a node. An image whose name begins with "bad" never gets ready."""
    for pod in store.every("Pod"):
        if pod["node"] is not None and not pod["ready"]:
            pod["age"] += 1
            if pod["age"] >= start_ticks and not pod["image"].startswith("bad"):
                store.save("kubelet", pod["name"], ready=True)


CONTROLLERS = {"Deployment": deployment_controller, "ReplicaSet": replicaset_controller}


def tick(store, start_ticks=2, resync=10):
    """One step of the whole cluster. Every `resync` ticks all objects are looked at again."""
    store.now += 1
    scheduler(store)
    kubelet(store, start_ticks)
    if resync and store.now % resync == 0:
        names = list(store.objects)
    else:
        names = list(store.to_check)
    store.to_check = {}
    for name in names:
        found = store.objects.get(name)
        if found and found["kind"] in CONTROLLERS:
            CONTROLLERS[found["kind"]](store, name)


def new_cluster(replicas=4, surge=1, unavailable=0, slots=8, loss=0.0, seed=0):
    store = Store(loss, seed)
    for i in range(2):
        store.save("you", f"node{i}", kind="Node", slots=slots // 2)
    store.save("you", "model", kind="Deployment", image="v1", replicas=replicas,
               surge=surge, unavailable=unavailable)
    return store


def counts(store):
    pods = store.every("Pod")
    return {"pods": len(pods), "ready": sum(p["ready"] for p in pods),
            "images": sorted({p["image"] for p in pods if p["ready"]})}


def watch(store, ticks, **settings):
    """Run some ticks. Returns the most pods and the fewest ready pods seen on the way."""
    most, fewest = 0, float("inf")
    for _ in range(ticks):
        tick(store, **settings)
        now = counts(store)
        most, fewest = max(most, now["pods"]), min(fewest, now["ready"])
    return {"most pods": most, "fewest ready": fewest, "end": counts(store)}


def counting_script(wanted, kills, loss, seed=0):
    """Baseline: never looks at the pods, only adds and subtracts the messages it hears."""
    rng = random.Random(seed)
    real = believed = wanted
    for _ in range(kills):
        if real == 0:
            break
        real -= 1
        if rng.random() >= loss:
            believed -= 1
        real, believed = real + wanted - believed, wanted
    return real


def kill_and_wait(kills, loss, seed=0, wait=60):
    """Kill one ready pod per tick, `kills` times. Then leave the cluster alone."""
    store = new_cluster(loss=loss, seed=seed)
    watch(store, 60)
    for _ in range(kills):
        ready = [p for p in store.every("Pod") if p["ready"]]
        if ready:
            store.delete("you", ready[0]["name"])
        tick(store)
    return watch(store, wait)["end"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--loss", type=float, default=0.5, help="share of messages that vanish")
    parser.add_argument("--kills", type=int, default=6)
    args = parser.parse_args()

    print("1. who does what when one pod is deleted")
    store = new_cluster()
    watch(store, 20)
    seen = len(store.history)
    store.delete("you", store.every("Pod")[0]["name"])
    watch(store, 10)
    for when, who, verb, name, fields in store.history[seen:]:
        print(f"   tick {when:3}  {who:22} {verb} {name} {fields}")

    print("2. a new image under different limits")
    for label, image, limits in [
        ("surge 1, unavailable 0", "v2", {}),
        ("surge 0, unavailable 1", "v2", {"surge": 0, "unavailable": 1}),
        ("surge 1, no free slot", "v2", {"slots": 4}),
        ("an image that never gets ready", "bad", {}),
    ]:
        store = new_cluster(**limits)
        watch(store, 20)
        store.save("you", "model", image=image)
        print(f"   {label}: {watch(store, 40)}")

    print(f"3. {args.kills} pods killed, {args.loss:.0%} of the messages lost, 4 pods wanted")
    print("   seed, pods of the counting script, state of the cluster")
    for seed in range(5):
        print("  ", seed, counting_script(4, args.kills, args.loss, seed),
              kill_and_wait(args.kills, args.loss, seed))


if __name__ == "__main__":
    main()
