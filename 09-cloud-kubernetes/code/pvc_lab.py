"""Lab for lesson 9.24. A model of volumes in a cluster. It was tried on its small built-in cases only.

    python code/pvc_lab.py                 all four parts
    python code/pvc_lab.py --gpu-zones 2   part 2 with free GPUs in two of the three zones

It starts nothing and touches no real cluster. The kind lab in the lesson was not run.
Left out on purpose: sizes of volumes, time, broken nodes, and drivers that fail.
"""

import argparse
import random
from dataclasses import dataclass, field


@dataclass
class Node:
    name: str
    zone: str
    gpus: int


@dataclass
class StorageClass:
    kind: str                       # "disk" lives in one zone, "share" is reached from all
    wait: bool = True               # WaitForFirstConsumer (True) or Immediate (False)
    reclaim: str = "Delete"         # what happens to the volume when its claim is deleted


@dataclass
class Volume:
    name: str
    zone: str | None                # None: reached from every zone
    reclaim: str
    data: list[str] = field(default_factory=list)
    attached: set[str] = field(default_factory=set)


@dataclass
class Claim:
    name: str
    storage: StorageClass
    mode: str                       # "RWO", "RWOP" or "RWX"
    volume: str | None = None


@dataclass
class Pod:
    name: str
    claim: str
    node: str | None = None
    running: bool = False
    reason: str = ""


class Cluster:
    def __init__(self, nodes, seed=0):
        self.nodes = {node.name: node for node in nodes}
        self.rng = random.Random(seed)
        self.claims, self.volumes, self.pods = {}, {}, {}
        self.made = 0

    def provision(self, claim, zone=None):
        """The driver's part: make a volume and bind it to the claim, one to one."""
        self.made += 1
        zones = sorted({node.zone for node in self.nodes.values()})
        place = None if claim.storage.kind == "share" else zone or self.rng.choice(zones)
        volume = Volume(f"vol-{self.made}", place, claim.storage.reclaim)
        self.volumes[volume.name] = volume
        claim.volume = volume.name

    def bind(self):
        for claim in self.claims.values():
            if claim.volume is None and not claim.storage.wait:
                self.provision(claim)                       # at once, without knowing the pod

    def schedule(self):
        for pod in self.pods.values():
            if pod.node is not None:
                continue
            claim = self.claims.get(pod.claim)
            if claim is None:
                pod.reason = "claim not found"
                continue
            volume = self.volumes.get(claim.volume)
            if claim.mode == "RWOP" and any(other.claim == pod.claim and other.node
                                            for other in self.pods.values()):
                pod.reason = "another pod uses this claim"
                continue
            free = [node for node in self.nodes.values() if node.gpus > 0]
            fits = [node for node in free if volume is None or volume.zone in (None, node.zone)]
            if not fits:
                pod.reason = "no free GPU" if not free else "free GPUs are not in the volume's zone"
                continue
            node = max(fits, key=lambda n: n.gpus)          # the emptiest node, the first if equal
            node.gpus -= 1
            pod.node = node.name
            if volume is None:
                self.provision(claim, node.zone)            # the volume follows the pod

    def attach(self):
        for pod in self.pods.values():
            if pod.node is None or pod.running:
                continue
            claim = self.claims[pod.claim]
            volume = self.volumes[claim.volume]
            if claim.mode != "RWX" and volume.attached - {pod.node}:
                pod.reason = "the disk is attached to another node"
                continue
            volume.attached.add(pod.node)
            volume.data.append(pod.name)                    # each pod leaves its name in the volume
            pod.running, pod.reason = True, ""

    def settle(self, rounds=10):
        for _ in range(rounds):
            self.bind()
            self.schedule()
            self.attach()

    def delete_pod(self, name):
        pod = self.pods.pop(name)
        if pod.node is None:
            return
        self.nodes[pod.node].gpus += 1
        volume = self.volumes[self.claims[pod.claim].volume]
        if not any(p.running and p.node == pod.node and p.claim == pod.claim
                   for p in self.pods.values()):
            volume.attached.discard(pod.node)

    def delete_claim(self, name):
        if any(pod.claim == name for pod in self.pods.values()):
            raise ValueError("a pod still uses this claim")
        claim = self.claims.pop(name)
        if claim.volume and self.volumes[claim.volume].reclaim == "Delete":
            del self.volumes[claim.volume]


def scale_stateful(cluster, name, replicas, storage):
    """What a StatefulSet does: pod number i always gets claim number i. It never deletes a claim."""
    for index in range(replicas):
        claim, pod = f"data-{name}-{index}", f"{name}-{index}"
        cluster.claims.setdefault(claim, Claim(claim, storage, "RWO"))
        cluster.pods.setdefault(pod, Pod(pod, claim))
    extra = [pod for pod in cluster.pods if pod.startswith(f"{name}-")
             and int(pod.rsplit("-", 1)[1]) >= replicas]
    for pod in sorted(extra, key=lambda p: -int(p.rsplit("-", 1)[1])):
        cluster.delete_pod(pod)
    cluster.settle()


def load_seconds(size, nodes, link, source=None, disk=None, pods_per_node=1, copy_per_pod=True):
    """Seconds until every pod has its weights. Sizes in GB, speeds in GB per second.

    `source` is the speed that all nodes share, `disk` the speed of the disk that is written.
    """
    speed = min(value for value in (link, source / nodes if source else None, disk)
                if value is not None)
    return size * (pods_per_node if copy_per_pod else 1) / speed


def three_zones(gpus=(2, 2, 2)):
    return [Node(f"node-{zone}", zone, count) for zone, count in zip("abc", gpus)]


def report(title, cluster):
    print(title)
    for pod in cluster.pods.values():
        print(f"  {pod.name:9} node {pod.node or '-':7} {'running' if pod.running else 'waits: ' + pod.reason}")


def part_one():
    print("1. THREE SERVERS, ONE CLAIM")
    one_zone = [Node(f"node-{index}", "a", 1) for index in (1, 2, 3)]
    for title, nodes, storage, mode in (
            ("a disk, RWO, three nodes in one zone", one_zone, StorageClass("disk"), "RWO"),
            ("a disk, RWO, one node per zone", three_zones(), StorageClass("disk"), "RWO"),
            ("a shared file system, RWX", three_zones(), StorageClass("share"), "RWX")):
        cluster = Cluster(nodes)
        cluster.claims["weights"] = Claim("weights", storage, mode)
        for index in range(3):
            cluster.pods[f"server-{index}"] = Pod(f"server-{index}", "weights")
        cluster.settle()
        report(title, cluster)


def part_two(gpu_zones, seeds=300):
    print(f"\n2. WHEN IS THE DISK MADE? Free GPUs in {gpu_zones} of 3 zones, {seeds} seeds")
    for wait in (False, True):
        started = 0
        for seed in range(seeds):
            cluster = Cluster(three_zones([1] * gpu_zones + [0] * (3 - gpu_zones)), seed)
            cluster.claims["scratch"] = Claim("scratch", StorageClass("disk", wait=wait), "RWO")
            cluster.settle()                                # the claim is there before the pod
            cluster.pods["train"] = Pod("train", "scratch")
            cluster.settle()
            started += cluster.pods["train"].running
        print(f"  {'WaitForFirstConsumer' if wait else 'Immediate':21} pod started in {started / seeds:.0%}")


def part_three():
    print("\n3. A STATEFULSET GOES FROM 3 TO 1 AND BACK TO 3")
    cluster, storage = Cluster(three_zones()), StorageClass("disk")
    for replicas in (3, 1, 3):
        scale_stateful(cluster, "store", replicas, storage)
        print(f"  {replicas} replicas: pods {sorted(cluster.pods)}, volumes that bill: {len(cluster.volumes)}")
    for name, claim in sorted(cluster.claims.items()):
        print(f"  {name} was used by {cluster.volumes[claim.volume].data}")


def part_four():
    print("\n4. SECONDS UNTIL ALL PODS HAVE 40 GB OF WEIGHTS (example speeds)")
    slow, fast = 125 * 1024**2 / 1e9, 1000 * 1024**2 / 1e9
    print(f"  {'nodes':>5} {'bucket to memory':>17} {'bucket to slow disk':>20} "
          f"{'bucket to fast disk':>20} {'share of 2 GB/s':>16}")
    for nodes in (1, 2, 10, 40):
        print(f"  {nodes:5} {load_seconds(40, nodes, 1):17.0f} {load_seconds(40, nodes, 1, disk=slow):20.0f} "
              f"{load_seconds(40, nodes, 1, disk=fast):20.0f} {load_seconds(40, nodes, 1, source=2):16.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu-zones", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    part_one()
    part_two(args.gpu_zones)
    part_three()
    part_four()


if __name__ == "__main__":
    main()
