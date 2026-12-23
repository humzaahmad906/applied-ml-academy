"""Follow one connection through a small cloud network (lesson 9.10).

The full script has not been run as a lab yet; its functions were tried on the toy network below.
It is a model on paper: it sends no packet and calls no cloud.

    python code/vpc_lab.py            # one job, one bucket, one queue, seven networks
    python code/vpc_lab.py plan       # cut a block into subnets and count usable addresses
"""

import argparse
import copy
import ipaddress

from network_lab import contains, route

ANYWHERE = "0.0.0.0/0"
RESERVED = {"AWS": 5, "Azure": 5, "Google Cloud": 4}     # addresses the cloud keeps in each subnet
REPLY_PORTS = (32768, 61000)                             # where many Linux clients expect answers


def plan(block: str, prefix: int, reserved: int) -> list[tuple[str, int]]:
    """Cut a block into equal subnets. Return each subnet with its usable addresses."""
    subnets = ipaddress.ip_network(block).subnets(new_prefix=prefix)
    return [(str(subnet), subnet.num_addresses - reserved) for subnet in subnets]


def resolve(name: str, network: dict) -> str | None:
    """Name to address. A private name wins over the public one, as inside a cloud network."""
    if name in network["hosts"]:
        return network["hosts"][name]["address"]
    return network["private_names"].get(name) or network["public_names"].get(name)


def host_at(address: str, network: dict) -> dict | None:
    return next((host for host in network["hosts"].values() if host["address"] == address), None)


def group_allows(host: dict, direction: str, address: str, port: int, network: dict) -> bool:
    """Security groups only allow. One matching rule in any group of the host is enough."""
    other = host_at(address, network)
    for group in host["groups"]:
        for peer, low, high in network["groups"][group][direction]:
            if peer in network["groups"]:
                matches = other is not None and peer in other["groups"]
            else:
                matches = contains(peer, address)
            if matches and low <= port <= high:
                return True
    return False


def acl_allows(subnet: dict, direction: str, address: str, port: int) -> bool:
    """A subnet's list is read by rule number. The first match decides. No match means deny."""
    rules = subnet.get(direction, [(100, "allow", ANYWHERE, 0, 65535)])
    for _, decision, block, low, high in sorted(rules):
        if contains(block, address) and low <= port <= high:
            return decision == "allow"
    return False


def can_connect(source: str, target: str, port: int, network: dict) -> tuple[bool, str]:
    """Return (True, path) or (False, the first thing that blocks the connection)."""
    src = network["hosts"][source]
    home = network["subnets"][src["subnet"]]
    address = resolve(target, network)
    if address is None:
        return False, f"name: nobody knows {target}"
    dst = host_at(address, network)
    away = network["subnets"][dst["subnet"]] if dst else None

    if not group_allows(src, "out", address, port, network):
        return False, f"group of {source}: no outbound rule for {address}:{port}"
    if away is not home and not acl_allows(home, "acl_out", address, port):
        return False, f"subnet list of {src['subnet']}: outbound {address}:{port} denied"

    hop = route(address, home["routes"])
    if hop is None:
        return False, f"route: {src['subnet']} has no route to {address}"
    if hop == "local" and dst is None:
        return False, f"route: {address} is local, but nobody has this address"
    if hop == "internet" and not src.get("public"):
        return False, f"route: goes to the internet gateway, but {source} has no public address"
    if hop == "nat":
        nat_routes = network["subnets"][network["nat_subnet"]]["routes"]
        if route(address, nat_routes) != "internet":
            return False, f"route: the NAT gateway sits in {network['nat_subnet']}, which has no way out"

    if dst:
        if away is not home and not acl_allows(away, "acl_in", src["address"], port):
            return False, f"subnet list of {dst['subnet']}: inbound port {port} denied"
        if not group_allows(dst, "in", src["address"], port, network):
            return False, f"group of {target}: no inbound rule for {source} on port {port}"

    # The answer. Groups remember the connection, the subnet lists do not. We test both ends of the range.
    if away is not home:
        for reply in REPLY_PORTS:
            if away and not acl_allows(away, "acl_out", src["address"], reply):
                return False, f"subnet list of {dst['subnet']}: the answer to port {reply} is denied"
            if not acl_allows(home, "acl_in", address, reply):
                return False, f"subnet list of {src['subnet']}: the answer to port {reply} is denied"
    return True, f"{source} -> {hop} -> {address}:{port}"


# A toy network. 198.51.100.0/24 and 203.0.113.0/24 are reserved for examples; here they play
# the public addresses of the storage service and of everything else.
STORAGE = "198.51.100.0/24"
BASE = {
    "subnets": {
        "public": {"block": "10.0.0.0/26", "routes": [("10.0.0.0/24", "local"), (ANYWHERE, "internet")]},
        "private": {"block": "10.0.0.64/26", "routes": [("10.0.0.0/24", "local")]},
    },
    "nat_subnet": "public",
    "groups": {
        "job": {"in": [], "out": [(ANYWHERE, 0, 65535)]},
        "endpoint": {"in": [("job", 443, 443)], "out": []},
    },
    "hosts": {"job": {"address": "10.0.0.70", "subnet": "private", "groups": ["job"]}},
    "private_names": {},
    "public_names": {"bucket": "198.51.100.10", "queue": "203.0.113.20", "packages": "203.0.113.30"},
}


def stages() -> list[tuple[str, dict]]:
    """The same network, changed one step at a time."""
    nat = copy.deepcopy(BASE)
    nat["subnets"]["private"]["routes"].append((ANYWHERE, "nat"))

    gateway = copy.deepcopy(BASE)
    gateway["subnets"]["private"]["routes"].append((STORAGE, "storage endpoint"))

    both = copy.deepcopy(nat)
    both["subnets"]["private"]["routes"].append((STORAGE, "storage endpoint"))

    no_dns = copy.deepcopy(gateway)
    no_dns["hosts"]["queue-endpoint"] = {"address": "10.0.0.80", "subnet": "private", "groups": ["endpoint"]}

    with_dns = copy.deepcopy(no_dns)
    with_dns["private_names"]["queue"] = "10.0.0.80"

    closed = copy.deepcopy(with_dns)
    closed["groups"]["endpoint"]["in"] = []

    return [
        ("1. private subnet, nothing else", BASE),
        ("2. plus a NAT gateway", nat),
        ("3. storage endpoint, no NAT", gateway),
        ("4. storage endpoint and NAT", both),
        ("5. as 3, queue endpoint without private DNS", no_dns),
        ("6. as 5, with private DNS", with_dns),
        ("7. as 6, endpoint group lets nobody in", closed),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", choices=["trace", "plan"], default="trace")
    parser.add_argument("--block", default="10.0.0.0/24")
    parser.add_argument("--prefix", type=int, default=26)
    args = parser.parse_args()
    if args.command == "plan":
        for cloud, reserved in RESERVED.items():
            print(cloud)
            for subnet, usable in plan(args.block, args.prefix, reserved):
                print(f"  {subnet:<18} {usable} usable")
        return
    for title, network in stages():
        print(title)
        for target in ("bucket", "queue", "packages"):
            is_open, why = can_connect("job", target, 443, network)
            print(f"  {target:<9} {'open   ' if is_open else 'blocked'} {why}")


if __name__ == "__main__":
    main()
