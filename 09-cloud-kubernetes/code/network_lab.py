"""Routing, a DNS cache and a connection probe (lesson 9.3). The labs in this script have not been run yet.

    python code/network_lab.py route                          # our routing against ipaddress
    python code/network_lab.py probe 10.0.1.77 8000           # name the layer that fails
    python code/network_lab.py probe model.internal 8443 --tls
"""

import argparse
import ipaddress
import random
import socket
import ssl
from collections.abc import Callable

Table = list[tuple[str, str]]        # (block in CIDR form, where to send it)


def to_int(address: str) -> int:
    """Turn four numbers such as 10.0.1.77 into one number of 32 bits."""
    parts = [int(part) for part in address.split(".")]
    if len(parts) != 4 or not all(0 <= part <= 255 for part in parts):
        raise ValueError(f"not an IPv4 address: {address}")
    value = 0
    for part in parts:
        value = (value << 8) | part
    return value


def mask(length: int) -> int:
    """A number of 32 bits that starts with `length` ones."""
    if not 0 <= length <= 32:
        raise ValueError(f"not a prefix length: {length}")
    return (0xFFFFFFFF << (32 - length)) & 0xFFFFFFFF


def contains(block: str, address: str) -> bool:
    network, length = block.split("/")
    m = mask(int(length))
    return to_int(address) & m == to_int(network) & m


def route(address: str, table: Table) -> str | None:
    """Return the target of the most specific block that holds the address, or None."""
    matches = [(int(block.split("/")[1]), target) for block, target in table if contains(block, address)]
    return max(matches, key=lambda match: match[0])[1] if matches else None


def route_with_library(address: str, table: Table) -> str | None:
    """The same rule, written with Python's own module, as an independent check."""
    ip = ipaddress.ip_address(address)
    networks = [(ipaddress.ip_network(block, strict=False), target) for block, target in table]
    matches = [(network.prefixlen, target) for network, target in networks if ip in network]
    return max(matches, key=lambda match: match[0])[1] if matches else None


def check_route(rounds: int = 20_000, seed: int = 0) -> None:
    """Random addresses near random blocks. Any difference raises an error."""
    rng = random.Random(seed)
    for _ in range(rounds):
        base = rng.getrandbits(32)
        lengths = rng.sample(range(33), 5)
        table = [(f"{ipaddress.ip_address(base)}/{length}", f"target-{length}") for length in lengths]
        address = str(ipaddress.ip_address(base ^ (1 << rng.randrange(32))))
        ours, theirs = route(address, table), route_with_library(address, table)
        if ours != theirs:
            raise RuntimeError(f"{address} in {table}: {ours} against {theirs}")


class DnsCache:
    """Remember answers until their time to live runs out. The clock is passed in."""

    def __init__(self, lookup: Callable[[str], tuple[str, float]]):
        self.lookup = lookup                                  # name -> (address, ttl in seconds)
        self.answers: dict[str, tuple[str, float]] = {}       # name -> (address, expires at)

    def get(self, name: str, now: float) -> str:
        if name in self.answers:
            address, expires = self.answers[name]
            if now < expires:
                return address
        address, ttl = self.lookup(name)
        self.answers[name] = (address, now + ttl)
        return address


def probe(host: str, port: int, use_tls: bool = False, timeout: float = 5.0) -> str:
    """Try name, connection and TLS in order. Say which one failed, and how."""
    try:
        address = socket.getaddrinfo(host, port, family=socket.AF_INET, type=socket.SOCK_STREAM)[0][4]
    except socket.gaierror as error:
        return f"NAME: {error.strerror}"
    try:
        connection = socket.create_connection(address, timeout=timeout)
    except ConnectionRefusedError:
        return f"PORT: {address[0]} answered, and refused port {port}"
    except TimeoutError:
        return f"SILENCE: no answer from {address[0]} in {timeout:g} s"
    except OSError as error:
        return f"ROUTE: {error.strerror}"
    with connection:
        if not use_tls:
            return f"OPEN: a program accepts connections at {address[0]}:{port}"
        try:
            with ssl.create_default_context().wrap_socket(connection, server_hostname=host) as secure:
                return f"TLS OK: {secure.version()}"
        except ssl.SSLCertVerificationError as error:
            return f"CERTIFICATE: {error.verify_message}"
        except OSError as error:           # ssl.SSLError is a kind of OSError
            return f"TLS: {error}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("route")
    prober = commands.add_parser("probe")
    prober.add_argument("host")
    prober.add_argument("port", type=int)
    prober.add_argument("--tls", action="store_true")
    prober.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()
    if args.command == "probe":
        print(probe(args.host, args.port, args.tls, args.timeout))
        return
    table = [("10.0.0.0/16", "local"), ("10.0.1.64/26", "gpu-firewall"), ("0.0.0.0/0", "internet")]
    for address in ("10.0.1.77", "10.0.1.130", "8.8.8.8"):
        print(f"{address} goes to {route(address, table)}")
    check_route()
    print("our routing agrees with ipaddress")


if __name__ == "__main__":
    main()
