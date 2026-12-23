"""Linux permission checks and signals (lesson 9.1). The labs in this script have not been run yet.

    python code/permissions_lab.py walk                 # decide six cases on toy files
    python code/permissions_lab.py work state.json      # a worker that you stop with signals
"""

import argparse
import json
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path

BITS = {"r": 4, "w": 2, "x": 1}


@dataclass(frozen=True)
class Inode:
    """The few facts about a file or directory that the check needs."""

    name: str
    owner: int
    group: int
    mode: int              # for example 0o640
    is_dir: bool = False


def apply_umask(requested: int, umask: int) -> int:
    """Switch off, in the requested mode, every bit that is set in the umask."""
    return requested & ~umask


def class_bits(uid: int, gids: set[int], node: Inode) -> tuple[str, int]:
    """Return the ONE class that counts for this user, and its three bits."""
    if uid == node.owner:
        return "owner", (node.mode >> 6) & 7
    if node.group in gids:
        return "group", (node.mode >> 3) & 7
    return "other", node.mode & 7


def refusal(uid: int, gids: set[int], node: Inode, want: str) -> str | None:
    """Return why this one inode refuses the letters in `want`, or None if it allows them."""
    if uid == 0:
        any_x = node.is_dir or node.mode & 0o111
        if "x" in want and not any_x:
            return f"{node.name}: not even root may execute a file without any x bit"
        return None
    who, bits = class_bits(uid, gids, node)
    missing = "".join(letter for letter in want if not bits & BITS[letter])
    if missing:
        return f"{node.name}: {who} class of mode {node.mode:03o} lacks {missing}"
    return None


def first_refusal(uid: int, gids: set[int], path_entries: list[Inode], want: str) -> str | None:
    """Walk the path from / to the target and return the first refusal, or None."""
    *parents, target = path_entries
    for directory in parents:
        reason = refusal(uid, gids, directory, "x")
        if reason:
            return reason
    return refusal(uid, gids, target, want)


def can_access(uid: int, gids: set[int], path_entries: list[Inode], want: str) -> bool:
    """True if this user may do everything in `want` (such as "r" or "rw") to the last entry."""
    return first_refusal(uid, gids, path_entries, want) is None


def walk_demo() -> None:
    maya, trainer, data_group = 1000, 1001, 2000
    root = Inode("/", 0, 0, 0o755, True)
    home = Inode("home", 0, 0, 0o755, True)
    closed = Inode("maya", maya, maya, 0o700, True)
    shared = Inode("maya", maya, data_group, 0o710, True)
    data = Inode("data", maya, data_group, 0o755, True)
    train = Inode("train.csv", maya, data_group, 0o644)
    odd = Inode("odd.csv", maya, data_group, 0o477)
    cases = [
        ("trainer reads, home is 700", trainer, {trainer}, [root, home, closed, data, train], "r"),
        ("trainer reads, in the group, home is 710", trainer, {trainer, data_group}, [root, home, shared, data, train], "r"),
        ("trainer lists that home", trainer, {trainer, data_group}, [root, home, shared], "r"),
        ("maya writes to mode 477", maya, {maya}, [root, home, closed, data, odd], "w"),
        ("root reads through 700", 0, {0}, [root, home, closed, data, train], "r"),
        ("root executes mode 644", 0, {0}, [root, home, closed, data, train], "x"),
    ]
    for title, uid, gids, path, want in cases:
        print(f"{title}: {first_refusal(uid, gids, path, want) or 'allowed'}")


def save_state(path: Path, done: int) -> None:
    """Write to a temporary name first, so that a kill never leaves half a file."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump({"done": done}, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def load_state(path: Path) -> int:
    if not path.exists():
        return 0
    return json.loads(path.read_text(encoding="utf-8"))["done"]


def work(path: Path, total: int, seconds: float, every: int) -> int:
    """Do `total` slow steps. SIGTERM or SIGINT: finish the step, save, stop."""
    received: list[int] = []

    def remember(signum, frame):
        received.append(signum)        # do as little as possible inside a handler

    signal.signal(signal.SIGTERM, remember)
    signal.signal(signal.SIGINT, remember)

    done = load_state(path)
    print(f"process {os.getpid()} starts at step {done}", flush=True)
    while done < total and not received:
        time.sleep(seconds)            # stands for one step of real work
        done += 1
        print(f"step {done}", flush=True)
        if done % every == 0:
            save_state(path, done)
    save_state(path, done)
    if done < total:
        print(f"signal {received[0]}: saved at step {done}", flush=True)
        return 128 + received[0]
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("walk")
    worker = commands.add_parser("work")
    worker.add_argument("state", type=Path)
    worker.add_argument("--total", type=int, default=100)
    worker.add_argument("--seconds", type=float, default=1.0)
    worker.add_argument("--every", type=int, default=10)
    args = parser.parse_args()
    if args.command == "walk":
        walk_demo()
        return 0
    return work(args.state, args.total, args.seconds, args.every)


if __name__ == "__main__":
    raise SystemExit(main())
