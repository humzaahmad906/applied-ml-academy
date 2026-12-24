"""Send only what changed: fixed blocks against a rolling checksum (lesson 9.3). Not run in full yet.

    python code/sync_lab.py
"""

import hashlib
import random

M = 1 << 16
Delta = list[int | bytes]        # an int means "copy old block number n", bytes are new data


def strong(block: bytes) -> bytes:
    return hashlib.sha256(block).digest()


def fixed_delta(old: bytes, new: bytes, size: int) -> Delta:
    """Compare block n of the new file with block n of the old file, and nothing else."""
    old_hashes = [strong(old[i:i + size]) for i in range(0, len(old), size)]
    delta: Delta = []
    for n, start in enumerate(range(0, len(new), size)):
        block = new[start:start + size]
        same = n < len(old_hashes) and strong(block) == old_hashes[n]
        delta.append(n if same else block)
    return delta


def weak(block: bytes) -> tuple[int, int]:
    """Two sums: a is the plain sum, b counts earlier bytes more often."""
    size = len(block)
    a = sum(block) % M
    b = sum((size - i) * byte for i, byte in enumerate(block)) % M
    return a, b


def roll(a: int, b: int, leaving: int, entering: int, size: int) -> tuple[int, int]:
    """Move the window by one byte without adding everything up again."""
    a = (a - leaving + entering) % M
    b = (b - size * leaving + a) % M
    return a, b


def rolling_delta(old: bytes, new: bytes, size: int) -> Delta:
    """Look for the old blocks at EVERY position of the new file, as rsync does."""
    known: dict[tuple[int, int], dict[bytes, int]] = {}
    for n in range(len(old) // size):              # full blocks only
        block = old[n * size:(n + 1) * size]
        known.setdefault(weak(block), {}).setdefault(strong(block), n)

    delta: Delta = []
    literal = bytearray()
    position = 0
    sums = weak(new[:size]) if len(new) >= size else None
    while sums is not None:
        candidates = known.get(sums)
        # The strong hash is slow, so we only ask for it when the weak sums agree.
        found = candidates.get(strong(new[position:position + size])) if candidates else None
        if found is not None:
            if literal:
                delta.append(bytes(literal))
                literal.clear()
            delta.append(found)
            position += size
            window = new[position:position + size]
            sums = weak(window) if len(window) == size else None
        else:
            literal.append(new[position])
            if position + size < len(new):
                sums = roll(*sums, new[position], new[position + size], size)
            else:
                sums = None
            position += 1
    literal.extend(new[position:])
    if literal:
        delta.append(bytes(literal))
    return delta


def rebuild(old: bytes, delta: Delta, size: int) -> bytes:
    """What the receiver does with its old file and the delta."""
    return b"".join(old[p * size:(p + 1) * size] if isinstance(p, int) else p for p in delta)


def bytes_sent(delta: Delta) -> int:
    """New data only. A real tool also sends the checksums and block numbers."""
    return sum(len(part) for part in delta if isinstance(part, bytes))


def main() -> None:
    size = 1024
    old = random.Random(0).randbytes(256 * size)
    middle = len(old) // 2
    changes = {
        "nothing changed": old,
        "one byte changed in the middle": old[:middle] + bytes([old[middle] ^ 1]) + old[middle + 1:],
        "100 bytes added at the end": old + b"x" * 100,
        "one byte inserted at the front": b"x" + old,
    }
    for title, new in changes.items():
        for name, method in (("fixed", fixed_delta), ("rolling", rolling_delta)):
            delta = method(old, new, size)
            if rebuild(old, delta, size) != new:
                raise RuntimeError(f"{name} did not rebuild the file: {title}")
            print(f"{title}, {name} blocks: {bytes_sent(delta):,} of {len(new):,} bytes sent")


if __name__ == "__main__":
    main()
