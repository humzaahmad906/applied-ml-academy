"""The data file, shared by many requests in one process. Not run yet."""

import threading
from collections.abc import Iterator
from pathlib import Path

from spendlog.core import Entry, append_entry, read_entries

CHUNK = 64 * 1024  # bytes


class KeyReused(Exception):
    """The same idempotency key came with a different entry."""


class Store:
    """Every use of the file goes through one lock. This protects one process, not two."""

    def __init__(self, path: Path, remember: int = 10_000) -> None:
        self.path = path
        self.remember = remember
        self._lock = threading.Lock()
        self._done: dict[str, Entry] = {}  # idempotency key -> the entry it stored

    def open(self) -> int:
        """Create the file if needed and read all of it once. Return the number of entries."""
        self.path.touch(exist_ok=True)
        return len(self.snapshot())

    def snapshot(self) -> list[Entry]:
        """Return all entries as they are at this moment."""
        with self._lock:
            return list(read_entries(self.path))

    def add(self, entry: Entry, key: str | None = None) -> None:
        """Store the entry. If this key has stored it before, do nothing."""
        with self._lock:
            if key is not None and key in self._done:
                if self._done[key] != entry:
                    raise KeyReused
                return
            append_entry(self.path, entry)
            if key is not None:
                self._done[key] = entry
                if len(self._done) > self.remember:
                    del self._done[next(iter(self._done))]  # forget the oldest

    def export(self) -> Iterator[bytes]:
        """Return the file in pieces, as long as it is now. Later entries are not included."""
        with self._lock:
            size = self.path.stat().st_size
        return self._pieces(size)

    def _pieces(self, left: int) -> Iterator[bytes]:
        with open(self.path, "rb") as file:
            while left > 0:
                piece = file.read(min(left, CHUNK))
                if not piece:
                    return
                left -= len(piece)
                yield piece
