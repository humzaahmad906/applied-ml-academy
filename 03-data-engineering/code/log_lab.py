"""Lab for lesson 3.37: a partitioned log, and a consumer that crashes. Run at full size on 23 December 2026.

The lesson quotes no result of it. Standard library only.

    python code/log_lab.py
"""
import json
import os
import random
import sqlite3
import tempfile
import zlib
from collections import Counter
from pathlib import Path

DESIGNS = ("save_first", "save_after", "together", "by_id")


# ---------- 1. The log ----------
def partition_for(key, partitions):
    """The same key always gives the same partition. Python's own hash() changes between runs."""
    return zlib.crc32(str(key).encode()) % partitions


class Log:
    """One file per partition, one JSON line per record. A record's offset is its line number."""

    def __init__(self, folder, partitions):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.partitions = partitions
        found = len(list(self.folder.glob("p*.log")))
        if found not in (0, partitions):
            raise ValueError(f"this log was made with {found} partitions")
        self.starts = [self._open(p) for p in range(partitions)]

    def _path(self, partition):
        return self.folder / f"p{partition}.log"

    def _open(self, partition):
        """Find where each record starts, and cut off a last line that was only half written."""
        path = self._path(partition)
        path.touch()
        data = path.read_bytes()
        whole = data.rfind(b"\n") + 1
        if whole < len(data):
            os.truncate(path, whole)
        starts, position = [], 0
        for line in data[:whole].splitlines(keepends=True):
            starts.append(position)
            position += len(line)
        return starts

    def append(self, key, value):
        partition = partition_for(key, self.partitions)
        line = json.dumps({"key": key, "value": value}).encode() + b"\n"
        with self._path(partition).open("ab") as f:
            start = f.tell()
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self.starts[partition].append(start)
        return partition, len(self.starts[partition]) - 1

    def read(self, partition, offset, limit=100):
        """Return up to `limit` records from `offset` on. Reading changes nothing."""
        starts = self.starts[partition][offset:offset + limit]
        if not starts:
            return []
        with self._path(partition).open("rb") as f:
            f.seek(starts[0])
            return [json.loads(f.readline()) for _ in starts]

    def end(self, partition):
        """The offset that the next record will get."""
        return len(self.starts[partition])


# ---------- 2. Where each group is ----------
def open_db(path):
    db = sqlite3.connect(path, isolation_level=None)       # we write BEGIN and COMMIT ourselves
    db.execute("PRAGMA synchronous = OFF")                 # lab only: we crash the program, not the machine
    db.execute("CREATE TABLE IF NOT EXISTS marks (grp TEXT, part INTEGER, next INTEGER, PRIMARY KEY (grp, part))")
    db.execute("CREATE TABLE IF NOT EXISTS total (one INTEGER PRIMARY KEY CHECK (one = 1), value INTEGER)")
    db.execute("CREATE TABLE IF NOT EXISTS seen (event_id INTEGER PRIMARY KEY)")
    db.execute("INSERT OR IGNORE INTO total VALUES (1, 0)")
    return db


def position(db, group, partition):
    db.execute("INSERT OR IGNORE INTO marks VALUES (?, ?, 0)", (group, partition))
    return db.execute("SELECT next FROM marks WHERE grp = ? AND part = ?", (group, partition)).fetchone()[0]


def save_position(db, group, partition, old, new):
    """Move the mark, but only if nobody else has moved it since we read it."""
    changed = db.execute("UPDATE marks SET next = ? WHERE grp = ? AND part = ? AND next = ?",
                         (new, group, partition, old)).rowcount
    if changed != 1:
        raise RuntimeError("another consumer has taken this partition")


def lag(log, db, group):
    return sum(log.end(p) - position(db, group, p) for p in range(log.partitions))


def members_for(partitions, members):
    """Share the partitions among the members of one group. Spare members get nothing."""
    shares = {m: [] for m in range(members)}
    for p in range(partitions):
        shares[p % members].append(p)
    return shares


# ---------- 3. A consumer that can crash ----------
class Crash(Exception):
    """Stands in for a killed process."""


class Steps:
    """Counts the writes, and crashes just before number `crash_before`."""

    def __init__(self, crash_before=None):
        self.count, self.crash_before = 0, crash_before

    def __call__(self):
        if self.count == self.crash_before:
            raise Crash
        self.count += 1


def add(out, record):
    out.execute("UPDATE total SET value = value + ?", (record["value"]["value"],))


def add_once(out, record, step):
    """Remember the id and add the value in one transaction. A known id is skipped."""
    out.execute("BEGIN")
    new = out.execute("INSERT OR IGNORE INTO seen VALUES (?)", (record["value"]["event_id"],)).rowcount
    if new:
        step()
        add(out, record)
    step()
    out.execute("COMMIT")


def consume(log, out, marks, design, batch, step, group="sums"):
    """Add up every value in the log. `out` holds the total, `marks` the positions."""
    if design == "together":
        marks = out                                        # one database, so one transaction can cover both
    for p in range(log.partitions):
        while True:
            start = position(marks, group, p)
            records = log.read(p, start, batch)
            if not records:
                break
            after = start + len(records)
            if design == "save_first":
                step()
                save_position(marks, group, p, start, after)
                for r in records:
                    step()
                    add(out, r)
            elif design == "together":
                out.execute("BEGIN")
                for r in records:
                    step()
                    add(out, r)
                step()
                save_position(marks, group, p, start, after)
                step()
                out.execute("COMMIT")
            else:                                          # save_after and by_id
                for r in records:
                    if design == "by_id":
                        add_once(out, r, step)
                    else:
                        step()
                        add(out, r)
                step()
                save_position(marks, group, p, start, after)


def attempt(log, folder, design, batch, crash_before=None):
    """One run of the program: open, work, and close even after a crash. Returns the steps taken."""
    out, marks = open_db(folder / "out.db"), open_db(folder / "marks.db")
    step = Steps(crash_before)
    try:
        consume(log, out, marks, design, batch, step)
    finally:
        out.close()                                        # closing drops an open transaction
        marks.close()
    return step.count


def total_after_crash(log, design, batch, crash_before):
    """Crash once, start again, and return the total that is left."""
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        try:
            attempt(log, folder, design, batch, crash_before)
        except Crash:
            pass
        attempt(log, folder, design, batch)
        out = open_db(folder / "out.db")
        value = out.execute("SELECT value FROM total").fetchone()[0]
        out.close()
        return value


# ---------- 4. The experiments ----------
def make_scans(n=60, seed=7):
    """Scans of parcels: an id, an order, and how many parcels were scanned."""
    rng = random.Random(seed)
    return [{"event_id": i, "order_id": rng.randrange(1, 21), "value": rng.randrange(1, 5)} for i in range(1, n + 1)]


def crash_everywhere(log, truth, batch=5):
    """Crash each design before each of its writes, and count how the total ends."""
    for design in DESIGNS:
        with tempfile.TemporaryDirectory() as name:
            steps = attempt(log, Path(name), design, batch)
        ends = Counter()
        for n in range(steps):
            total = total_after_crash(log, design, batch, n)
            ends["low" if total < truth else "high" if total > truth else "exact"] += 1
        print(f"{design:11} crashes {steps:4}  low {ends['low']:4}  exact {ends['exact']:4}  high {ends['high']:4}")


def hot_key(n=1000, share=0.4, seed=7):
    """One key sends `share` of all records. Print the fullest partition for several sizes."""
    rng = random.Random(seed)
    keys = ["reseller" if rng.random() < share else f"customer {rng.randrange(500)}" for _ in range(n)]
    for partitions in (4, 8, 16, 32):
        counts = Counter(partition_for(k, partitions) for k in keys)
        print(f"{partitions:3} partitions: fullest holds {max(counts.values())} of {n}, equal share {n / partitions:.0f}")


def main():
    scans = make_scans()
    truth = sum(s["value"] for s in scans)
    for title, sent in [("each scan sent once", scans), ("scan 30 sent twice", scans[:30] + scans[29:])]:
        with tempfile.TemporaryDirectory() as folder:
            log = Log(folder, partitions=3)
            for scan in sent:
                log.append(scan["order_id"], scan)
            print(f"\n{title}, true total {truth}")
            crash_everywhere(log, truth)
    print("\none busy key")
    hot_key()


if __name__ == "__main__":
    main()
