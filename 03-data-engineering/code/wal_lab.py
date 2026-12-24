"""Lesson 3.21: a write-ahead log and isolation. Run at full size on 23 December 2026; the lesson quotes no results.

Builds a small key-value store that survives a crash, cuts its log at every
byte, then lets two buyers meet in a toy store and in SQLite. Needs only Python.

    python code/wal_lab.py
"""
import json
import os
import sqlite3
import struct
import tempfile
import zlib
from pathlib import Path

HEADER = struct.Struct(">II")          # length of the body, CRC-32 of the body


# ---------- part 1: the log ----------

def encode(record):
    body = json.dumps(record).encode()
    return HEADER.pack(len(body), zlib.crc32(body)) + body


def read_records(data):
    """Yield (record, end position). Stop at the first record that is not whole."""
    pos = 0
    while pos + HEADER.size <= len(data):
        length, crc = HEADER.unpack_from(data, pos)
        body = data[pos + HEADER.size:pos + HEADER.size + length]
        if length == 0 or len(body) < length or zlib.crc32(body) != crc:
            return
        pos += HEADER.size + length
        yield json.loads(body), pos


def recover(data, start=None):
    """Replay committed transactions. Returns the state and the end of the last commit."""
    state, waiting, safe_end = dict(start or {}), {}, 0
    for record, end in read_records(data):
        if record["op"] == "begin":
            waiting = {}
        elif record["op"] == "set":
            waiting[record["key"]] = record["value"]
        elif record["op"] == "commit":
            state.update(waiting)
            waiting, safe_end = {}, end
    return state, safe_end


def recover_without_commits(data):
    """The mistake: apply every whole record, committed or not."""
    state = {}
    for record, _ in read_records(data):
        if record["op"] == "set":
            state[record["key"]] = record["value"]
    return state


def sync_folder(folder):
    """Make a new or renamed file name survive a power cut (Linux and macOS)."""
    if os.name == "posix":
        fd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Store:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.log_path = self.folder / "log"
        self.data_path = self.folder / "data.json"
        start = json.loads(self.data_path.read_text()) if self.data_path.exists() else {}
        log = self.log_path.read_bytes() if self.log_path.exists() else b""
        self.state, safe_end = recover(log, start)
        self.log = open(self.log_path, "ab")
        self.log.truncate(safe_end)     # drop the torn or unfinished tail
        self._sync()
        sync_folder(self.folder)

    def _sync(self):
        self.log.flush()                # from Python to the operating system
        os.fsync(self.log.fileno())     # from the operating system to the disk

    def commit(self, changes):
        """Save all the changes, or none. Returns only when they are on disk."""
        self.log.write(encode({"op": "begin"}))
        for key, value in changes.items():
            self.log.write(encode({"op": "set", "key": key, "value": value}))
        self.log.write(encode({"op": "commit"}))
        self._sync()
        self.state.update(changes)

    def checkpoint(self):
        """Write the state to the data file, then empty the log."""
        temp = self.folder / "data.tmp"
        with open(temp, "w") as f:
            json.dump(self.state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, self.data_path)   # old file or new file, never a mix
        sync_folder(self.folder)
        self.log.truncate(0)
        self._sync()

    def close(self):
        self.log.close()


def cut_everywhere(transactions):
    """Cut the log at every byte and compare each recovery with the right answer."""
    with tempfile.TemporaryDirectory() as folder:
        store = Store(folder)
        history = [(0, {})]                # (log size after the commit, state)
        for changes in transactions:
            store.commit(changes)
            history.append((store.log_path.stat().st_size, dict(store.state)))
        store.close()
        log = store.log_path.read_bytes()

    committed_states = [state for _, state in history]
    count = {"cuts": 0, "wrong": 0, "wrong when replayed twice": 0,
             "uncommitted data without the commit rule": 0}
    for cut in range(len(log) + 1):
        torn = log[:cut]
        expected = [state for size, state in history if size <= cut][-1]
        state, _ = recover(torn)
        again, _ = recover(torn, start=state)
        count["cuts"] += 1
        count["wrong"] += state != expected
        count["wrong when replayed twice"] += again != expected
        count["uncommitted data without the commit rule"] += (
            recover_without_commits(torn) not in committed_states)
    return count


# ---------- part 2: two people at once ----------

class Conflict(Exception):
    """Another transaction got there first. Start again."""


class SnapshotStore:
    """Every transaction reads the values that were committed when it began."""

    def __init__(self, values):
        self.now = 0
        self.versions = {key: [(0, value)] for key, value in values.items()}

    def begin(self):
        return {"start": self.now, "read": set(), "writes": {}}

    def read(self, tx, key):
        tx["read"].add(key)
        if key in tx["writes"]:
            return tx["writes"][key]
        return [value for time, value in self.versions[key] if time <= tx["start"]][-1]

    def commit(self, tx, check_reads=False):
        watched = set(tx["writes"]) | (tx["read"] if check_reads else set())
        for key in watched:
            if self.versions[key][-1][0] > tx["start"]:
                raise Conflict(key)
        self.now += 1
        for key, value in tx["writes"].items():
            self.versions[key].append((self.now, value))


def write_skew(check_reads):
    """Two keyholders both sign off because each sees the other on duty."""
    db = SnapshotStore({"Ada": 1, "Ben": 1})
    a, b = db.begin(), db.begin()
    for tx, me in ((a, "Ada"), (b, "Ben")):
        if db.read(tx, "Ada") + db.read(tx, "Ben") >= 2:
            tx["writes"][me] = 0
    refused = 0
    for tx in (a, b):
        try:
            db.commit(tx, check_reads)
        except Conflict:
            refused += 1
    end = db.begin()
    return {"on duty": db.read(end, "Ada") + db.read(end, "Ben"), "refused": refused}


def open_shop(path):
    """timeout=0: tell us at once when we would have to wait."""
    return sqlite3.connect(path, isolation_level=None, timeout=0)


def stock(db):
    return db.execute("SELECT on_hand FROM stock").fetchone()[0]


def two_buyers(path, method):
    """Buyer A takes 2, buyer B takes 3, from 10. Returns the final stock and B's error."""
    a, b = open_shop(path), open_shop(path)
    a.execute("PRAGMA journal_mode = WAL")
    a.execute("DROP TABLE IF EXISTS stock")
    a.execute("CREATE TABLE stock (on_hand INTEGER NOT NULL)")
    a.execute("INSERT INTO stock VALUES (10)")
    error = None

    if method == "read, then write":
        seen_a, seen_b = stock(a), stock(b)
        a.execute("UPDATE stock SET on_hand = ?", (seen_a - 2,))
        b.execute("UPDATE stock SET on_hand = ?", (seen_b - 3,))
    elif method == "one statement":
        a.execute("UPDATE stock SET on_hand = on_hand - 2 WHERE on_hand >= 2")
        b.execute("UPDATE stock SET on_hand = on_hand - 3 WHERE on_hand >= 3")
    else:                                   # "BEGIN" or "BEGIN IMMEDIATE"
        a.execute(method)
        seen_a = stock(a)
        try:
            b.execute(method)
            seen_b = stock(b)
            a.execute("UPDATE stock SET on_hand = ?", (seen_a - 2,))
            a.execute("COMMIT")
            b.execute("UPDATE stock SET on_hand = ?", (seen_b - 3,))
            b.execute("COMMIT")
        except sqlite3.OperationalError as e:
            error = str(e)
            if b.in_transaction:
                b.execute("ROLLBACK")
            if a.in_transaction:            # A still holds its turn: let it finish
                a.execute("UPDATE stock SET on_hand = ?", (seen_a - 2,))
                a.execute("COMMIT")
            b.execute("BEGIN IMMEDIATE")    # B starts again and reads again
            b.execute("UPDATE stock SET on_hand = ?", (stock(b) - 3,))
            b.execute("COMMIT")
    final = stock(a)
    a.close()
    b.close()
    return final, error


def main():
    print(cut_everywhere([{"fern": 10, "pot": 5}, {"fern": 8, "sold": 2}, {"fern": 5, "sold": 5}]))
    for check_reads in (False, True):
        print("write skew, check_reads =", check_reads, write_skew(check_reads))
    with tempfile.TemporaryDirectory() as folder:
        for method in ("read, then write", "one statement", "BEGIN", "BEGIN IMMEDIATE"):
            print(method, two_buyers(Path(folder) / "shop.db", method))


if __name__ == "__main__":
    main()
