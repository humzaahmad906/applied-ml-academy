"""The full lab has not been run yet; only the small functions were checked on toy input.

Lesson 3.24. A small table format: data files that never change, a metadata file
for each version, and one pointer that says which version is current.

    python code/snapshots_lab.py

Standard library only. The lock uses fcntl, so it needs macOS or Linux.
"""
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

STEPS = ["half a data file", "data file written", "metadata written", "pointer swapped"]


class Conflict(Exception):
    """Another writer committed first."""


def write_file(path, text):
    """Write and flush to disk, so that nothing can point at a half-written file."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


class Table:
    def __init__(self, folder, lock=True, hook=None):
        self.folder = Path(folder)
        self.lock = lock                            # False only to show the damage
        self.hook = hook or (lambda step: None)     # the lab stops the writer here
        for name in ("data", "meta"):
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        self.pointer = self.folder / "current"

    # ----- reading -----

    def metadata(self):
        """The current version: a list of snapshots, the newest last."""
        try:
            name = self.pointer.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {"snapshots": []}
        return json.loads((self.folder / name).read_text(encoding="utf-8"))

    def files(self, snapshot=None):
        """The id and the file list of one snapshot. None means the current one."""
        snapshots = self.metadata()["snapshots"]
        if snapshot is None:
            return (snapshots[-1]["id"], snapshots[-1]["files"]) if snapshots else (0, [])
        for s in snapshots:
            if s["id"] == snapshot:
                return s["id"], s["files"]
        raise KeyError(f"snapshot {snapshot} does not exist or has expired")

    def _stored(self, entry):
        with open(self.folder / entry["path"], encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def _live(self, entry):
        deleted = set(entry["deleted"])
        return [row for i, row in enumerate(self._stored(entry)) if i not in deleted]

    def read(self, snapshot=None):
        _, files = self.files(snapshot)
        return [row for entry in files for row in self._live(entry)]

    # ----- committing -----

    @contextmanager
    def _locked(self):
        if not self.lock:
            yield
            return
        with open(self.folder / "lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)           # freed when the process dies
            yield

    def _swap(self, metadata):
        """Write a new metadata file, then move the pointer in one atomic step."""
        name = f"meta/{uuid.uuid4().hex}.json"
        write_file(self.folder / name, json.dumps(metadata))
        self.hook("metadata written")
        temporary = self.folder / f"meta/{uuid.uuid4().hex}.pointer"
        write_file(temporary, name)
        os.replace(temporary, self.pointer)
        folder = os.open(self.folder, os.O_RDONLY)
        os.fsync(folder)                            # make the rename itself durable
        os.close(folder)
        self.hook("pointer swapped")

    def _commit(self, change, base=None):
        """Add a snapshot. change turns the current file list into the new one."""
        with self._locked():
            snapshots = self.metadata()["snapshots"]
            current = snapshots[-1] if snapshots else {"id": 0, "files": []}
            if base is not None and current["id"] != base:
                raise Conflict(f"built on snapshot {base}, current is {current['id']}")
            new_id = current["id"] + 1
            snapshots.append({"id": new_id, "files": change(current["files"])})
            self._swap({"snapshots": snapshots})
            return new_id

    def _write_data(self, rows):
        """Write one new data file and return its entry. No reader can see it yet."""
        path = f"data/{uuid.uuid4().hex}.jsonl"
        text = "".join(json.dumps(row) + "\n" for row in rows)
        with open(self.folder / path, "w", encoding="utf-8") as f:
            f.write(text[:len(text) // 2])
            f.flush()
            self.hook("half a data file")
            f.write(text[len(text) // 2:])
            f.flush()
            os.fsync(f.fileno())
        self.hook("data file written")
        return {"path": path, "deleted": []}

    def _retry(self, attempt):
        while True:
            try:
                return attempt()
            except Conflict:
                continue                            # read again, rebuild, try again

    # ----- writing -----

    def append(self, rows):
        added = [self._write_data(rows)] if rows else []
        return self._commit(lambda files: files + added)

    def overwrite(self, rows, where):
        """Replace the rows for which where(row) is true. Copy-on-write."""
        def attempt():
            base, files = self.files()
            kept, saved = [], list(rows)
            changed = False
            for entry in files:
                live = self._live(entry)
                stay = [row for row in live if not where(row)]
                if len(stay) == len(live):
                    kept.append(entry)              # untouched files are reused
                    continue
                if stay:
                    kept.append(self._write_data(stay))
                changed = True
            if saved:
                kept.append(self._write_data(saved))
            if not changed and not saved:
                return base
            return self._commit(lambda _: kept, base=base)
        return self._retry(attempt)

    def delete(self, where):
        """Merge-on-read: write down which positions are gone, copy nothing."""
        def attempt():
            base, files = self.files()
            marked = []
            for entry in files:
                gone = set(entry["deleted"])
                gone |= {i for i, row in enumerate(self._stored(entry)) if where(row)}
                marked.append({**entry, "deleted": sorted(gone)})
            return base if marked == files else self._commit(lambda _: marked, base=base)
        return self._retry(attempt)

    # ----- looking after the table -----

    def compact(self):
        """Rewrite all live rows into one file, without the deleted ones."""
        def attempt():
            base, files = self.files()
            rows = [row for entry in files for row in self._live(entry)]
            new = [self._write_data(rows)] if rows else []
            return self._commit(lambda _: new, base=base)
        return self._retry(attempt)

    def expire(self, keep=1):
        """Forget all but the last snapshots, then remove files only they used."""
        def used(snapshots):
            return {entry["path"] for s in snapshots for entry in s["files"]}

        if keep < 1:
            raise ValueError("the current snapshot cannot expire")
        with self._locked():
            snapshots = self.metadata()["snapshots"]
            kept = snapshots[-keep:]
            self._swap({"snapshots": kept})
        removed = used(snapshots) - used(kept)
        for path in removed:
            (self.folder / path).unlink(missing_ok=True)
        return len(removed)

    def remove_orphans(self, older_than_s=3 * 24 * 3600):
        """Remove files that no snapshot mentions and that are old enough."""
        with self._locked():
            known = {e["path"] for s in self.metadata()["snapshots"] for e in s["files"]}
            if self.pointer.exists():
                known.add(self.pointer.read_text(encoding="utf-8"))
            limit, removed = time.time() - older_than_s, 0
            for folder in ("data", "meta"):
                for path in (self.folder / folder).iterdir():
                    name = f"{folder}/{path.name}"
                    if name not in known and path.stat().st_mtime <= limit:
                        path.unlink()
                        removed += 1
        return removed


def files_containing(folder, text):
    """Search every byte on disk, whatever the metadata says."""
    return [str(p.relative_to(folder)) for p in sorted(Path(folder).rglob("*"))
            if p.is_file() and text.encode() in p.read_bytes()]


# ---------- The lab ----------

def rows_between(first, last):
    return [{"order_id": i, "email": f"person{i}@example.com"} for i in range(first, last + 1)]


def run_writer(*args):
    return subprocess.Popen([sys.executable, __file__, *map(str, args)])


def writer(folder, first, count, stop_at):
    """Runs in its own process: one row per commit, or die at a named step."""
    def hook(step):
        if step == stop_at:
            os._exit(9)                             # no cleanup, like a power cut
    table = Table(folder, hook=hook)
    for i in range(first, first + count):
        table.append(rows_between(i, i))


def kill_lab():
    for step in STEPS:
        with tempfile.TemporaryDirectory() as folder:
            table = Table(folder)
            table.append(rows_between(1, 100))
            before = table.read()
            run_writer(folder, 101, 1, step).wait()
            after = table.read()
            if after not in (before, before + rows_between(101, 101)):
                raise AssertionError(f"a reader sees half a write after: {step}")
            state = "new" if len(after) > len(before) else "old"
            print(f"stopped at '{step}': readers see the {state} table,",
                  "orphans removed:", table.remove_orphans(older_than_s=0))


def race_lab(commits=20):
    with tempfile.TemporaryDirectory() as folder:
        def other_writer_commits(step):
            if step == "metadata written":
                Table(folder, lock=False).append(rows_between(2, 2))

        Table(folder, lock=False, hook=other_writer_commits).append(rows_between(1, 1))
        print("without the lock, order ids:", [r["order_id"] for r in Table(folder).read()])

    with tempfile.TemporaryDirectory() as folder:
        writers = [run_writer(folder, first, commits, "never") for first in (1, 1001)]
        if any(w.wait() for w in writers):
            raise RuntimeError("a writer failed")
        table = Table(folder)
        print("with the lock, rows:", len(table.read()), "wanted:", 2 * commits,
              "last snapshot:", table.files()[0])


def privacy_lab():
    with tempfile.TemporaryDirectory() as folder:
        table, secret = Table(folder), "person150@example.com"
        table.append(rows_between(1, 100))
        table.append(rows_between(101, 200))
        table.delete(lambda row: row["order_id"] == 150)
        for name, action in (("delete", None), ("expire", table.expire),
                             ("compact", table.compact), ("expire again", table.expire)):
            if action:
                action()
            print(f"after {name}: rows {len(table.read())},",
                  "files that still hold the person:", files_containing(folder, secret))


def main():
    if len(sys.argv) == 5:
        folder, first, count, stop_at = sys.argv[1:]
        writer(folder, int(first), int(count), stop_at)
        return
    kill_lab()
    race_lab()
    privacy_lab()


if __name__ == "__main__":
    main()
