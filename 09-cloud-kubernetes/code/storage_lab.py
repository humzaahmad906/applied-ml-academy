"""A small object store, a loading model, and a test of files against shards (lesson 9.14).

Not run as a lab yet. The store and the model were tried on toy input. The commands `make`, `bench`
and `empty` talk to Amazon S3, cost money, and have never been run.

    python code/storage_lab.py model                                # loading time on paper
    python code/storage_lab.py store                                # two writers, one object
    python code/storage_lab.py make  --bucket NAME                  # upload the same samples twice
    python code/storage_lab.py bench --bucket NAME --cache /tmp/c   # time both forms
    python code/storage_lab.py empty --bucket NAME                  # delete EVERYTHING in the bucket
"""

import argparse
import hashlib
import io
import json
import os
import random
import tarfile
import tempfile
import threading
import time
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


# --- 1. The loading model ---------------------------------------------------------------------

def load_seconds(total_bytes: float, object_bytes: float, latency: float, parallel: int,
                 bandwidth: float) -> tuple[float, float]:
    """Return (seconds of waiting, seconds of transfer) to read everything once."""
    objects = total_bytes / object_bytes
    return objects * latency / min(parallel, objects), total_bytes / bandwidth


def balance_size(latency: float, parallel: int, bandwidth: float) -> float:
    """The object size at which waiting and transfer take the same time."""
    return latency * bandwidth / parallel


# --- 2. An object store on disk -----------------------------------------------------------------

class PreconditionFailed(Exception):
    """The object is not in the state that the writer expected (HTTP 412)."""


class ObjectStore:
    """Whole objects under flat keys, with ETags, versions, conditions and multipart uploads.

    One process only: the lock is a thread lock. A real store does this across many machines.
    """

    def __init__(self, root: str, versioning: bool = False):
        self.root, self.versioning = Path(root), versioning
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.versions: dict[str, list[dict]] = {}        # key -> oldest ... newest
        self.uploads: dict[str, dict] = {}               # upload id -> key and parts

    def _write(self, data: bytes) -> str:
        """Write under a temporary name, then rename. A reader never sees half a file."""
        name = uuid.uuid4().hex
        temporary = self.root / f"{name}.tmp"
        temporary.write_bytes(data)
        os.replace(temporary, self.root / name)
        return name

    def _current(self, key: str) -> dict | None:
        history = self.versions.get(key)
        return history[-1] if history and not history[-1]["deleted"] else None

    def _add(self, key: str, entry: dict) -> None:
        history = self.versions.setdefault(key, [])
        if not self.versioning:
            for old in history:
                if old["file"]:
                    (self.root / old["file"]).unlink()
            history.clear()
        history.append(entry)

    def put(self, key: str, data: bytes, if_match: str | None = None, if_absent: bool = False) -> str:
        """Replace the whole object. The check and the write happen under one lock."""
        file = self._write(data)
        etag = hashlib.sha256(data).hexdigest()[:16]
        with self.lock:
            current = self._current(key)
            if (if_absent and current) or (if_match and (not current or current["etag"] != if_match)):
                (self.root / file).unlink()
                raise PreconditionFailed(key)
            self._add(key, {"file": file, "etag": etag, "size": len(data), "deleted": False})
        return etag

    def get(self, key: str, version: int | None = None) -> tuple[bytes, str]:
        """Return (data, etag) of the newest version, or of version number 0, 1, 2, ..."""
        with self.lock:
            entry = self._current(key) if version is None else self.versions[key][version]
            if entry is None or entry["deleted"]:
                raise KeyError(key)
            return (self.root / entry["file"]).read_bytes(), entry["etag"]

    def delete(self, key: str) -> None:
        """With versions, only add a marker. Without them, remove the data."""
        with self.lock:
            if key not in self.versions:
                return
            self._add(key, {"file": None, "etag": None, "size": 0, "deleted": True})
            if not self.versioning:
                del self.versions[key]

    def list(self, prefix: str = "") -> list[str]:
        """Keys are plain strings. A "folder" is only a prefix."""
        with self.lock:
            return sorted(key for key in self.versions if key.startswith(prefix) and self._current(key))

    def start_upload(self, key: str) -> str:
        upload = uuid.uuid4().hex
        self.uploads[upload] = {"key": key, "parts": {}}
        return upload

    def upload_part(self, upload: str, number: int, data: bytes) -> None:
        self.uploads[upload]["parts"][number] = data

    def complete_upload(self, upload: str) -> str:
        entry = self.uploads[upload]
        etag = self.put(entry["key"], b"".join(entry["parts"][n] for n in sorted(entry["parts"])))
        del self.uploads[upload]
        return etag

    def visible_bytes(self) -> int:
        """What a normal listing adds up to."""
        with self.lock:
            return sum(self._current(key)["size"] for key in self.versions if self._current(key))

    def billed_bytes(self) -> int:
        """What is really stored: every version, and the parts of unfinished uploads."""
        with self.lock:
            stored = sum(entry["size"] for history in self.versions.values() for entry in history)
            parts = sum(len(part) for upload in self.uploads.values() for part in upload["parts"].values())
            return stored + parts


def add_entry(store: ObjectStore, key: str, entry: str, safe: bool) -> int:
    """Read a JSON list, add one entry, write it back. Return how many tries it took."""
    tries = 0
    while True:
        tries += 1
        data, etag = store.get(key)
        time.sleep(random.random() / 1000)               # leave room for another writer
        updated = json.dumps(json.loads(data) + [entry]).encode()
        try:
            store.put(key, updated, if_match=etag if safe else None)
            return tries
        except PreconditionFailed:
            time.sleep(random.random() * tries / 1000)   # read again, after a growing random wait


def race(safe: bool, writers: int = 20) -> tuple[int, int]:
    """Many writers add one entry each. Return (entries that survived, tries in total)."""
    with tempfile.TemporaryDirectory() as folder:
        store = ObjectStore(folder)
        store.put("models/index.json", b"[]")
        with ThreadPoolExecutor(writers) as pool:
            tries = list(pool.map(lambda n: add_entry(store, "models/index.json", f"run-{n}", safe),
                                  range(writers)))
        return len(json.loads(store.get("models/index.json")[0])), sum(tries)


# --- 3. Files against shards on Amazon S3 ----------------------------------------------------------

SAMPLE_BYTES = 100_000


def sample(number: int) -> bytes:
    """Random bytes, the same for the same number, so that nothing can be compressed."""
    return random.Random(number).randbytes(SAMPLE_BYTES)


def make_shard(numbers: range) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for number in numbers:
            info = tarfile.TarInfo(f"{number:06d}.bin")
            info.size = SAMPLE_BYTES
            tar.addfile(info, io.BytesIO(sample(number)))
    return buffer.getvalue()


def unpack(key: str, data: bytes) -> tuple[int, int]:
    """Read every sample once. Return (samples, sum of checksums); the sum ignores the order."""
    if not key.endswith(".tar"):
        return 1, zlib.crc32(data)
    count = total = 0
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for member in tar:
            count, total = count + 1, total + zlib.crc32(tar.extractfile(member).read())
    return count, total


def epoch(read, keys: list[str], workers: int, seed: int) -> tuple[float, int, int]:
    """Read all keys once in a random order. Return (seconds, samples, checksum)."""
    keys = random.Random(seed).sample(keys, len(keys))
    start = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda key: unpack(key, read(key)), keys))
    return time.perf_counter() - start, sum(r[0] for r in results), sum(r[1] for r in results)


def s3_client(workers: int):
    import boto3                                          # only the cloud commands need it
    from botocore.config import Config
    return boto3.client("s3", config=Config(max_pool_connections=workers))


def make(bucket: str, samples: int, per_shard: int, workers: int) -> None:
    client = s3_client(workers)
    jobs = [(f"files/{n:06d}.bin", range(n, n + 1)) for n in range(samples)]
    jobs += [(f"shards/{start // per_shard:04d}.tar", range(start, min(start + per_shard, samples)))
             for start in range(0, samples, per_shard)]

    def upload(job):
        key, numbers = job
        body = make_shard(numbers) if key.endswith(".tar") else sample(numbers[0])
        client.put_object(Bucket=bucket, Key=key, Body=body)

    with ThreadPoolExecutor(min(workers, 8)) as pool:     # few at a time: each shard sits in memory
        list(pool.map(upload, jobs))
    print(f"uploaded {len(jobs)} objects")


def bench(bucket: str, workers: int, rounds: int, cache: str) -> None:
    client = s3_client(workers)

    def from_bucket(key):
        return client.get_object(Bucket=bucket, Key=key)["Body"].read()

    def from_bucket_to_disk(key):
        data = from_bucket(key)
        path = Path(cache) / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return data

    def from_disk(key):
        return (Path(cache) / key).read_bytes()

    pages = client.get_paginator("list_objects_v2")
    keys = {form: [item["Key"] for page in pages.paginate(Bucket=bucket, Prefix=f"{form}/")
                   for item in page.get("Contents", [])] for form in ("files", "shards")}
    if not all(keys.values()):
        raise SystemExit("run `make` first: files/ or shards/ is empty")
    seen = set()

    def report(label, form, read, seed):
        seconds, count, checksum = epoch(read, keys[form], workers, seed)
        seen.add((count, checksum))
        print(f"{label:<22} {form:<7} {seconds:8.2f} s {count / seconds:10.0f} samples/s")

    for number in range(rounds):
        order = ("files", "shards") if number % 2 == 0 else ("shards", "files")
        for form in order:                                # change the order, so neither always goes first
            report(f"bucket, round {number + 1}", form, from_bucket, number)
    for form in ("files", "shards"):
        report("bucket, filling cache", form, from_bucket_to_disk, rounds)
        report("second epoch, cache", form, from_disk, rounds + 1)
    if len(seen) != 1:
        raise RuntimeError("files and shards did not hold the same samples: the times cannot be compared")


def empty(bucket: str) -> None:
    """Delete every object, every old version and every unfinished upload."""
    import boto3
    target = boto3.resource("s3").Bucket(bucket)
    target.object_versions.delete()
    for upload in target.multipart_uploads.all():
        upload.abort()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["model", "store", "make", "bench", "empty"])
    parser.add_argument("--bucket")
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--per-shard", type=int, default=1_000)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--cache", default="/tmp/storage-lab")
    parser.add_argument("--latency", type=float, default=0.020, help="seconds per request")
    parser.add_argument("--bandwidth", type=float, default=1e9, help="bytes per second")
    parser.add_argument("--total", type=float, default=1e11, help="bytes in the dataset")
    args = parser.parse_args()
    if args.command == "model":
        print(f"{'object':>12} {'waiting s':>10} {'transfer s':>10} {'waiting share':>14}")
        for size in (1e4, 1e5, 1e6, 1e7, 1e8):
            wait, move = load_seconds(args.total, size, args.latency, args.workers, args.bandwidth)
            print(f"{size:12.0f} {wait:10.1f} {move:10.1f} {wait / (wait + move):14.1%}")
        print(f"equal at {balance_size(args.latency, args.workers, args.bandwidth):.0f} bytes")
    elif args.command == "store":
        for safe in (False, True):
            kept, tries = race(safe)
            print(f"{'with' if safe else 'without'} a condition: {kept} of 20 entries kept, {tries} tries")
    elif not args.bucket:
        parser.error("this command needs --bucket")
    elif args.command == "make":
        make(args.bucket, args.samples, args.per_shard, args.workers)
    elif args.command == "bench":
        bench(args.bucket, args.workers, args.rounds, args.cache)
    else:
        empty(args.bucket)


if __name__ == "__main__":
    main()
