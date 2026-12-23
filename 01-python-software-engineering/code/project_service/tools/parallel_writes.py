"""Acceptance test 14: 20 writes at the same moment against a running service. Not run yet.

Start the service on a COPY of your data file, because this adds 20 entries. Then:

    SPENDLOG_KEY=<the key, not the hash> uv run python tools/parallel_writes.py
"""

import os
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import httpx

from spendlog.client import add_entry, all_entries
from spendlog.core import Entry

WRITERS = 20


def main() -> int:
    url = os.environ.get("SPENDLOG_URL", "http://127.0.0.1:8000")
    key = os.environ.get("SPENDLOG_KEY")
    if not key:
        print("set SPENDLOG_KEY first", file=sys.stderr)
        return 1
    category = f"check-{uuid.uuid4().hex[:8]}"
    start_line = threading.Barrier(WRITERS)

    def write(number: int) -> None:
        with httpx.Client(base_url=url, headers={"X-API-Key": key}, timeout=10.0) as client:
            start_line.wait()  # nobody starts before everybody is ready
            add_entry(client, Entry(date(2026, 3, 21), category, 100, str(number)))

    with ThreadPoolExecutor(max_workers=WRITERS) as pool:
        list(pool.map(write, range(WRITERS)))  # list() makes an error in a thread visible here

    with httpx.Client(base_url=url, timeout=10.0) as client:
        notes = [entry["note"] for entry in all_entries(client, category=category)]
    lost = WRITERS - len(set(notes))
    print(f"stored {len(notes)}, lost {lost}, stored twice {len(notes) - len(set(notes))}")
    return 0 if len(notes) == WRITERS and lost == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
