"""Call the Spendlog service and survive its bad moments. Not run yet."""

import random
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import httpx

from spendlog.core import Entry, format_cents

RETRY_STATUS = {502, 503, 504}
RETRY_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)


def send(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    tries: int = 4,
    sleep: Callable[[float], None] = time.sleep,
    **options: Any,
) -> httpx.Response:
    """Send a request that is safe to repeat. Wait longer after each failure."""
    for attempt in range(tries):
        last = attempt == tries - 1
        try:
            response = client.request(method, url, **options)
        except RETRY_ERRORS:
            if last:
                raise
        else:
            if last or response.status_code not in RETRY_STATUS:
                response.raise_for_status()
                return response
        sleep(random.uniform(0, 0.5 * 2**attempt))
    raise ValueError("tries must be at least 1")


def add_entry(
    client: httpx.Client, entry: Entry, *, sleep: Callable[[float], None] = time.sleep
) -> None:
    """Store one entry. One key for all tries, so a repeated request stores nothing twice."""
    body = {
        "day": entry.day.isoformat(),
        "category": entry.category,
        "amount": format_cents(entry.cents),
        "note": entry.note,
    }
    headers = {"Idempotency-Key": str(uuid.uuid4())}
    send(client, "POST", "/entries", json=body, headers=headers, sleep=sleep)


def all_entries(client: httpx.Client, **filters: str) -> Iterator[dict[str, str]]:
    """Yield every matching entry, page by page."""
    after: int | None = 0
    while after is not None:
        found = send(client, "GET", "/entries", params={**filters, "after": after}).json()
        yield from found["items"]
        after = found["next_cursor"]
