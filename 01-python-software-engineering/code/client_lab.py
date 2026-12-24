"""Calling an API that fails (lesson 1.29). This script has not been run yet.

Needs httpx. Start flaky_server.py in another terminal first, then:

    uv run --with httpx python code/client_lab.py recovers

Cases: recovers, busy, down, missing, slow, drip, pages, repeat
"""

import random
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

BASE_URL = "http://127.0.0.1:8024"
RETRY_STATUS = {429, 502, 503, 504}
RETRY_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)


def parse_retry_after(value: str | None, now: datetime) -> float | None:
    """Seconds to wait. The header holds whole seconds or an HTTP date."""
    if value is None:
        return None
    value = value.strip()
    if value.isascii() and value.isdigit():
        return float(value)
    try:
        moment = parsedate_to_datetime(value)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return max(0.0, (moment - now).total_seconds())


def describe(error: Exception) -> str:
    """The type and first line of an error, for one line of progress text."""
    return f"{type(error).__name__}: {str(error).partition(chr(10))[0]}"


def get_with_retry(
    client: httpx.Client,
    url: str,
    *,
    params: dict | None = None,
    tries: int = 5,
    base: float = 0.5,
    cap: float = 8.0,
    per_try: float = 5.0,
    total: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    jitter: Callable[[float, float], float] = random.uniform,
) -> httpx.Response:
    """GET a URL. Try again only after failures that may pass by themselves."""
    stop_at = clock() + total
    for attempt in range(tries):
        hint = None
        limit = max(0.1, min(per_try, stop_at - clock()))
        try:
            response = client.get(
                url, params=params, timeout=httpx.Timeout(limit, connect=min(3.0, limit))
            )
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as error:
            if error.response.status_code not in RETRY_STATUS:
                raise
            failure = error
            hint = parse_retry_after(
                error.response.headers.get("Retry-After"), datetime.now(timezone.utc)
            )
        except RETRY_ERRORS as error:
            failure = error

        if hint is None:
            wait = jitter(0, min(cap, base * 2**attempt))
        else:
            wait = hint + jitter(0, base)
        if attempt == tries - 1 or clock() + wait >= stop_at:
            raise failure
        print(f"try {attempt + 1} failed ({describe(failure)}), waiting {wait:.2f} s")
        sleep(wait)
    raise ValueError("tries must be at least 1")


def read_within(client: httpx.Client, url: str, total: float) -> bytes:
    """Read a body, but give up when the whole transfer takes longer than `total` seconds."""
    stop_at = time.monotonic() + total
    chunks = []
    with client.stream("GET", url) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            chunks.append(chunk)
            if time.monotonic() > stop_at:
                raise TimeoutError(f"{url} took longer than {total} seconds")
    return b"".join(chunks)


def items_by_offset(client: httpx.Client, limit: int) -> Iterator[dict]:
    offset = 0
    while True:
        page = get_with_retry(client, "/entries", params={"offset": offset, "limit": limit}).json()
        if not page["items"]:
            return
        yield from page["items"]
        offset += limit


def items_by_cursor(client: httpx.Client, limit: int) -> Iterator[dict]:
    after = 0
    while after is not None:
        page = get_with_retry(client, "/entries", params={"after": after, "limit": limit}).json()
        yield from page["items"]
        after = page["next_cursor"]


def post_entry(client: httpx.Client, entry: dict, key: str | None, tries: int = 3) -> dict:
    """POST an entry, repeating it when no reply comes. Only safe when key is not None."""
    headers = {"Idempotency-Key": key} if key else {}
    for attempt in range(tries):
        try:
            response = client.post("/entries", json=entry, headers=headers)
            response.raise_for_status()
            return response.json()
        except RETRY_ERRORS:
            if attempt == tries - 1:
                raise
            time.sleep(random.uniform(0, 0.5 * 2**attempt))
    raise ValueError("tries must be at least 1")


def show_pages(client: httpx.Client) -> None:
    """Delete entry 1 after the first page has been read, with both kinds of page."""
    for read_items in (items_by_offset, items_by_cursor):
        client.post("/reset").raise_for_status()
        seen = []
        for item in read_items(client, limit=2):
            seen.append(item["id"])
            if len(seen) == 2:
                client.delete("/entries/1").raise_for_status()
        print(read_items.__name__, "saw", seen)


def show_repeat(client: httpx.Client) -> None:
    """The server loses its first reply. Count what is stored, without and with a key."""
    entry = {"note": "cinema"}
    for key in (None, str(uuid.uuid4())):
        client.post("/reset").raise_for_status()
        post_entry(client, entry, key)
        stored = [item for item in items_by_cursor(client, limit=2) if item["note"] == "cinema"]
        print("with a key:" if key else "without a key:", len(stored), "stored")


def main(case: str) -> None:
    with httpx.Client(base_url=BASE_URL, timeout=5.0) as client:
        if case == "pages":
            show_pages(client)
        elif case == "repeat":
            show_repeat(client)
        elif case == "drip":
            start = time.monotonic()
            try:
                read_within(client, "/drip", total=6.0)
            except TimeoutError as error:
                print(error)
            print(f"stopped after {time.monotonic() - start:.1f} s")
        else:
            client.post("/reset").raise_for_status()
            start = time.monotonic()
            try:
                print("answer:", get_with_retry(client, f"/{case}", tries=3).status_code)
            except httpx.HTTPError as error:
                print("gave up:", describe(error))
            print(f"finished after {time.monotonic() - start:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "recovers")
