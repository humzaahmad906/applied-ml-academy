"""Spendlog with keys, limits and safe errors, for lesson 1.31. The service has not been run yet; only its small functions were tried.

Make a key:         uv run --with "fastapi[standard]" --with pytest code/protected_service.py key ana write
Start the server:   SPENDLOG_KEYS="ana:write:<hash>" uv run --with "fastapi[standard]" --with pytest code/protected_service.py
Run the tests:      uv run --with "fastapi[standard]" --with pytest pytest code/protected_service.py

Needs Python 3.12 or newer, "fastapi[standard]" and pytest. The tests are in this file, so pytest is always needed.
"""

import base64
import hashlib
import hmac
import json
import logging
import math
import os
import secrets
import sys
import tempfile
import threading
import time
from collections.abc import AsyncGenerator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import pytest
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.testclient import TestClient

from service_lab import EIGHT_LINES, GOOD, EntryIn, EntryOut, TotalsOut
from spendlog_core import append_entry, format_cents, read_entries, totals

logger = logging.getLogger(__name__)


# --- Keys -------------------------------------------------------------------


@dataclass(frozen=True)
class KeyRecord:
    """What the server keeps about a key. The key itself is not here."""

    owner: str
    can_write: bool
    key_hash: str


def make_key() -> str:
    return secrets.token_urlsafe(32)  # 32 random bytes, written as 43 characters


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def find_record(key: str, records: Sequence[KeyRecord]) -> KeyRecord | None:
    """Compare with every record, in constant time, without stopping early."""
    given = hash_key(key)
    found = None
    for record in records:
        if secrets.compare_digest(given, record.key_hash):
            found = record
    return found


def parse_records(text: str) -> list[KeyRecord]:
    """Read "ana:write:<hash>,report:read:<hash>"."""
    records = []
    for part in text.split(","):
        fields = part.strip().split(":")
        if len(fields) != 3 or fields[1] not in ("read", "write") or len(fields[2]) != 64:
            raise ValueError("each key must look like owner:read:<hash> or owner:write:<hash>")
        records.append(KeyRecord(fields[0], fields[1] == "write", fields[2]))
    if len({record.owner for record in records}) != len(records):
        raise ValueError("each owner may appear only once")
    return records


# --- A rate limit -----------------------------------------------------------


class TokenBucket:
    """Holds up to `places` tokens and gains `per_second`. One request takes one token."""

    def __init__(self, places: int, per_second: float, clock: Callable[[], float]) -> None:
        self.places = places
        self.per_second = per_second
        self.clock = clock
        self.tokens = float(places)
        self.last = clock()

    def take(self) -> float:
        """Return 0.0 if the request may pass, otherwise the seconds until it may."""
        now = self.clock()
        self.tokens = min(self.places, self.tokens + (now - self.last) * self.per_second)
        self.last = now
        if self.tokens >= 1:
            self.tokens -= 1
            return 0.0
        return (1 - self.tokens) / self.per_second


# --- Dependencies: small checks that run before a route ---------------------

key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(
    request: Request, key: Annotated[str | None, Security(key_header)]
) -> KeyRecord:
    record = find_record(key, request.app.state.records) if key else None
    if record is None:
        raise HTTPException(
            status_code=401,
            detail="missing or unknown key",
            headers={"WWW-Authenticate": "APIKey"},
        )
    return record


def within_limit(
    request: Request, caller: Annotated[KeyRecord, Depends(require_key)]
) -> KeyRecord:
    state = request.app.state
    with state.bucket_lock:
        wait = state.buckets[caller.owner].take()
    if wait > 0:
        raise HTTPException(
            status_code=429,
            detail="too many requests",
            headers={"Retry-After": str(math.ceil(wait))},
        )
    return caller


def require_writer(caller: Annotated[KeyRecord, Depends(within_limit)]) -> KeyRecord:
    if not caller.can_write:
        raise HTTPException(status_code=403, detail="this key may only read")
    return caller


Reader = Annotated[KeyRecord, Depends(within_limit)]
Writer = Annotated[KeyRecord, Depends(require_writer)]


# --- The service ------------------------------------------------------------


class StoreFull(Exception):
    """The data file has reached its limit."""


def create_protected_app(
    data_file: Path,
    records: Sequence[KeyRecord],
    *,
    clock: Callable[[], float] = time.monotonic,
    places: int = 5,
    per_second: float = 1.0,
    max_bytes: int = 1_000_000,
    web_origin: str | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        data_file.touch(exist_ok=True)
        count = sum(1 for _ in read_entries(data_file))  # a broken file stops the start
        logger.info("started with %d entries", count)
        yield
        logger.info("stopped")

    app = FastAPI(title="Spendlog", lifespan=lifespan)
    app.state.records = list(records)
    app.state.buckets = {r.owner: TokenBucket(places, per_second, clock) for r in records}
    app.state.bucket_lock = threading.Lock()
    file_lock = threading.Lock()

    if web_origin is not None:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[web_origin],
            allow_methods=["GET", "POST"],
            allow_headers=["X-API-Key", "Content-Type"],
        )

    @app.exception_handler(StoreFull)
    def store_full(request: Request, error: StoreFull) -> JSONResponse:
        return JSONResponse(status_code=507, content={"detail": "the store is full"})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/totals")
    def show_totals(caller: Reader) -> TotalsOut:
        with file_lock:
            cents = totals(read_entries(data_file))
        return TotalsOut(
            categories={name: format_cents(value) for name, value in cents.items()},
            all=format_cents(sum(cents.values())),
        )

    @app.post("/entries", status_code=201)
    def add_entry(new: EntryIn, caller: Writer) -> EntryOut:
        entry = new.to_entry()
        with file_lock:
            if data_file.stat().st_size >= max_bytes:
                raise StoreFull
            append_entry(data_file, entry)
        logger.info("entry added by %s", caller.owner)
        return EntryOut.from_entry(entry)

    return app


# --- Signed tokens, for learning only. Use PyJWT in real code. --------------


def encode_part(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def sign_token(claims: dict, secret: bytes) -> str:
    header = encode_part(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    body = encode_part(json.dumps(claims).encode("utf-8"))
    signature = hmac.digest(secret, f"{header}.{body}".encode("ascii"), "sha256")
    return f"{header}.{body}.{encode_part(signature)}"


def read_claims_without_checking(token: str) -> dict:
    """Anyone who holds a token can do this. No secret is needed."""
    body = token.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))


# --- Tests ------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


WRITE_KEY, READ_KEY = make_key(), make_key()
RECORDS = [
    KeyRecord("ana", True, hash_key(WRITE_KEY)),
    KeyRecord("report", False, hash_key(READ_KEY)),
]


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def data_file(tmp_path: Path) -> Path:
    path = tmp_path / "spendlog.csv"
    path.write_text(EIGHT_LINES, encoding="utf-8")
    return path


@pytest.fixture
def app(data_file: Path, clock: FakeClock) -> FastAPI:
    return create_protected_app(data_file, RECORDS, clock=clock)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as running:  # "with" runs the lifespan code
        yield running


def key(value: str) -> dict[str, str]:
    return {"X-API-Key": value}


def test_no_key_and_wrong_key_look_the_same(client: TestClient, data_file: Path) -> None:
    missing = client.post("/entries", json=GOOD)
    wrong = client.post("/entries", json=GOOD, headers=key(make_key()))
    assert missing.status_code == wrong.status_code == 401
    assert missing.json() == wrong.json()
    assert data_file.read_text(encoding="utf-8") == EIGHT_LINES


def test_read_key_may_read_but_not_write(client: TestClient, data_file: Path) -> None:
    assert client.get("/totals", headers=key(READ_KEY)).json()["all"] == "130.00"
    assert client.post("/entries", json=GOOD, headers=key(READ_KEY)).status_code == 403
    assert data_file.read_text(encoding="utf-8") == EIGHT_LINES


def test_write_key_may_write(client: TestClient) -> None:
    assert client.post("/entries", json=GOOD, headers=key(WRITE_KEY)).status_code == 201


def test_limit_matches_the_hand_sum(client: TestClient, clock: FakeClock) -> None:
    def ask(count: int, value: str = READ_KEY) -> list[int]:
        return [client.get("/totals", headers=key(value)).status_code for _ in range(count)]

    assert ask(5) == [200] * 5
    clock.now = 2.0
    assert ask(3) == [200, 200, 429]
    refused = client.get("/totals", headers=key(READ_KEY))
    assert refused.headers["Retry-After"] == "1"
    assert ask(1, WRITE_KEY) == [200]  # another owner has another bucket


def test_full_store_is_refused(data_file: Path) -> None:
    app = create_protected_app(data_file, RECORDS, max_bytes=10)
    with TestClient(app) as client:
        response = client.post("/entries", json=GOOD, headers=key(WRITE_KEY))
    assert response.status_code == 507


def test_unexpected_error_tells_nothing(app: FastAPI, data_file: Path) -> None:
    with TestClient(app, raise_server_exceptions=False) as client:
        data_file.write_text("this is not an entry\n", encoding="utf-8")
        response = client.get("/totals", headers=key(READ_KEY))
    assert response.status_code == 500
    assert "spendlog" not in response.text


def test_override_replaces_the_key_check(app: FastAPI) -> None:
    app.dependency_overrides[within_limit] = lambda: KeyRecord("test", True, "")
    with TestClient(app) as client:
        assert client.post("/entries", json=GOOD).status_code == 201


def test_lifespan_runs_only_inside_with(tmp_path: Path) -> None:
    path = tmp_path / "new.csv"
    app = create_protected_app(path, RECORDS)
    TestClient(app).get("/health")
    assert not path.exists()
    with TestClient(app):
        assert path.exists()


def test_anyone_can_read_a_token() -> None:
    token = sign_token({"sub": "ana"}, b"a secret that is long enough for a test")
    assert read_claims_without_checking(token) == {"sub": "ana"}


def main() -> None:
    if sys.argv[1:2] == ["key"]:
        if len(sys.argv) != 4 or sys.argv[3] not in ("read", "write"):
            sys.exit("use: protected_service.py key <owner> read|write")
        new = make_key()
        print(f"Give this to {sys.argv[2]}, it is shown only once: {new}")
        print(f"Keep this on the server: {sys.argv[2]}:{sys.argv[3]}:{hash_key(new)}")
        return
    logging.basicConfig(level=logging.INFO)
    if "SPENDLOG_KEYS" not in os.environ:
        sys.exit("set SPENDLOG_KEYS first; see the top of this file")
    data_file = Path(tempfile.gettempdir()) / "spendlog_protected.csv"
    app = create_protected_app(data_file, parse_records(os.environ["SPENDLOG_KEYS"]))
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
