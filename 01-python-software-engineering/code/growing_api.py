"""Two versions of Spendlog's API at once, for lesson 1.36.

What was tried: the tests in this file, once, with FastAPI 0.135 and pytest 9.0, through the test
client. What was not tried: a real server, the newest FastAPI, and max_body_size, which needs 0.164.

Start the server:   uv run --with "fastapi[standard]" --with pytest code/growing_api.py
Run the tests:      uv run --with "fastapi[standard]" --with pytest pytest -v code/growing_api.py

Needs Python 3.12 or newer, "fastapi[standard]" and pytest. Purchases live in memory and are gone when it stops.
There are no keys here: lesson 1.31 adds them. Keep the server on 127.0.0.1.
"""

import base64
import hashlib
import json
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Annotated, Literal

import pytest
import uvicorn
from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException, Query, Response, UploadFile
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from service_lab import EIGHT_LINES
from spendlog_core import BadLine, Entry, format_cents, parse_amount, parse_line

logger = logging.getLogger(__name__)

MAX_IMPORT_BYTES = 1_000_000
MAX_PROBLEMS = 20  # how many bad lines one import reports
Currency = Literal["EUR", "GBP", "USD"]


# --- Which changes break a client? -------------------------------------------

Shape = dict[str, tuple[str, bool]]  # field name -> (type, must it be there?)


def request_breaks(old: Shape, new: Shape) -> list[str]:
    """Why could a body that the old version accepted be refused by the new one?"""
    problems = []
    for name, (kind, needed) in new.items():
        if name not in old:
            if needed:
                problems.append(f"{name}: new and required")
        elif kind != old[name][0]:
            problems.append(f"{name}: was {old[name][0]}, now {kind}")
        elif needed and not old[name][1]:
            problems.append(f"{name}: now required")
    problems += [f"{name}: no longer accepted" for name in old if name not in new]
    return problems


def response_breaks(old: Shape, new: Shape) -> list[str]:
    """What could a client of the old version miss in an answer of the new one?"""
    problems = []
    for name, (kind, always) in old.items():
        if name not in new:
            problems.append(f"{name}: gone")
        elif kind != new[name][0]:
            problems.append(f"{name}: was {kind}, now {new[name][0]}")
        elif always and not new[name][1]:
            problems.append(f"{name}: may be missing")
    return problems


# --- The core: one kind of purchase, whatever the version --------------------


@dataclass(frozen=True)
class Purchase:
    number: int  # 1, 2, 3 ... in the order they were stored
    entry: Entry
    currency: str


@dataclass
class ImportJob:
    number: int
    digest: str
    state: str = "waiting"  # then "done" or "failed"
    added: int = 0
    problems: list[str] = field(default_factory=list)


class Store:
    """Everything in memory, behind one lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._purchases: list[Purchase] = []
        self._jobs: list[ImportJob] = []

    def purchases(self) -> list[Purchase]:
        with self._lock:
            return list(self._purchases)

    def add(self, entries: Sequence[Entry], currency: str) -> list[Purchase]:
        """Store all of them in one step."""
        with self._lock:
            return self._add(entries, currency)

    def _add(self, entries: Sequence[Entry], currency: str) -> list[Purchase]:
        first = len(self._purchases) + 1
        new = [Purchase(number, entry, currency) for number, entry in enumerate(entries, first)]
        self._purchases += new
        return new

    def open_job(self, data: bytes) -> tuple[ImportJob, bool]:
        """Return the job for this file, and whether it is new. A failed file may come again."""
        digest = hashlib.sha256(data).hexdigest()
        with self._lock:
            for job in self._jobs:
                if job.digest == digest and job.state != "failed":
                    return job, False
            job = ImportJob(len(self._jobs) + 1, digest)
            self._jobs.append(job)
            return job, True

    def job(self, number: int) -> ImportJob | None:
        with self._lock:
            return self._jobs[number - 1] if 1 <= number <= len(self._jobs) else None

    def finish(self, job: ImportJob, entries: Sequence[Entry]) -> None:
        """Store the entries and close the job in one step."""
        with self._lock:
            job.added = len(self._add(entries, "EUR"))
            job.state = "done"

    def fail(self, job: ImportJob, problems: list[str]) -> None:
        with self._lock:
            job.problems = problems
            job.state = "failed"


# --- Pages, newest first -----------------------------------------------------

Position = tuple[date, int]  # the day, then the number to break ties


def position(purchase: Purchase) -> Position:
    return purchase.entry.day, purchase.number


def newest_page(
    purchases: Sequence[Purchase], limit: int, after: Position | None = None
) -> tuple[list[Purchase], Position | None]:
    """Return up to `limit` purchases that come after a position, and where the next page starts."""
    ordered = sorted(purchases, key=position, reverse=True)
    rest = [p for p in ordered if after is None or position(p) < after]
    page = rest[:limit]
    return page, position(page[-1]) if len(rest) > limit else None


def write_cursor(at: Position, category: str | None) -> str:
    data = json.dumps([at[0].isoformat(), at[1], category]).encode("utf-8")
    return base64.urlsafe_b64encode(data).decode("ascii")


def read_cursor(text: str, category: str | None) -> Position:
    """Raise ValueError if the text is not one of our cursors, or belongs to another filter."""
    try:
        day, number, made_for = json.loads(base64.urlsafe_b64decode(text))
        at = date.fromisoformat(day), int(number)
    except (ValueError, TypeError, OverflowError) as error:  # int() of JSON's Infinity overflows
        raise ValueError("not a cursor of this service") from error
    if made_for != category:
        raise ValueError("this cursor belongs to another filter")
    return at


# --- The messages of version 1 and version 2 ---------------------------------


class Strict(BaseModel):
    """What a client may send. Every model inside another one needs this too."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


Category = Annotated[str, Field(min_length=1, max_length=40, pattern=r"^[^\r\n]+$")]
Note = Annotated[str, Field(max_length=200, pattern=r"^[^\r\n]*$")]


class EntryInV1(Strict):
    day: date
    category: Category
    amount: str = Field(max_length=12)
    note: Note = ""

    @field_validator("amount")
    @classmethod
    def amount_is_money(cls, value: str) -> str:
        parse_amount(value)
        return value


class EntryOutV1(BaseModel):
    day: date
    category: str
    amount: str
    note: str

    @classmethod
    def of(cls, purchase: Purchase) -> "EntryOutV1":
        e = purchase.entry
        return cls(day=e.day, category=e.category, amount=format_cents(e.cents), note=e.note)


class Money(Strict):
    value: str = Field(max_length=12, examples=["12.50"])
    currency: Currency

    @field_validator("value")
    @classmethod
    def value_is_money(cls, value: str) -> str:
        parse_amount(value)
        return value

    @property
    def cents(self) -> int:
        return parse_amount(self.value)


class ReceiptLine(Strict):
    category: Category
    amount: Money
    note: Note = ""


class ReceiptIn(Strict):
    """One visit to a shop. Each line becomes one purchase."""

    day: date
    lines: list[ReceiptLine] = Field(min_length=1, max_length=50)
    total: Money

    @model_validator(mode="after")
    def lines_add_up(self) -> "ReceiptIn":
        if {line.amount.currency for line in self.lines} != {self.total.currency}:
            raise ValueError("all amounts of a receipt need one currency")
        found = sum(line.amount.cents for line in self.lines)
        if found != self.total.cents:
            raise ValueError(f"the lines add up to {format_cents(found)}, not {self.total.value}")
        return self


class EntryOutV2(BaseModel):
    id: int
    day: date
    category: str
    amount: Money
    note: str

    @classmethod
    def of(cls, purchase: Purchase) -> "EntryOutV2":
        e = purchase.entry
        amount = Money(value=format_cents(e.cents), currency=purchase.currency)
        return cls(id=purchase.number, day=e.day, category=e.category, amount=amount, note=e.note)


class PageOut(BaseModel):
    items: list[EntryOutV2]
    next_cursor: str | None


class ImportOut(BaseModel):
    id: int
    state: str
    added: int
    problems: list[str]

    @classmethod
    def of(cls, job: ImportJob) -> "ImportOut":
        return cls(id=job.number, state=job.state, added=job.added, problems=job.problems)


# --- A middleware, written directly against ASGI -----------------------------


class OldVersionNotice:
    """Tell every client of /v1 that it is old, and when it is expected to stop."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/v1/"):
            await self.app(scope, receive, send)
            return

        async def send_with_notice(message) -> None:
            if message["type"] == "http.response.start":
                notice = [
                    (b"deprecation", b"@1798761600"),  # 1 January 2027, 00:00 UTC
                    (b"sunset", b"Thu, 01 Jul 2027 00:00:00 GMT"),
                ]
                message = {**message, "headers": [*message["headers"], *notice]}
            await send(message)

        await self.app(scope, receive, send_with_notice)


# --- Imports: a file arrives now, the work happens after the answer ----------


def parse_import(data: bytes) -> tuple[list[Entry], list[str]]:
    """Read every line before anything is stored. Return the entries and the problems."""
    try:
        text = data.decode("utf-8-sig")  # also accepts the mark some programs put first
    except UnicodeDecodeError:
        return [], ["the file is not UTF-8 text"]
    entries, problems = [], []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entries.append(parse_line(line))
        except BadLine as error:
            problems.append(f"line {number}: {error}")
            if len(problems) == MAX_PROBLEMS:
                break
    if not entries and not problems:
        problems.append("the file is empty")
    return entries, problems


def run_import(store: Store, job: ImportJob, data: bytes) -> None:
    """Runs after the answer, so an error must end in the job. Nobody else would see it."""
    try:
        entries, problems = parse_import(data)
        if problems:
            store.fail(job, problems)
        else:
            store.finish(job, entries)
    except Exception:
        logger.exception("import %d broke", job.number)
        store.fail(job, ["internal error"])


# --- The service -------------------------------------------------------------


def make_v1(store: Store) -> APIRouter:
    """The old promise. It only translates; the rules live in the core."""
    v1 = APIRouter(prefix="/v1", tags=["version 1"], deprecated=True)

    @v1.get("/entries")
    def list_entries(limit: Annotated[int, Query(ge=1, le=100)] = 50) -> list[EntryOutV1]:
        euros = [p for p in store.purchases() if p.currency == "EUR"]
        return [EntryOutV1.of(p) for p in euros[:limit]]

    @v1.post("/entries", status_code=201)
    def add_entry(new: EntryInV1) -> EntryOutV1:
        entry = Entry(new.day, new.category.lower(), parse_amount(new.amount), new.note)
        return EntryOutV1.of(store.add([entry], "EUR")[0])

    return v1


def make_v2(store: Store) -> APIRouter:
    v2 = APIRouter(prefix="/v2", tags=["version 2"])

    @v2.get("/entries")
    def list_entries(
        category: str | None = None,
        cursor: Annotated[str | None, Query(max_length=300)] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ) -> PageOut:
        try:
            after = read_cursor(cursor, category) if cursor is not None else None
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        wanted = [p for p in store.purchases() if category in (None, p.entry.category)]
        page, end = newest_page(wanted, limit, after)
        next_cursor = write_cursor(end, category) if end is not None else None
        return PageOut(items=[EntryOutV2.of(p) for p in page], next_cursor=next_cursor)

    @v2.post("/receipts", status_code=201)
    def add_receipt(new: ReceiptIn) -> list[EntryOutV2]:
        entries = [
            Entry(new.day, line.category.lower(), line.amount.cents, line.note)
            for line in new.lines
        ]
        return [EntryOutV2.of(p) for p in store.add(entries, new.total.currency)]

    @v2.post("/imports", status_code=202)
    def start_import(file: UploadFile, tasks: BackgroundTasks, response: Response) -> ImportOut:
        data = file.file.read(MAX_IMPORT_BYTES + 1)
        if len(data) > MAX_IMPORT_BYTES:
            raise HTTPException(status_code=413, detail="the file is too large")
        job, is_new = store.open_job(data)
        if is_new:
            tasks.add_task(run_import, store, job, data)  # the bytes, not the file
        response.headers["Location"] = f"/v2/imports/{job.number}"
        return ImportOut.of(job)

    @v2.get("/imports/{number}")
    def show_import(number: int) -> ImportOut:
        job = store.job(number)
        if job is None:
            raise HTTPException(status_code=404, detail="no such import")
        return ImportOut.of(job)

    return v2


def create_app(store: Store) -> FastAPI:
    app = FastAPI(title="Spendlog")
    app.include_router(make_v1(store))
    app.include_router(make_v2(store))
    app.add_middleware(OldVersionNotice)
    return app


# --- Tests -------------------------------------------------------------------


@pytest.fixture
def store() -> Store:
    store = Store()
    store.add([parse_line(line) for line in EIGHT_LINES.splitlines()], "EUR")
    return store


@pytest.fixture
def client(store: Store) -> TestClient:
    return TestClient(create_app(store))


def receipt(**changes: object) -> dict:
    lines = [
        {"category": "Food", "amount": {"value": "4.20", "currency": "USD"}},
        {"category": "home", "amount": {"value": "2.30", "currency": "USD"}, "note": "soap"},
    ]
    good = {"day": "2026-03-21", "lines": lines, "total": {"value": "6.50", "currency": "USD"}}
    return good | changes


def read_all(client: TestClient, limit: int) -> list[int]:
    numbers, cursor = [], None
    while True:
        params = {"limit": limit} | ({"cursor": cursor} if cursor else {})
        page = client.get("/v2/entries", params=params).json()
        numbers += [item["id"] for item in page["items"]]
        cursor = page["next_cursor"]
        if cursor is None:
            return numbers


OLD: Shape = {"day": ("date", True), "amount": ("text", True), "note": ("text", False)}


def test_a_new_optional_field_breaks_nobody() -> None:
    new = OLD | {"currency": ("text", False)}
    assert request_breaks(OLD, new) == []
    assert response_breaks(OLD, new) == []


def test_required_means_opposite_things_in_the_two_directions() -> None:
    stricter = OLD | {"note": ("text", True)}
    assert request_breaks(OLD, stricter) == ["note: now required"]
    assert response_breaks(OLD, stricter) == []
    assert request_breaks(stricter, OLD) == []
    assert response_breaks(stricter, OLD) == ["note: may be missing"]


def test_version_1_keeps_its_promise(client: TestClient) -> None:
    first = client.get("/v1/entries").json()[0]
    assert first == {
        "day": "2026-03-01",
        "category": "food",
        "amount": "12.50",
        "note": "groceries",
    }


def test_version_1_never_shows_dollars_as_a_bare_number(client: TestClient) -> None:
    assert client.post("/v2/receipts", json=receipt()).status_code == 201
    assert len(client.get("/v1/entries").json()) == 8
    assert len(client.get("/v2/entries").json()["items"]) == 10


def test_a_purchase_from_version_1_has_a_currency_in_version_2(client: TestClient) -> None:
    body = {"day": "2026-03-21", "category": "food", "amount": "3"}
    assert client.post("/v1/entries", json=body).status_code == 201
    newest = client.get("/v2/entries", params={"limit": 1}).json()["items"][0]
    assert newest["amount"] == {"value": "3.00", "currency": "EUR"}


def test_only_version_1_carries_the_notice(client: TestClient) -> None:
    assert client.get("/v1/entries").headers["Deprecation"] == "@1798761600"
    assert "Deprecation" not in client.get("/v2/entries").headers


def test_a_nested_mistake_is_named_exactly(client: TestClient) -> None:
    lines = receipt()["lines"]
    lines[1]["amount"]["value"] = "-2.30"
    answer = client.post("/v2/receipts", json=receipt(lines=lines))
    assert answer.status_code == 422
    assert answer.json()["detail"][0]["loc"] == ["body", "lines", 1, "amount", "value"]


def test_a_receipt_that_does_not_add_up_stores_nothing(client: TestClient) -> None:
    wrong = receipt(total={"value": "6.60", "currency": "USD"})
    assert client.post("/v2/receipts", json=wrong).status_code == 422
    assert len(client.get("/v2/entries").json()["items"]) == 8


def test_pages_split_a_day_without_losing_anything(client: TestClient) -> None:
    for limit in range(1, 10):
        assert read_all(client, limit) == [8, 7, 6, 5, 4, 3, 2, 1]


def test_a_cursor_with_only_the_day_loses_one(store: Store) -> None:
    ordered = [p for p in reversed(store.purchases())]
    first, last_day = ordered[:6], ordered[5].entry.day
    second = [p for p in ordered if p.entry.day < last_day]
    assert [p.number for p in first + second] == [8, 7, 6, 5, 4, 3, 1]


def test_a_foreign_cursor_is_refused(client: TestClient) -> None:
    cursor = client.get("/v2/entries", params={"limit": 2}).json()["next_cursor"]
    changed = client.get("/v2/entries", params={"cursor": cursor, "category": "food"})
    assert changed.status_code == 422
    endless = base64.urlsafe_b64encode(b'["2026-03-01", Infinity, null]').decode("ascii")
    for text in ("abc", "é", endless, write_cursor((date(2026, 3, 1), 1), None)[:-6]):
        assert client.get("/v2/entries", params={"cursor": text}).status_code == 422


def send_file(client: TestClient, data: bytes):
    return client.post("/v2/imports", files={"file": ("../bank.csv", data, "text/csv")})


def test_an_import_is_accepted_then_done(client: TestClient) -> None:
    answer = send_file(client, b"2026-03-22,food,4.00\n2026-03-23,fun,9.00\n")
    assert (answer.status_code, answer.json()["state"]) == (202, "waiting")
    job = client.get(answer.headers["Location"]).json()  # the test client waits for the task
    assert (job["state"], job["added"]) == ("done", 2)


def test_one_bad_line_stores_nothing(client: TestClient) -> None:
    answer = send_file(client, b"2026-03-22,food,4.00\n2026-03-23,fun,-9\n")
    job = client.get(answer.headers["Location"]).json()
    assert (job["state"], job["added"]) == ("failed", 0)
    assert job["problems"][0].startswith("line 2:")
    assert len(client.get("/v2/entries").json()["items"]) == 8


def test_the_same_file_twice_is_one_import(client: TestClient) -> None:
    data = b"2026-03-22,food,4.00\n"
    first, second = send_file(client, data), send_file(client, data)
    assert first.headers["Location"] == second.headers["Location"]
    assert len(client.get("/v2/entries").json()["items"]) == 9


def test_a_large_file_is_refused(client: TestClient) -> None:
    assert send_file(client, b"x" * (MAX_IMPORT_BYTES + 1)).status_code == 413


def test_the_last_middleware_added_is_the_outer_one() -> None:
    app, seen = FastAPI(), []

    def add(name: str) -> None:
        @app.middleware("http")
        async def layer(request, call_next):
            seen.append(f"{name} in")
            response = await call_next(request)
            seen.append(f"{name} out")
            return response

    add("first")
    add("second")

    @app.get("/")
    def route(tasks: BackgroundTasks) -> None:
        seen.append("route")
        tasks.add_task(seen.append, "task")

    TestClient(app).get("/")
    assert seen[:3] == ["second in", "first in", "route"]
    assert seen.index("first out") < seen.index("second out")
    assert "task" in seen


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    store = Store()
    store.add([parse_line(line) for line in EIGHT_LINES.splitlines()], "EUR")
    uvicorn.run(create_app(store), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
