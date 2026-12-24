"""Spendlog behind a web API, for lesson 1.30. The service has not been run yet; only its small functions were tried.

Start the server:   uv run --with "fastapi[standard]" --with pytest code/service_lab.py
Run the tests:      uv run --with "fastapi[standard]" --with pytest pytest code/service_lab.py

Needs Python 3.12 or newer, "fastapi[standard]" and pytest. The tests are in this file, so pytest is always needed.
The data file is a copy of the course's eight lines in your temporary folder.
"""

import tempfile
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from itertools import islice
from pathlib import Path
from typing import Annotated

import pytest
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field, field_validator

from spendlog_core import Entry, append_entry, format_cents, parse_amount, read_entries, totals

EIGHT_LINES = """2026-03-01,food,12.50,groceries
2026-03-02,transport,3.00,bus
2026-03-02,food,4.80,lunch
2026-03-05,home,64.00,electricity
2026-03-08,food,21.30,"bread, milk"
2026-03-09,transport,3.00,bus
2026-03-14,fun,15.00,cinema
2026-03-20,food,6.40,lunch
"""


# --- A router in 20 lines ---------------------------------------------------


class Router:
    """Find the function for a method and a path. The first pattern that fits wins."""

    def __init__(self) -> None:
        self.routes: list[tuple[str, list[str], Callable]] = []

    def add(self, method: str, pattern: str, handler: Callable) -> None:
        self.routes.append((method, pattern.strip("/").split("/"), handler))

    def find(self, method: str, path: str) -> tuple[int, Callable | None, dict[str, str]]:
        parts = path.strip("/").split("/")
        status = 404
        for route_method, pattern, handler in self.routes:
            values = match(pattern, parts)
            if values is None:
                continue
            if route_method == method:
                return 200, handler, values
            status = 405  # the path exists, but not with this method
        return status, None, {}


def match(pattern: list[str], parts: list[str]) -> dict[str, str] | None:
    """Compare piece by piece. "{id}" fits any piece and keeps its text."""
    if len(pattern) != len(parts):
        return None
    values = {}
    for expected, actual in zip(pattern, parts):
        if expected.startswith("{"):
            values[expected.strip("{}")] = actual
        elif expected != actual:
            return None
    return values


# --- The shapes of the messages ---------------------------------------------


class EntryIn(BaseModel):
    """What a client may send."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    day: date
    category: str = Field(min_length=1, max_length=40, pattern=r"^[^\r\n]+$")
    amount: str = Field(max_length=12, examples=["12.50"])
    note: str = Field(default="", max_length=200, pattern=r"^[^\r\n]*$")

    @field_validator("amount")
    @classmethod
    def amount_is_money(cls, value: str) -> str:
        parse_amount(value)  # raises ValueError for "-5", "abc", "0", "1.234"
        return value

    def to_entry(self) -> Entry:
        return Entry(self.day, self.category.lower(), parse_amount(self.amount), self.note)


class EntryOut(BaseModel):
    """What the service promises to send back."""

    day: date
    category: str
    amount: str
    note: str

    @classmethod
    def from_entry(cls, entry: Entry) -> "EntryOut":
        return cls(
            day=entry.day,
            category=entry.category,
            amount=format_cents(entry.cents),
            note=entry.note,
        )


class TotalsOut(BaseModel):
    categories: dict[str, str]
    all: str


class EntryPatch(BaseModel):
    """A partial change. A missing field means "leave it"; a null note means "remove it"."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    category: str = Field(default="", min_length=1, max_length=40, pattern=r"^[^\r\n]+$")
    note: str | None = Field(default=None, max_length=200, pattern=r"^[^\r\n]*$")


def apply_patch(entry: Entry, patch: EntryPatch) -> Entry:
    changes = patch.model_dump(exclude_unset=True)  # only what the client really sent
    if "category" in changes:
        changes["category"] = changes["category"].lower()
    if "note" in changes and changes["note"] is None:
        changes["note"] = ""
    return replace(entry, **changes)


# --- Two services: one trusts its input, one does not -----------------------


def create_naive_app() -> FastAPI:
    """The service from section 1. It stores whatever arrives."""
    app = FastAPI()
    stored: list[dict] = []

    @app.post("/entries")
    def add_entry(entry: dict) -> dict:
        stored.append(entry)
        return entry

    return app


def create_app(data_file: Path) -> FastAPI:
    """Build the service around one data file."""
    data_file.touch(exist_ok=True)
    app = FastAPI(title="Spendlog")
    lock = threading.Lock()  # two requests must not touch the file at the same moment

    @app.get("/entries")
    def list_entries(
        category: str | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ) -> list[EntryOut]:
        with lock:
            found = (e for e in read_entries(data_file) if category in (None, e.category))
            return [EntryOut.from_entry(entry) for entry in islice(found, limit)]

    @app.post("/entries", status_code=201)
    def add_entry(new: EntryIn) -> EntryOut:
        entry = new.to_entry()
        with lock:
            append_entry(data_file, entry)
        return EntryOut.from_entry(entry)

    @app.get("/totals")
    def show_totals() -> TotalsOut:
        with lock:
            cents = totals(read_entries(data_file))
        return TotalsOut(
            categories={name: format_cents(value) for name, value in cents.items()},
            all=format_cents(sum(cents.values())),
        )

    @app.get("/totals/{category}")
    def show_one_total(category: str) -> dict[str, str]:
        with lock:
            cents = totals(read_entries(data_file))
        if category not in cents:
            raise HTTPException(status_code=404, detail=f"no entries for {category!r}")
        return {"category": category, "amount": format_cents(cents[category])}

    return app


# --- Tests ------------------------------------------------------------------

GOOD = {"day": "2026-03-21", "category": "Food", "amount": "3", "note": "tea"}

# name, body, status that the careful service must give
BAD_BODIES = [
    ("negative amount", GOOD | {"amount": "-500"}, 422),
    ("amount as a number", GOOD | {"amount": 12.5}, 422),
    ("three decimals", GOOD | {"amount": "1.234"}, 422),
    ("no such day", GOOD | {"day": "2026-02-30"}, 422),
    ("empty category", GOOD | {"category": "  "}, 422),
    ("misspelled field", GOOD | {"ammount": "3"}, 422),
    ("missing amount", {"day": "2026-03-21", "category": "food"}, 422),
]


@pytest.fixture
def data_file(tmp_path: Path) -> Path:
    path = tmp_path / "spendlog.csv"
    path.write_text(EIGHT_LINES, encoding="utf-8")
    return path


@pytest.fixture
def client(data_file: Path) -> TestClient:
    return TestClient(create_app(data_file))


def test_totals_match_the_hand_sum(client: TestClient) -> None:
    assert client.get("/totals").json() == {
        "categories": {"food": "45.00", "transport": "6.00", "home": "64.00", "fun": "15.00"},
        "all": "130.00",
    }


def test_post_stores_one_clean_line(client: TestClient, data_file: Path) -> None:
    response = client.post("/entries", json=GOOD)
    assert response.status_code == 201
    assert response.json() == GOOD | {"category": "food", "amount": "3.00"}
    assert data_file.read_text(encoding="utf-8") == EIGHT_LINES + "2026-03-21,food,3.00,tea\n"


@pytest.mark.parametrize(("name", "body", "status"), BAD_BODIES)
def test_bad_body_is_refused_and_not_stored(
    client: TestClient, data_file: Path, name: str, body: dict, status: int
) -> None:
    assert client.post("/entries", json=body).status_code == status, name
    assert data_file.read_text(encoding="utf-8") == EIGHT_LINES, name


@pytest.mark.parametrize(("name", "body", "status"), BAD_BODIES)
def test_naive_service_accepts_all_of_them(name: str, body: dict, status: int) -> None:
    assert TestClient(create_naive_app()).post("/entries", json=body).status_code == 200, name


def test_other_layers_refuse_too(client: TestClient) -> None:
    broken = client.post(
        "/entries", content=b'{"day": ', headers={"Content-Type": "application/json"}
    )
    assert broken.status_code == 422
    assert client.get("/entry").status_code == 404
    assert client.put("/entries", json=GOOD).status_code == 405
    assert client.get("/entries", params={"limit": 0}).status_code == 422
    assert client.get("/totals/rent").status_code == 404


def test_filter_and_limit(client: TestClient) -> None:
    food = client.get("/entries", params={"category": "food", "limit": 2}).json()
    assert [entry["note"] for entry in food] == ["groceries", "lunch"]


def test_router_takes_the_first_match() -> None:
    router = Router()
    router.add("GET", "/entries/{id}", lambda: "one")
    router.add("GET", "/entries/latest", lambda: "latest")
    _, handler, values = router.find("GET", "/entries/latest")
    assert handler is not None and handler() == "one"
    assert values == {"id": "latest"}
    assert router.find("DELETE", "/entries/7")[0] == 405
    assert router.find("GET", "/entry")[0] == 404


def test_patch_tells_absent_from_null() -> None:
    lunch = Entry(date(2026, 3, 2), "food", 480, "lunch")
    assert apply_patch(lunch, EntryPatch.model_validate({})) == lunch
    assert apply_patch(lunch, EntryPatch.model_validate({"note": None})).note == ""


def main() -> None:
    data_file = Path(tempfile.gettempdir()) / "spendlog_lab.csv"
    if not data_file.exists():
        data_file.write_text(EIGHT_LINES, encoding="utf-8")
    print(f"Data file: {data_file}")
    uvicorn.run(create_app(data_file), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
