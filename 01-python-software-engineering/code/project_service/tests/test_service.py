"""The service, tested through its routes, with both stores. No test asks which store it has."""

import hashlib
import logging
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from spendlog.db_store import move
from spendlog.service import create_app
from spendlog.settings import ServiceSettings, Settings

EIGHT_LINES = """2026-03-01,food,12.50,groceries
2026-03-02,transport,3.00,bus
2026-03-02,food,4.80,lunch
2026-03-05,home,64.00,electricity
2026-03-08,food,21.30,"bread, milk"
2026-03-09,transport,3.00,bus
2026-03-14,fun,15.00,cinema
2026-03-20,food,6.40,lunch
"""
KEY = "a-test-key"
GOOD = {"day": "2026-03-21", "category": "Food", "amount": "3", "note": "tea"}


@pytest.fixture
def data_file(tmp_path: Path) -> Path:
    path = tmp_path / "spending.csv"
    path.write_text(EIGHT_LINES, encoding="utf-8")
    return path


@pytest.fixture(params=["file", "sqlite"])
def settings(request: pytest.FixtureRequest, data_file: Path) -> ServiceSettings:
    """Every test that uses this runs twice, once for each store."""
    if request.param == "sqlite":
        database = data_file.with_name("spendlog.db")
        move(data_file, database)
        data_file = database
    key_hash = hashlib.sha256(KEY.encode("utf-8")).hexdigest()
    common = Settings(limits={"food": 4000, "fun": 1500})
    return ServiceSettings(data_file, key_hash, common, request.param)


@pytest.fixture
def client(settings: ServiceSettings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as running:  # "with" runs the lifespan code
        yield running


def with_key(**more: str) -> dict[str, str]:
    return {"X-API-Key": KEY, **more}


def stored(client: TestClient) -> str:
    """Everything that the service holds, as CSV."""
    return client.get("/export").text


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_totals_and_limits(client: TestClient) -> None:
    assert client.get("/totals", params={"month": "2026-03"}).json() == {
        "month": "2026-03",
        "categories": {"home": "64.00", "food": "45.00", "fun": "15.00", "transport": "6.00"},
        "all": "130.00",
        "over_limit": {"food": "5.00"},
    }
    assert client.get("/totals").json()["over_limit"] == {}


def test_pages_with_a_filter(client: TestClient) -> None:
    first = client.get("/entries", params={"category": "food", "limit": 2}).json()
    assert [entry["amount"] for entry in first["items"]] == ["12.50", "4.80"]
    assert first["next_cursor"] == 3
    second = client.get("/entries", params={"category": "food", "limit": 2, "after": 3}).json()
    assert [entry["amount"] for entry in second["items"]] == ["21.30", "6.40"]
    assert second["next_cursor"] is None


@pytest.mark.parametrize("query", [{"limit": 0}, {"limit": 101}, {"after": -1}, {"month": "march"}])
def test_bad_queries(client: TestClient, query: dict) -> None:
    assert client.get("/entries", params=query).status_code == 422


def test_a_write_needs_the_key(client: TestClient) -> None:
    missing = client.post("/entries", json=GOOD)
    wrong = client.post("/entries", json=GOOD, headers={"X-API-Key": "wrong"})
    assert missing.status_code == wrong.status_code == 401
    assert missing.json() == wrong.json()
    assert stored(client) == EIGHT_LINES


def test_a_write_adds_one_line(client: TestClient) -> None:
    response = client.post("/entries", json=GOOD, headers=with_key())
    assert response.status_code == 201
    assert response.json() == GOOD | {"category": "food", "amount": "3.00"}
    assert stored(client) == EIGHT_LINES + "2026-03-21,food,3.00,tea\n"


@pytest.mark.parametrize(
    "change",
    [
        {"amount": "-500"},
        {"amount": 12.5},
        {"amount": "1,50"},
        {"day": "2026-02-30"},
        {"day": 0},
        {"day": "0"},
        {"category": " "},
        {"note": "two\nlines"},
        {"ammount": "3"},
    ],
)
def test_a_bad_entry_is_not_stored(client: TestClient, change: dict) -> None:
    response = client.post("/entries", json=GOOD | change, headers=with_key())
    assert response.status_code == 422
    assert stored(client) == EIGHT_LINES


def test_the_same_request_twice_stores_one_entry(client: TestClient) -> None:
    headers = with_key(**{"Idempotency-Key": "k1"})
    first = client.post("/entries", json=GOOD, headers=headers)
    second = client.post("/entries", json=GOOD, headers=headers)
    assert (first.status_code, first.json()) == (second.status_code, second.json())
    other = client.post("/entries", json=GOOD | {"amount": "4"}, headers=headers)
    assert other.status_code == 422
    assert stored(client).count("tea") == 1


def test_export_is_the_file(client: TestClient, data_file: Path) -> None:
    response = client.get("/export")
    assert response.headers["content-type"].startswith("text/csv")
    assert response.content == data_file.read_bytes()


def test_a_broken_file_stops_the_start(settings: ServiceSettings) -> None:
    settings.data_file.write_text("not an entry\n", encoding="utf-8")
    refused = (ValueError, sqlite3.DatabaseError)
    with pytest.raises(refused, match="line 1|not a database"), TestClient(create_app(settings)):
        pass


def test_an_unexpected_error_tells_nothing(settings: ServiceSettings) -> None:
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        settings.data_file.write_text("not an entry\n", encoding="utf-8")
        response = client.get("/totals")
    assert response.status_code == 500
    assert settings.data_file.name not in response.text


def test_logs_hold_no_key_and_no_note(
    settings: ServiceSettings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    with TestClient(create_app(settings)) as client:
        response = client.post("/entries", json=GOOD, headers=with_key())
    assert response.headers["X-Request-ID"] in caplog.text
    assert KEY not in caplog.text
    assert "tea" not in caplog.text
    assert settings.key_hash not in repr(settings)


@pytest.mark.parametrize("missing", ["SPENDLOG_DATA_FILE", "SPENDLOG_KEY_HASH"])
def test_the_service_refuses_to_start_without(missing: str) -> None:
    env = {"SPENDLOG_DATA_FILE": "x.csv", "SPENDLOG_KEY_HASH": "0" * 64}
    del env[missing]
    with pytest.raises(ValueError, match=missing):
        ServiceSettings.from_env(env)
