"""The client against the real app, over a pretend network that loses replies. Not run yet."""

import hashlib
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from spendlog.client import add_entry, all_entries, send
from spendlog.core import Entry
from spendlog.service import create_app
from spendlog.settings import ServiceSettings

KEY = "a-test-key"


def entry(note: str) -> Entry:
    return Entry(date(2026, 3, 21), "food", 300, note)


@pytest.fixture
def service(tmp_path: Path) -> Iterator[TestClient]:
    key_hash = hashlib.sha256(KEY.encode("utf-8")).hexdigest()
    with TestClient(create_app(ServiceSettings(tmp_path / "spending.csv", key_hash))) as running:
        yield running


def connect(service: TestClient, lost_replies: int = 0) -> httpx.Client:
    """A client whose requests all reach the service. The first replies never come back."""
    losses = iter(range(lost_replies))

    def network(request: httpx.Request) -> httpx.Response:
        reply = service.request(
            request.method,
            str(request.url),
            content=request.content,
            headers=dict(request.headers),
        )
        if next(losses, None) is not None:
            raise httpx.ReadTimeout("the reply was lost", request=request)
        return httpx.Response(reply.status_code, content=reply.content)

    return httpx.Client(
        transport=httpx.MockTransport(network),
        base_url="http://testserver",
        headers={"X-API-Key": KEY},
    )


def test_a_lost_reply_does_not_store_the_entry_twice(service: TestClient) -> None:
    waits: list[float] = []
    client = connect(service, lost_replies=2)
    add_entry(client, entry("tea"), sleep=waits.append)
    assert len(waits) == 2
    assert [found["note"] for found in all_entries(client)] == ["tea"]


def test_it_gives_up_in_the_end(service: TestClient) -> None:
    waits: list[float] = []
    with pytest.raises(httpx.ReadTimeout):
        send(connect(service, 99), "GET", "/health", tries=3, sleep=waits.append)
    assert len(waits) == 2


def test_a_refusal_is_not_repeated(service: TestClient) -> None:
    waits: list[float] = []
    with pytest.raises(httpx.HTTPStatusError):
        send(connect(service), "GET", "/entries", params={"limit": 0}, sleep=waits.append)
    assert waits == []


def test_all_pages_are_read(service: TestClient) -> None:
    client = connect(service)
    for number in range(60):  # more than one page of 50
        add_entry(client, entry(str(number)))
    assert [found["note"] for found in all_entries(client)] == [str(n) for n in range(60)]
