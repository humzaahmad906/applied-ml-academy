"""The lock and the idempotency keys, without any web code. Not run yet."""

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pytest

from spendlog.core import Entry
from spendlog.store import KeyReused, Store

THREADS = 20


def tea(note: str = "") -> Entry:
    return Entry(date(2026, 3, 21), "food", 300, note)


def all_at_once(work: Callable[[int], None]) -> None:
    barrier = threading.Barrier(THREADS)

    def wait_then_work(number: int) -> None:
        barrier.wait()
        work(number)

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        list(pool.map(wait_then_work, range(THREADS)))


@pytest.fixture
def store(tmp_path: Path) -> Store:
    store = Store(tmp_path / "spending.csv")
    store.open()
    return store


def test_twenty_writes_lose_nothing(store: Store) -> None:
    all_at_once(lambda number: store.add(tea(str(number))))
    notes = [entry.note for entry in store.snapshot()]
    assert sorted(notes, key=int) == [str(number) for number in range(THREADS)]


def test_twenty_copies_of_one_request_store_one_entry(store: Store) -> None:
    all_at_once(lambda number: store.add(tea(), key="same"))
    assert store.snapshot() == [tea()]


def test_a_key_belongs_to_one_entry(store: Store) -> None:
    store.add(tea(), key="a")
    with pytest.raises(KeyReused):
        store.add(tea("another"), key="a")
    assert store.snapshot() == [tea()]


def test_old_keys_are_forgotten(tmp_path: Path) -> None:
    store = Store(tmp_path / "spending.csv", remember=1)
    store.add(tea(), key="a")
    store.add(tea(), key="b")
    store.add(tea(), key="a")  # "a" was forgotten, so this counts as new
    assert len(store.snapshot()) == 3


def test_an_export_ends_where_the_file_ended(store: Store) -> None:
    store.add(tea("before"))
    pieces = store.export()
    store.add(tea("after"))
    assert b"".join(pieces) == b"2026-03-21,food,3.00,before\n"
