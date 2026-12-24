"""The store with a database: what a crash, a restart and a second process must not change."""

import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest

from spendlog.core import Entry, append_entry
from spendlog.db_store import MIGRATIONS, DbStore, connect, main, migrate
from spendlog.store import KeyReused

LUNCH = Entry(date(2026, 3, 20), "food", 640, "lunch")
MILK = Entry(date(2026, 3, 8), "food", 2130, "bread, milk")


@pytest.fixture
def store(tmp_path: Path) -> DbStore:
    store = DbStore(tmp_path / "spendlog.db")
    store.open()
    return store


def test_a_key_survives_a_restart(store: DbStore) -> None:
    store.add(LUNCH, key="a")
    after_restart = DbStore(store.path)
    assert after_restart.open() == 1
    after_restart.add(LUNCH, key="a")
    assert after_restart.snapshot() == [LUNCH]
    with pytest.raises(KeyReused):
        after_restart.add(MILK, key="a")
    assert after_restart.snapshot() == [LUNCH]


def test_a_stop_between_entry_and_key_saves_neither(store: DbStore) -> None:
    with closing(connect(store.path)) as connection:  # the table of keys now refuses every row
        connection.execute(
            """CREATE TRIGGER stop BEFORE INSERT ON request_key
               BEGIN SELECT RAISE(ABORT, 'stopped here'); END"""
        )
    with pytest.raises(sqlite3.IntegrityError, match="stopped here"):
        store.add(LUNCH, key="a")
    assert store.snapshot() == []
    with closing(connect(store.path)) as connection:
        connection.execute("DROP TRIGGER stop")
    store.add(LUNCH, key="a")
    assert store.snapshot() == [LUNCH]


def test_an_export_of_several_pieces(store: DbStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("spendlog.db_store.BATCH", 2)
    for entry in (LUNCH, MILK, LUNCH):
        store.add(entry)
    pieces = list(store.export())
    assert len(pieces) == 2
    lunch = b"2026-03-20,food,6.40,lunch\n"
    assert b"".join(pieces) == lunch + b'2026-03-08,food,21.30,"bread, milk"\n' + lunch


def test_migrations_run_once(store: DbStore) -> None:
    with closing(connect(store.path)) as connection:
        assert migrate(connection) == 0
        new = "ALTER TABLE entry ADD COLUMN currency TEXT NOT NULL DEFAULT 'EUR'"
        assert migrate(connection, [*MIGRATIONS, new]) == 1
        assert migrate(connection, [*MIGRATIONS, new]) == 0


def test_the_move_counts_both_sides(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source, target = tmp_path / "spending.csv", tmp_path / "spendlog.db"
    append_entry(source, LUNCH)
    append_entry(source, MILK)
    assert main([str(source), str(target)]) == 0
    assert capsys.readouterr().out.count("2 rows, 2770 cents") == 2
    assert main([str(source), str(target)]) == 1  # a second run must not double the entries
    assert DbStore(target).snapshot() == [LUNCH, MILK]


def test_a_broken_line_moves_nothing(tmp_path: Path) -> None:
    source, target = tmp_path / "spending.csv", tmp_path / "spendlog.db"
    source.write_text("2026-03-20,food,6.40,lunch\nnot an entry\n", encoding="utf-8")
    assert main([str(source), str(target)]) == 1
    assert DbStore(target).snapshot() == []
