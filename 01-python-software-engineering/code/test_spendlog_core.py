"""Tests for spendlog_core.py. Not run yet with pytest 9.2, the version the lesson names.

    uv run --with pytest pytest code/test_spendlog_core.py

Python 3.12 or newer. pytest is the only package needed.
"""

from datetime import date

import pytest

from spendlog_core import (
    BadLine,
    Entry,
    append_entry,
    format_cents,
    parse_amount,
    parse_line,
    read_entries,
    totals,
)

EIGHT_LINES = """\
2026-03-01,food,12.50,groceries
2026-03-02,transport,3.00,bus
2026-03-02,food,4.80,lunch
2026-03-05,home,64.00,electricity
2026-03-08,food,21.30,"bread, milk"
2026-03-09,transport,3.00,bus
2026-03-14,fun,15.00,cinema
2026-03-20,food,6.40,lunch
"""


@pytest.fixture
def spending_file(tmp_path):
    """A fresh file with the eight example lines."""
    path = tmp_path / "spending.csv"
    path.write_text(EIGHT_LINES, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("text", "cents"),
    [
        ("12.50", 1250),
        ("3", 300),
        ("0.5", 50),
        ("0.05", 5),
        ("0.01", 1),
        ("19.99", 1999),
    ],
)
def test_parse_amount_accepts(text, cents):
    assert parse_amount(text) == cents


@pytest.mark.parametrize("text", ["", "abc", "-1", "0", "0.00", "1.234", "1,50"])
def test_parse_amount_refuses(text):
    with pytest.raises(ValueError):
        parse_amount(text)


def test_amount_survives_a_round_trip():
    for cents in range(1, 10_001):
        assert parse_amount(format_cents(cents)) == cents


def test_parse_line_reads_all_fields():
    entry = parse_line('2026-03-08, Food ,21.30,"bread, milk"')

    assert entry == Entry(date(2026, 3, 8), "food", 2130, "bread, milk")


def test_note_may_be_left_out():
    assert parse_line("2026-03-01,food,12.50").note == ""


@pytest.mark.parametrize(
    "line",
    [
        "2026-03-01,food",
        "2026-03-01,food,12.50,lunch,extra",
        "2026-02-30,food,12.50",
        "2026-03-01,food,abc",
    ],
)
def test_parse_line_refuses(line):
    with pytest.raises(BadLine):
        parse_line(line)


def test_bad_amount_keeps_its_cause():
    with pytest.raises(BadLine) as caught:
        parse_line("2026-03-01,food,abc")

    assert isinstance(caught.value.__cause__, ValueError)


def test_totals_of_the_example_file(spending_file):
    result = totals(read_entries(spending_file))

    assert result == {"food": 4500, "transport": 600, "home": 6400, "fun": 1500}
    assert list(result) == ["food", "transport", "home", "fun"]


def test_totals_of_nothing():
    assert totals([]) == {}


def test_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "spending.csv"
    path.write_text("2026-03-01,food,12.50\n\n2026-03-02,food,4.80\n", encoding="utf-8")

    assert [entry.cents for entry in read_entries(path)] == [1250, 480]


def test_error_names_file_and_line(tmp_path):
    path = tmp_path / "spending.csv"
    path.write_text("2026-03-01,food,12.50\n\n2026-03-02,food,abc\n", encoding="utf-8")

    with pytest.raises(BadLine) as caught:
        list(read_entries(path))

    assert "spending.csv" in str(caught.value)
    assert "line 3" in str(caught.value)


def test_appended_entry_can_be_read_back(spending_file):
    new = Entry(date(2026, 3, 21), "food", 5, "bread, milk")

    append_entry(spending_file, new)

    entries = list(read_entries(spending_file))
    assert len(entries) == 9
    assert entries[-1] == new


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
