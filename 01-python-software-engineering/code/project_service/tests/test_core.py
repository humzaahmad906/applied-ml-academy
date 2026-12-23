"""The rules, tested one function at a time. Not run yet inside this package."""

from datetime import date
from pathlib import Path

import pytest

from spendlog.core import (
    BadLine,
    Entry,
    append_entry,
    format_cents,
    over_limits,
    page,
    parse_amount,
    parse_line,
    read_entries,
    totals,
)


@pytest.mark.parametrize(
    ("text", "cents"),
    [("12.50", 1250), ("3", 300), ("0.5", 50), ("0.05", 5), ("19.99", 1999), (" 7.00 ", 700)],
)
def test_good_amounts(text: str, cents: int) -> None:
    assert parse_amount(text) == cents


@pytest.mark.parametrize("text", ["", "abc", "-1", "0", "0.00", "1.234", "1,50", "3.", ".5", "²"])
def test_bad_amounts(text: str) -> None:
    with pytest.raises(ValueError):
        parse_amount(text)


def test_amounts_survive_a_round_trip() -> None:
    for cents in range(1, 10_001):
        assert parse_amount(format_cents(cents)) == cents


def test_a_line_becomes_an_entry() -> None:
    entry = parse_line('2026-03-08, Food ,21.30,"bread, milk"')
    assert entry == Entry(date(2026, 3, 8), "food", 2130, "bread, milk")


@pytest.mark.parametrize(
    "line",
    ["", "2026-03-01,food", "20260301,food,1", "2026-03-01, ,1", '2026-03-01,food,1,"bread'],
)
def test_bad_lines(line: str) -> None:
    with pytest.raises(BadLine):
        parse_line(line)


def test_the_first_error_is_kept_as_the_cause() -> None:
    with pytest.raises(BadLine) as caught:
        parse_line("2026-03-01,food,abc")
    assert isinstance(caught.value.__cause__, ValueError)


def test_append_repairs_a_missing_line_end(tmp_path: Path) -> None:
    path = tmp_path / "spending.csv"
    path.write_text("2026-03-01,food,1.00", encoding="utf-8")  # typed by hand, no Enter
    new = Entry(date(2026, 3, 2), "fun", 1500, 'the "big" film, late')
    append_entry(path, new)
    assert list(read_entries(path)) == [Entry(date(2026, 3, 1), "food", 100), new]


def test_append_refuses_what_it_could_not_read_back(tmp_path: Path) -> None:
    path = tmp_path / "spending.csv"
    with pytest.raises(ValueError):
        append_entry(path, Entry(date(2026, 3, 2), "fun", 1500, "two\nlines"))
    assert not path.exists()


def test_totals_of_nothing() -> None:
    assert totals([]) == {}


def test_over_limits_at_the_edge() -> None:
    summary = {"food": 4500, "fun": 1500, "home": 6400}
    assert over_limits(summary, {"food": 4499, "fun": 1500, "rent": 1}) == {"food": 1}


def test_page_follows_positions_in_the_file() -> None:
    day = date(2026, 3, 1)
    names = ["food", "transport", "food", "home", "food", "transport", "fun", "food"]
    entries = [Entry(day, name, 100) for name in names]
    food = Entry(day, "food", 100)
    assert page(entries, 0, 2, "food") == ([food, food], 3)
    assert page(entries, 3, 2, "food") == ([food, food], None)
    assert page(entries, 0, 8) == (entries, None)
    assert page(entries, 8, 2) == ([], None)
    assert page(entries, 0, 2, month="2026-02") == ([], None)
