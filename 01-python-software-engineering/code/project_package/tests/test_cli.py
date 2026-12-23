"""What the command does, seen from outside. Written before the script was split up. Not run yet."""

from pathlib import Path

import pytest

from spendlog.cli import main  # step 1 of the lesson used: from spendlog import main

EIGHT_LINES = """2026-03-01,food,12.50,groceries
2026-03-02,transport,3.00,bus
2026-03-02,food,4.80,lunch
2026-03-05,home,64.00,electricity
2026-03-08,food,21.30,"bread, milk"
2026-03-09,transport,3.00,bus
2026-03-14,fun,15.00,cinema
2026-03-20,food,6.40,lunch
"""

REPORT = """home         64.00
food         45.00
fun          15.00
transport     6.00
total       130.00
"""

NOTHING = "total         0.00\n"


@pytest.fixture
def spending(tmp_path: Path) -> Path:
    path = tmp_path / "spending.csv"
    path.write_text(EIGHT_LINES, encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def no_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings of your own terminal must not change a test."""
    monkeypatch.delenv("SPENDLOG_LIMITS", raising=False)
    monkeypatch.delenv("SPENDLOG_LOG_LEVEL", raising=False)


def test_the_full_report(spending: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(spending)]) == 0
    captured = capsys.readouterr()
    assert captured.out == REPORT
    assert captured.err == ""


@pytest.mark.parametrize(("month", "expected"), [("2026-03", REPORT), ("2026-02", NOTHING)])
def test_month(
    spending: Path, capsys: pytest.CaptureFixture[str], month: str, expected: str
) -> None:
    assert main([str(spending), "--month", month]) == 0
    assert capsys.readouterr().out == expected


def test_an_empty_file_has_a_total_of_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty.csv"
    empty.touch()
    assert main([str(empty)]) == 0
    assert capsys.readouterr().out == NOTHING


def test_upper_and_lower_case_are_one_category(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "case.csv"
    path.write_text("2026-03-01,Food,1.00\n2026-03-02,food,2.00\n", encoding="utf-8")
    assert main([str(path)]) == 0
    assert capsys.readouterr().out == "food          3.00\ntotal         3.00\n"


@pytest.mark.parametrize(
    "bad_line",
    [
        "2026-03-03,food,1.234,lunch",
        "2026-03-03,food,-5.00,lunch",
        "2026-02-30,food,5.00,lunch",
        "2026-03-03,food,5.00,bread, milk",
        "2026-03-03,food",
    ],
)
def test_a_bad_line_stops_everything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_line: str
) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(f"2026-03-01,food,1.00\n\n{bad_line}\n", encoding="utf-8")
    assert main([str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "bad.csv, line 3:" in captured.err  # the blank line 2 counts


def test_a_missing_file_gives_one_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(tmp_path / "nothing.csv")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("\n") == 1


def test_a_wrong_month_ends_with_code_2(spending: Path) -> None:
    with pytest.raises(SystemExit) as stop:
        main([str(spending), "--month", "march"])
    assert stop.value.code == 2


# --- Added with the monthly limits, step 6 ----------------------------------


def test_limits_follow_the_report(spending: Path, capsys: pytest.CaptureFixture[str]) -> None:
    environ = {"SPENDLOG_LIMITS": "food=40.00,fun=15.00"}
    assert main([str(spending), "--month", "2026-03"], environ) == 0
    assert capsys.readouterr().out == REPORT + "over limit: food by 5.00 (limit 40.00)\n"


def test_limits_without_a_month_only_warn(
    spending: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    assert main([str(spending)], {"SPENDLOG_LIMITS": "food=40.00"}) == 0
    assert capsys.readouterr().out == REPORT
    assert "--month" in caplog.text


def test_a_bad_setting_stops_before_the_report(
    spending: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(spending)], {"SPENDLOG_LIMITS": "food"}) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "SPENDLOG_LIMITS" in captured.err
