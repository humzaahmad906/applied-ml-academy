from datetime import date

import pytest

from flatlog.model import Purchase
from flatlog.reader import BadLine, parse_amount, parse_row, read_purchases


@pytest.mark.parametrize(("text", "cents"), [("9.00", 900), ("30", 3000), ("0.5", 50)])
def test_parse_amount_accepts(text, cents):
    assert parse_amount(text) == cents


@pytest.mark.parametrize("text", ["", "abc", "-1", "0", "1.234", "1,50"])
def test_parse_amount_refuses(text):
    with pytest.raises(ValueError):
        parse_amount(text)


def test_parse_row_reads_all_fields():
    row = ["2026-03-01", " Food ", "9.00", "bread, milk", "Ann"]
    assert parse_row(row) == Purchase(date(2026, 3, 1), "food", 900, "bread, milk", "Ann")


@pytest.mark.parametrize(
    "bad_line",
    [
        "2026-03-02,food,9.00,lunch",
        "2026-02-30,food,9.00,lunch,Ann",
        "2026-03-02,food,9.00,lunch,Dan",
    ],
)
def test_error_names_file_and_line(tmp_path, bad_line):
    path = tmp_path / "shared.csv"
    path.write_text(f"2026-03-01,food,9.00,lunch,Ann\n\n{bad_line}\n", encoding="utf-8")
    with pytest.raises(BadLine, match="shared.csv, line 3:"):
        list(read_purchases(path, ["Ann", "Ben", "Cara"]))
