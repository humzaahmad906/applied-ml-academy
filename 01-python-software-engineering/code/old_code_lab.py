"""Change old code safely (lesson 1.37). Standard library only, no network.

What was tried: every part and the tests, with plain Python 3.13 and on the made-up files of this
script, and "spots" on one real repository. The uv commands below were run too, on macOS.

Run from the course folder:

    uv run code/old_code_lab.py spots            the table of section 1
    uv run code/old_code_lab.py spots FOLDER     the same for the top folder of a git repository
    uv run code/old_code_lab.py pin              what does the old report do with awkward lines?
    uv run code/old_code_lab.py seam             one file, three different days
    uv run code/old_code_lab.py compare          old and new side by side, 100 people, 12 months

Run the tests, with branch coverage of the old module:

    uv run --with pytest --with pytest-cov pytest --cov=old_report --cov-branch \
        --cov-report=term-missing code/old_code_lab.py
"""

import logging
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path
from unittest.mock import patch

import old_report
from spendlog_core import BadLine, Entry, format_cents, parse_line, totals

logger = logging.getLogger(__name__)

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
BOOK = "2026-03-21,food,19.99,book\n"
FIRST_OF_APRIL = date(2026, 4, 1)


# --- Section 1: where is the work? -------------------------------------------

EXAMPLE_CHANGES = {"report.py": 41, "core.py": 18, "export_old.py": 1, "settings.py": 12}
EXAMPLE_LINES = {"report.py": 620, "core.py": 160, "export_old.py": 1400, "settings.py": 71}


def hot_spots(log_text: str, lines: dict[str, int]) -> list[tuple[str, int, int, int]]:
    """Return (file, changes, lines, changes * lines), largest product first.

    log_text holds one file name per line, as git log --format= --name-only prints it.
    Files that no longer exist are not in lines, and are left out.
    """
    changes = Counter(name for name in log_text.splitlines() if name in lines)
    rows = [(name, n, lines[name], n * lines[name]) for name, n in changes.items()]
    return sorted(rows, key=lambda row: (-row[3], row[0]))


def read_repository(folder: Path) -> tuple[str, dict[str, int]]:
    """Ask git for the changes of one year, and count the lines of the Python files."""
    command = ["git", "-C", str(folder), "log", "--since=1 year ago", "--format=", "--name-only"]
    log_text = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    names = {name for name in log_text.splitlines() if name.endswith(".py")}
    files = {name: folder / name for name in names if (folder / name).is_file()}
    return log_text, {name: path.read_bytes().count(b"\n") for name, path in files.items()}


# --- Sections 2 and 3: run the old code on a chosen day ----------------------


def old_on(path: Path, today: date, keep_last: bool = False) -> str:
    """Call the old report as if it were another day. The old module is not edited."""
    if not keep_last:
        old_report.LAST.clear()
    with patch("old_report.date", wraps=date) as clock:
        clock.today.return_value = today
        return old_report.report(path)


# --- The new report ----------------------------------------------------------

COMMA_AMOUNT = re.compile(r'^([^,]*,[^,]*,)"(\d+),(\d{1,2})"')  # only in the third field
STARTS_WITH_MONTH = re.compile(r"\d{4}-\d{2}-")


def month_before(day: date) -> str:
    year, month = (day.year, day.month - 1) if day.month > 1 else (day.year - 1, 12)
    return f"{year}-{month:02d}"


def read_month(path: Path, month: str) -> tuple[list[Entry], list[int]]:
    """Return the entries of a month, and the numbers of the lines that cannot be read.

    A bad line of another month is not our business. A line without a readable month is.
    """
    entries, bad = [], []
    with open(path, encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            other_month = STARTS_WITH_MONTH.match(line) and not line.startswith(month + "-")
            if other_month or not line.strip():
                continue
            try:
                entries.append(parse_line(COMMA_AMOUNT.sub(r"\1\2.\3", line)))
            except BadLine:
                bad.append(number)
    return entries, bad


def render(month: str, entries: list[Entry], bad: list[int]) -> str:
    rows = sorted(totals(entries).items(), key=lambda row: (-row[1], row[0]))
    text = f"Report for {month}\n"
    if rows:
        rows.append(("total", sum(entry.cents for entry in entries)))
        text += "".join(f"{name:<14}{format_cents(cents):>10}\n" for name, cents in rows)
    else:
        text += "nothing spent\n"
    if bad:
        text += f"not counted, please check line {', '.join(map(str, bad))}\n"
    return text


def new_report(path: Path, month: str | None, today: date | None = None) -> str:
    """The report for a month such as "2026-03". With None, for the month before today."""
    if month is None:
        month = month_before(today or date.today())
    return render(month, *read_month(path, month))


# --- Section 5: old and new side by side -------------------------------------


def cut_by_float(entry: Entry) -> Entry:
    """The same purchase as the old report counts it."""
    cents = int(float(format_cents(entry.cents)) * 100)
    return Entry(entry.day, entry.category, cents, entry.note)


def reason(path: Path, month: str, today: date, old_text: str) -> str:
    """Say why the old answer differs. A reason counts only if it rebuilds the old answer."""
    if old_text != old_on(path, today):
        return "the report of somebody else"
    entries, bad = read_month(path, month)
    as_old = [cut_by_float(entry) for entry in entries]
    if render(month, as_old, []) != old_text:
        return "NOT EXPLAINED"
    causes = []
    if as_old != entries:
        causes.append("a cent cut by float")
    if bad:
        causes.append("a bad line left out in silence")
    return " and ".join(causes) or "NOT EXPLAINED"


def report_for(path: Path, today: date, mode: str) -> str:
    """The switch. mode is the setting SPENDLOG_NEW_REPORT: off, compare or on."""
    if mode == "on":
        return new_report(path, None, today)
    old_text = old_on(path, today)
    if mode == "compare":
        try:
            if new_report(path, None, today) != old_text:
                why = reason(path, month_before(today), today, old_text)
                logger.warning("reports differ: %s, %s: %s", path.stem, month_before(today), why)
        except Exception:  # whatever the new code does, the reader gets the old answer
            logger.exception("the new report broke: %s", path.stem)
    return old_text


def make_files(folder: Path, people: int, seed: int) -> None:
    """Write one made-up file per person: a year with six purchases a month."""
    rng = random.Random(seed)
    for person in range(1, people + 1):
        lines = []
        for month in range(1, 13):
            for _ in range(6):
                day = f"2026-{month:02d}-{rng.randint(1, 28):02d}"
                category = rng.choice(["food", "transport", "home", "fun"])
                amount = format_cents(rng.randint(1, 10_000))
                if person in (3, 4):  # these two write 12,50
                    amount = f'"{amount.replace(".", ",")}"'
                lines.append(f"{day},{category},{amount},made up\n")
        if person % 20 == 0:  # one line of these files has a typing mistake
            lines.insert(rng.randrange(len(lines)), f"2026-{rng.randint(1, 12):02d}-15,food,1o.00,\n")
        (folder / f"p{person:03d}.csv").write_text("".join(lines), encoding="utf-8")


def compare(folder: Path, keep_last: bool = False) -> list[tuple[str, str, str]]:
    """Return (person, month, reason) for each report that differs."""
    old_report.LAST.clear()
    remembered: dict[str, str] = {}  # what one long process would hold in LAST
    differences = []
    for path in sorted(folder.glob("*.csv")):
        for number in range(1, 13):
            today = date(2026, number + 1, 1) if number < 12 else date(2027, 1, 1)
            month = month_before(today)
            old_text = old_on(path, today)
            if keep_last:
                old_text = remembered.setdefault(month, old_text)
            if old_text != new_report(path, month):
                differences.append((path.stem, month, reason(path, month, today, old_text)))
    return differences


# --- Tests that pin the old report. Coverage names three branches they miss. ---


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "spending.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_eight_purchases(tmp_path):
    assert old_on(write(tmp_path, EIGHT_LINES), FIRST_OF_APRIL) == (
        "Report for 2026-03\n"
        "home               64.00\n"
        "food               45.00\n"
        "fun                15.00\n"
        "transport           6.00\n"
        "total             130.00\n"
    )


def test_a_cent_is_lost(tmp_path):
    """Looks wrong: 45.00 + 19.99 is 64.99. Kept, because it is what people get today."""
    text = old_on(write(tmp_path, EIGHT_LINES + BOOK), FIRST_OF_APRIL)
    assert "food               64.98\n" in text
    assert "total             149.98\n" in text


def test_a_comma_is_accepted(tmp_path):
    text = old_on(write(tmp_path, '2026-03-01,food,"12,50",groceries\n'), FIRST_OF_APRIL)
    assert "total              12.50\n" in text


def test_a_bad_line_disappears(tmp_path):
    """Looks wrong: nobody hears about the second line."""
    lines = "2026-03-01,food,12.50\n2026-03-02,food,1o.00\n2026-03-03,food,0\n2026-03-04,,5.00\n"
    assert "total              12.50\n" in old_on(write(tmp_path, lines), FIRST_OF_APRIL)


def test_the_second_person_gets_the_report_of_the_first(tmp_path):
    """Looks wrong, and is. LAST knows the month and not the person."""
    first = old_on(write(tmp_path, EIGHT_LINES), FIRST_OF_APRIL)
    second = write(tmp_path, "2026-03-01,fun,1.00\n")
    assert old_on(second, FIRST_OF_APRIL, keep_last=True) == first


def test_a_report_in_october(tmp_path):
    text = old_on(write(tmp_path, "short\n2026-10-01,fun,1.00\n"), date(2026, 11, 1))
    assert text.startswith("Report for 2026-10\n")


# --- The parts of the lab ----------------------------------------------------


def show_spots(folder: str | None) -> None:
    if folder is None:
        log_text = "\n".join(name for name, n in EXAMPLE_CHANGES.items() for _ in range(n))
        lines = EXAMPLE_LINES
    else:
        log_text, lines = read_repository(Path(folder))
    for name, changes, length, product in hot_spots(log_text, lines)[:15]:
        print(f"{name:<40}{changes:>6} changes{length:>8} lines{product:>10}")


def show_pin(folder: Path) -> None:
    for amount in ("12.50", "19.99", '"12,50"', "1o.00", "-3.00", "1.239", "1e2"):
        path = folder / "one_line.csv"
        path.write_text(f"2026-03-01,food,{amount},\n", encoding="utf-8")
        print(f"--- amount {amount}")
        print("old:", " | ".join(old_on(path, FIRST_OF_APRIL).splitlines()[1:]))
        print("new:", " | ".join(new_report(path, "2026-03").splitlines()[1:]))


def show_seam(folder: Path) -> None:
    path = folder / "spending.csv"
    path.write_text(EIGHT_LINES, encoding="utf-8")
    for today in (date(2026, 3, 31), date(2026, 4, 1), date(2027, 1, 1)):
        print(f"--- as if today were {today}")
        print(old_on(path, today))


def show_compare(folder: Path) -> None:
    make_files(folder, people=100, seed=1)
    for keep_last in (True, False):
        found = compare(folder, keep_last)
        print("one process for all" if keep_last else "\na fresh start for each report")
        print(f"  {len(found)} of 1200 reports differ")
        for why, count in Counter(why for _, _, why in found).most_common():
            person, month, _ = next(row for row in found if row[2] == why)
            print(f"  {count:>5}  {why}, for example {person} in {month}")


def main() -> int:
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "spots":
        show_spots(sys.argv[2] if len(sys.argv) > 2 else None)
        return 0
    parts = {"pin": show_pin, "seam": show_seam, "compare": show_compare}
    if part not in parts:
        print("choose a part: spots, pin, seam or compare", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as folder:
        parts[part](Path(folder))
    return 0


if __name__ == "__main__":
    sys.exit(main())
