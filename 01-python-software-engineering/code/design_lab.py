"""Four small checks for a design, for lesson 1.35. All parts and tests were tried on Python 3.13.

Run one part:   uv run code/design_lab.py edits
                (the others are: crossing, mail, arrows)
Run the tests:  uv run --with pytest pytest code/design_lab.py

Standard library only. Nothing here sends a mail or waits: the part "mail" uses a made-up clock.
"""

import ast
import sys
from collections import Counter
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Protocol

from import_map import import_map

SERVICE = Path(__file__).parent / "project_service" / "src" / "spendlog"

# --- edits: which files does each wish touch? ---------------------------------

# Each wish is counted alone, starting from the design as it was first drawn.
DESIGNS = {
    "A": {
        "a chat message in place of a mail": ["service", "settings"],
        "the command names the day of the crossing": ["core", "service", "cli"],
        "a warning at 80% as well": ["service"],
        "one message per month and category": ["service", "store"],
        "another language": ["service"],
    },
    "B": {
        "a chat message in place of a mail": ["notify", "settings"],
        "the command names the day of the crossing": ["cli"],
        "a warning at 80% as well": ["core"],
        "one message per month and category": ["store"],
        "another language": ["notify"],
    },
}


def count_edits(design: Mapping[str, Collection[str]]) -> Counter[str]:
    """Return file -> how many of the wishes touch it."""
    return Counter(name for files in design.values() for name in files)


def show_edits() -> None:
    for name, design in DESIGNS.items():
        edits = count_edits(design)
        print(f"design {name}: {edits.total()} edits in all")
        for file, wishes in edits.most_common():
            print(f"  {file:<10} touched by {wishes} of {len(design)} wishes")


# --- crossing: when do we tell people? ----------------------------------------


def crossed(before: int, after: int, limit: int) -> bool:
    """True if this purchase took the sum above the limit. Exactly the limit is allowed."""
    return before <= limit < after


def messages(amounts: list[int], limit: int) -> list[int]:
    """Return the positions, from 1, of the purchases that send a message."""
    found, total = [], 0
    for position, cents in enumerate(amounts, start=1):
        if crossed(total, total + cents, limit):
            found.append(position)
        total += cents
    return found


def show_crossing() -> None:
    food = [1250, 480, 2130, 640, 300]
    print(f"food {food}, limit 4000: message at purchase", messages(food, 4000))
    first, second, before, limit = 300, 640, 3860, 4000
    one_by_one = [
        crossed(before, before + first, limit),
        crossed(before + first, before + first + second, limit),
    ]
    both_read_the_old_sum = [crossed(before, before + cents, limit) for cents in (first, second)]
    print("two purchases, one transaction each: messages", sum(one_by_one))
    print("two purchases, both read the old sum: messages", sum(both_read_the_old_sum))


# --- mail: what if the mail is sent while the database is locked? --------------


def mail_inside(writers: int, seconds: float, timeout: float) -> list[tuple[float, bool]]:
    """All writers come at second 0, and each holds the lock for some seconds.

    Return for each writer how long it waited and whether it was stored. The model serves them in
    order. SQLite promises no order, so with a real file it is about as many, but not the same ones.
    """
    result, free_at = [], 0.0
    for _ in range(writers):
        stored = free_at <= timeout
        result.append((min(free_at, timeout), stored))
        if stored:
            free_at += seconds
    return result


def show_mail() -> None:
    for seconds in (2, 0.005):
        result = mail_inside(writers=20, seconds=seconds, timeout=10)
        stored = [waited for waited, ok in result if ok]
        print(
            f"lock held for {seconds} s: {len(stored)} stored (the last waited {stored[-1]:.3f} s), "
            f"{len(result) - len(stored)} gave up"
        )


class Mailbox(Protocol):
    """What we need from a mail program: one method."""

    def send(self, to: str, text: str) -> None: ...


def deliver(to: str, text: str, age_hours: float, mailbox: Mailbox) -> str:
    """Return the new state of the message: sent, waiting or given up."""
    if age_hours >= 24:
        return "given up"
    try:
        mailbox.send(to, text)
    except OSError:  # the errors of smtplib and of the network are kinds of OSError
        return "waiting"
    return "sent"


# --- arrows: who may import whom? ----------------------------------------------

ALLOWED: dict[str, set[str]] = {
    "core": set(),
    "settings": {"core"},
    "store": {"core"},
    "client": {"core"},
    "db_store": {"core", "store"},
    "cli": {"core", "settings"},
    "service": {"core", "settings", "store", "db_store"},
}
NOT_IN_CORE = {"sqlite3", "fastapi", "httpx", "smtplib"}


def wrong_arrows(folder: Path, allowed: Mapping[str, Collection[str]]) -> list[str]:
    """Return each import between our modules that the table does not allow."""
    found = []
    for name, others in import_map(folder).items():
        if name not in allowed:
            found.append(f"{name} is not in the table")
            continue
        found += [f"{name} -> {other}" for other in others if other not in allowed[name]]
    return found


def tools_used(path: Path, tools: Collection[str]) -> list[str]:
    """Return which of these outside packages one file imports."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return sorted(found & set(tools))


def show_arrows() -> None:
    for name, others in import_map(SERVICE).items():
        print(f"{name:<10} -> {', '.join(others) or 'nothing of ours'}")
    print("wrong arrows:", wrong_arrows(SERVICE, ALLOWED) or "none")
    print("tools in core:", tools_used(SERVICE / "core.py", NOT_IN_CORE) or "none")


# --- Tests ---------------------------------------------------------------------


def test_the_sums_of_the_table() -> None:
    a, b = count_edits(DESIGNS["A"]), count_edits(DESIGNS["B"])
    assert (a.total(), a["service"]) == (9, 5)
    assert (b.total(), max(b.values())) == (6, 2)


def test_only_the_crossing_sends() -> None:
    assert messages([1250, 480, 2130, 640, 300], 4000) == [4]
    assert messages([1500, 1], 1500) == [2]


def test_a_slow_mail_blocks_the_writers() -> None:
    result = mail_inside(writers=20, seconds=2, timeout=10)
    assert [waited for waited, ok in result if ok] == [0, 2, 4, 6, 8, 10]
    assert sum(not ok for _, ok in result) == 14


class ListMailbox:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def send(self, to: str, text: str) -> None:
        self.sent.append(to)


class BrokenMailbox:
    def send(self, to: str, text: str) -> None:
        raise ConnectionRefusedError


def test_a_message_waits_for_a_day() -> None:
    assert deliver("ann", "food is over 40.00", 1, BrokenMailbox()) == "waiting"
    mailbox = ListMailbox()
    assert deliver("ann", "food is over 40.00", 24, mailbox) == "given up"
    assert mailbox.sent == []  # old news is not sent, not even when the mail works again
    assert deliver("ann", "food is over 40.00", 23, mailbox) == "sent"


def test_the_arrows_of_the_service() -> None:
    assert wrong_arrows(SERVICE, ALLOWED) == []
    assert tools_used(SERVICE / "core.py", NOT_IN_CORE) == []


def test_a_wrong_arrow_is_found(tmp_path: Path) -> None:
    folder = tmp_path / "spendlog"
    folder.mkdir()
    (folder / "__init__.py").touch()
    (folder / "settings.py").touch()
    (folder / "core.py").write_text("import sqlite3\nfrom spendlog.settings import Settings\n")
    (folder / "utils.py").touch()
    assert wrong_arrows(folder, ALLOWED) == ["core -> settings", "utils is not in the table"]
    assert tools_used(folder / "core.py", NOT_IN_CORE) == ["sqlite3"]


PARTS = {"edits": show_edits, "crossing": show_crossing, "mail": show_mail, "arrows": show_arrows}


def main() -> None:
    part = sys.argv[1] if len(sys.argv) > 1 else "edits"
    if part not in PARTS:
        sys.exit(f"use one of: {', '.join(PARTS)}")
    PARTS[part]()


if __name__ == "__main__":
    main()
