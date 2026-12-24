"""Lab for lesson 1.10. This script has not been run yet. Classes, dataclasses, hints and their traps.

Usage: uv run code/classes_lab.py          (predict each answer before you run it)
       uvx ty check classes_lab.py    (one function has a planted mistake)
"""

from collections.abc import Iterable
from dataclasses import FrozenInstanceError, dataclass, field, replace
from datetime import date
from typing import Protocol


class EntryByHand:
    """One purchase, written without help."""

    def __init__(self, day, category, cents, note=""):
        self.day = day
        self.category = category
        self.cents = cents
        self.note = note

    def __repr__(self):
        return f"EntryByHand({self.day!r}, {self.category!r}, {self.cents!r}, {self.note!r})"

    def __eq__(self, other):
        if not isinstance(other, EntryByHand):
            return NotImplemented
        mine = (self.day, self.category, self.cents, self.note)
        theirs = (other.day, other.category, other.cents, other.note)
        return mine == theirs


@dataclass(frozen=True)
class Entry:
    """One purchase. Amounts are whole cents."""

    day: date
    category: str
    cents: int
    note: str = ""


@dataclass
class Budget:
    """A name and a limit in cents per category."""

    name: str
    limits: dict[str, int] = field(default_factory=dict)


class Ledger:
    """A collection of entries. Every entry in it has an amount above zero."""

    def __init__(self, entries: Iterable[Entry] = ()) -> None:
        self._entries: list[Entry] = []
        for entry in entries:
            self.add(entry)

    def add(self, entry: Entry) -> None:
        if entry.cents <= 0:
            raise ValueError(f"amount must be more than zero, got {entry.cents}")
        self._entries.append(entry)

    def total(self, category: str | None = None) -> int:
        return sum(e.cents for e in self._entries if category is None or e.category == category)

    def __len__(self) -> int:
        return len(self._entries)


class SharedLedger:
    """Broken on purpose: the list belongs to the class, not to each ledger."""

    entries = []

    def add(self, entry):
        self.entries.append(entry)


class ListLedger(list):
    """Broken on purpose: it inherits every way that a list can grow."""

    def add(self, entry):
        if entry.cents <= 0:
            raise ValueError("amount must be more than zero")
        self.append(entry)


def largest(entries: Iterable[Entry]) -> Entry | None:
    """Return the entry with the largest amount, or None if there are no entries."""
    best: Entry | None = None
    for entry in entries:
        if best is None or entry.cents > best.cents:
            best = entry
    return best


def headline(entries: Iterable[Entry]) -> str:
    """This function has the planted mistake. A type checker can find it."""
    winner = largest(entries)
    return f"largest: {winner.category}"


class Source(Protocol):
    """Anything that can give entries."""

    def entries(self) -> Iterable[Entry]: ...


class FixedSource:
    """Entries from memory. It does not mention Source anywhere."""

    def __init__(self, items: list[Entry]) -> None:
        self._items = items

    def entries(self) -> Iterable[Entry]:
        return self._items


def total_of(source: Source) -> int:
    return sum(entry.cents for entry in source.entries())


def main() -> None:
    lunch = Entry(date(2026, 3, 2), "food", 480, "lunch")
    same = Entry(date(2026, 3, 2), "food", 480, "lunch")

    print("1. equal and identical:", lunch == same, lunch is same)
    print("2. how many in a set:", len({lunch, same}))

    try:
        lunch.cents = 500  # type: ignore
    except FrozenInstanceError as error:
        print("3. changing a frozen entry:", type(error).__name__)
    print("   a changed copy:", replace(lunch, cents=500))

    first, second = SharedLedger(), SharedLedger()
    first.add(lunch)
    print("4. entries in the second shared ledger:", len(second.entries))

    first, second = Ledger(), Ledger()
    first.add(lunch)
    print("5. entries in the second proper ledger:", len(second))

    refund = replace(lunch, cents=-480)
    loose = ListLedger()
    loose.extend([refund])
    print("6. refund inside the list ledger:", len(loose))
    try:
        Ledger([refund])
    except ValueError as error:
        print("   refund in the proper ledger:", error)

    wrong = Entry("yesterday", "food", "4.80")  # type: ignore
    print("7. hints are not checked when it runs:", wrong)
    print("8. any object with entries() will do:", total_of(FixedSource([lunch, same])))


if __name__ == "__main__":
    main()
