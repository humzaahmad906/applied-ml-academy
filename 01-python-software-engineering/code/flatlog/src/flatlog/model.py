"""The two things this program talks about. Amounts are whole cents everywhere."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Purchase:
    """One line of the shared file."""

    day: date
    category: str
    cents: int  # greater than zero
    note: str
    payer: str


@dataclass(frozen=True)
class Payment:
    """Money that one person has to send to another."""

    sender: str
    receiver: str
    cents: int
