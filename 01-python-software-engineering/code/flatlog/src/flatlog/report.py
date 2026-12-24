"""Turn the result into text."""

from collections.abc import Iterable, Mapping

from flatlog.model import Payment


def format_cents(cents: int) -> str:
    """Turn 1250 into "12.50" and -1250 into "-12.50"."""
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}{cents // 100}.{cents % 100:02d}"


def report_lines(balances: Mapping[str, int], payments: Iterable[Payment]) -> list[str]:
    """Return one line for each person, then one line for each payment."""
    lines = [f"{name:<10}{format_cents(cents):>8}" for name, cents in balances.items()]
    for payment in payments:
        lines.append(f"{payment.sender} pays {payment.receiver} {format_cents(payment.cents)}")
    return lines
