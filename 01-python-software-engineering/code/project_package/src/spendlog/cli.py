"""The spendlog command. Not run yet.

spendlog spending.csv
spendlog spending.csv --month 2026-03
"""

import argparse
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

from spendlog.core import (
    BadLine,
    format_cents,
    in_month,
    largest_first,
    over_limits,
    read_entries,
    totals,
)
from spendlog.settings import Settings

logger = logging.getLogger(__name__)


def month_text(text: str) -> str:
    """Check the value of --month. argparse shows the message to the user."""
    try:
        date.fromisoformat(text + "-01")
    except ValueError:
        raise argparse.ArgumentTypeError(f"a month must look like 2026-03: {text!r}") from None
    return text


def report(summary: dict[str, int]) -> str:
    """Return the table of totals as one text."""
    rows = [*largest_first(summary), ("total", sum(summary.values()))]
    return "\n".join(f"{name:<10}{format_cents(cents):>8}" for name, cents in rows)


def limit_lines(summary: dict[str, int], limits: dict[str, int]) -> list[str]:
    """Return one line for each category that is over its limit."""
    return [
        f"over limit: {category} by {format_cents(extra)} (limit {format_cents(limits[category])})"
        for category, extra in over_limits(summary, limits).items()
    ]


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    """Run the command. Return 0 if it worked, 1 if the file or a setting is bad."""
    parser = argparse.ArgumentParser(prog="spendlog", description="Add up spending per category.")
    parser.add_argument("file", type=Path, help="a CSV file: date,category,amount,note")
    parser.add_argument("--month", type=month_text, help="only this month, for example 2026-03")
    args = parser.parse_args(argv)

    try:
        settings = Settings.from_env(os.environ if environ is None else environ)
    except ValueError as error:
        print(f"spendlog: {error}", file=sys.stderr)
        return 1
    logging.basicConfig(level=settings.log_level, format="%(levelname)s %(name)s: %(message)s")
    logger.info("reading %s, month %s", args.file, args.month or "all")

    try:
        entries = read_entries(args.file)
        if args.month:
            entries = in_month(entries, args.month)
        summary = totals(entries)  # the file is really read here
    except (BadLine, OSError, UnicodeDecodeError) as error:
        print(f"spendlog: {error}", file=sys.stderr)
        return 1

    print(report(summary))
    if args.month:
        for line in limit_lines(summary, settings.limits):
            print(line)
    elif settings.limits:
        logger.warning("SPENDLOG_LIMITS is per month: add --month to check it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
