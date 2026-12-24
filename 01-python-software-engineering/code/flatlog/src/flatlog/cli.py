"""The flatlog command."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from flatlog.reader import BadLine, read_purchases
from flatlog.report import report_lines
from flatlog.settle import settle
from flatlog.shares import balances


def name_list(text: str) -> list[str]:
    """Check the value of --people. argparse shows the message to the user."""
    names = [name.strip() for name in text.split(",")]
    if "" in names or len(set(names)) < len(names):
        raise argparse.ArgumentTypeError(f"names must differ and not be empty: {text!r}")
    return names


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command. Return 0 if it worked, 1 if the file is bad."""
    parser = argparse.ArgumentParser(prog="flatlog", description="Say who owes whom.")
    parser.add_argument("file", type=Path, help="a CSV file: date,category,amount,note,payer")
    parser.add_argument(
        "--people", type=name_list, required=True, help="who shares, for example Ann,Ben,Cara"
    )
    args = parser.parse_args(argv)

    try:
        result = balances(read_purchases(args.file, args.people), args.people)
    except (BadLine, OSError, UnicodeDecodeError) as error:
        print(f"flatlog: {error}", file=sys.stderr)
        return 1

    for line in report_lines(result, settle(result)):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
