"""Check your flatlog repository for Project 2 (lesson 1.21), from outside.

    uv run code/check_flatlog.py ~/git-practice/flatlog

It imports flatlog from the src folder of that repository, calls split_evenly(cents, people) and
main(argv), and asks git about your first commit. It changes nothing in the repository.
Standard library and git only. Tried on the repository as make_flatlog.sh builds it, and with the
two patches of flatlog_solution/. It has not been tried on Windows.
"""

import contextlib
import importlib
import io
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

PEOPLE = ["Ann", "Ben", "Cara"]
GIVEN_COMMITS = 6
ALLOWED_FIRST = {"src/flatlog/shares.py", "tests/test_shares.py"}
CINEMA = "2026-03-14,fun,15.00,cinema,Cara"
SHARED = [
    "2026-03-01,food,12.50,groceries,Ann",
    "2026-03-05,home,64.00,electricity,Ben",
    '2026-03-08,food,21.30,"bread, milk",Ann',
    CINEMA,
]


def expected(balances: list[str], payments: list[str]) -> str:
    """Lay out a report as report.py does. The numbers are sums worked out by hand."""
    rows = [f"{name:<10}{text:>8}" for name, text in zip(PEOPLE, balances, strict=True)]
    return "\n".join([*rows, *payments]) + "\n"


FULL = expected(["-3.81", "26.40", "-22.59"], ["Cara pays Ben 22.59", "Ann pays Ben 3.81"])
BEN_AWAY = expected(["-6.31", "31.40", "-25.09"], ["Cara pays Ben 25.09", "Ann pays Ben 6.31"])


def load(repo: Path) -> tuple[Callable, Callable]:
    """Import split_evenly and main from the src folder of the repository."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / "src"))
    try:
        shares = importlib.import_module("flatlog.shares")
        cli = importlib.import_module("flatlog.cli")
        return shares.split_evenly, cli.main
    except (ImportError, AttributeError) as error:
        sys.exit(f"cannot load flatlog from {repo / 'src'}: {error}")


def run(main: Callable, lines: list[str], people: list[str]) -> tuple[int, str, str]:
    """Call main on a temporary file. Return exit code, output and errors."""
    out, err = io.StringIO(), io.StringIO()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "check.csv"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main([str(path), "--people", ",".join(people)])
            except SystemExit as stop:  # argparse ends the program like this
                code = stop.code
    return code, out.getvalue(), err.getvalue()


def compare(name: str, got: object, wanted: object) -> str:
    """Return "" if both are equal, and a message if not."""
    return "" if got == wanted else f"{name}: wanted {wanted!r}, got {got!r}"


def check_shares(split_evenly: Callable) -> str:
    """Every amount from 0.01 to 100.00 for 1 to 7 people adds up and is fair."""
    for count in range(1, 8):
        people = list("ABCDEFG")[:count]
        for cents in range(1, 10_001):
            shares = split_evenly(cents, people)
            if list(shares) != people or sum(shares.values()) != cents:
                return f"{cents} cents for {count} people gives {shares}"
            if max(shares.values()) - min(shares.values()) > 1:
                return f"{cents} cents for {count} people is not fair: {shares}"
    return ""


def check_order(split_evenly: Callable) -> str:
    """The cents that are left over go to the first people in the list."""
    for people in (PEOPLE, PEOPLE[::-1]):
        wanted = dict(zip(people, [334, 333, 333], strict=True))
        problem = compare(f"10.00 for {', '.join(people)}", split_evenly(1000, people), wanted)
        if problem:
            return problem
    return ""


def check_report(main: Callable) -> str:
    """The report on shared.csv has the numbers of the first table."""
    return compare("the report", run(main, SHARED, PEOPLE), (0, FULL, ""))


def check_old_lines(main: Callable) -> str:
    """Lines with five fields, or with an empty sixth, mean that nobody was away."""
    lines = ["2026-03-01,food,9.00,lunch,Ann", "", "2026-03-02,home,30.00,water,Ben"]
    report = expected(["-4.00", "17.00", "-13.00"], ["Cara pays Ben 13.00", "Ann pays Ben 4.00"])
    problem = compare("five fields", run(main, lines, PEOPLE), (0, report, ""))
    lines[0] += ","
    return problem or compare("an empty sixth field", run(main, lines, PEOPLE), (0, report, ""))


def check_away(main: Callable) -> str:
    """People who were away do not pay, and the rest goes to the first who were there."""
    cases = [
        ("Ben away from the cinema", [*SHARED[:3], CINEMA + ",Ben"], BEN_AWAY),
        (
            "10.01 paid by Ben, Ann away",
            ["2026-03-01,food,10.01,lunch,Ben,Ann"],
            expected(["0.00", "5.00", "-5.00"], ["Cara pays Ben 5.00"]),
        ),
        (
            "10.00 paid by Ann, who was away",
            ["2026-03-01,food,10.00,lunch,Ann,Ann"],
            expected(["10.00", "-5.00", "-5.00"], ["Ben pays Ann 5.00", "Cara pays Ann 5.00"]),
        ),
        (
            "10.00 paid by Ann, Ben and Cara away",
            ["2026-03-01,food,10.00,lunch,Ann,Ben;Cara"],
            expected(["0.00", "0.00", "0.00"], []),
        ),
    ]
    for name, lines, report in cases:
        problem = compare(name, run(main, lines, PEOPLE), (0, report, ""))
        if problem:
            return problem
    return ""


def refused(main: Callable, away: str, words: list[str]) -> str:
    """Line 2 of the file must be refused with code 1, no report, and these words."""
    lines = ["2026-03-01,food,9.00,lunch,Ann", f"{CINEMA},{away}"]
    code, out, err = run(main, lines, PEOPLE)
    missing = [word for word in words if word not in err]
    if code != 1 or out or missing:
        return f"away {away!r}: code {code}, report {out!r}, not in the message: {missing}"
    return ""


def check_unknown_name(main: Callable) -> str:
    """A misspelt name is refused, with file, line and name."""
    return refused(main, "Bne", ["check.csv", "line 2", "Bne"])


def check_everybody_away(main: Callable) -> str:
    """A purchase for which nobody can pay is refused, with the line."""
    if run(main, [f"{CINEMA},Ben"], PEOPLE)[0] != 0:  # else every sixth field is refused
        return "a line on which only Ben was away is refused too"
    return refused(main, "Ann;Ben;Cara", ["line 2"])


def check_first_diff(repo: Path) -> str:
    """The first commit or merge on this branch after the given six touches two files only."""

    def git(*words: str) -> list[str]:
        command = ["git", "-C", str(repo), *words]
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise RuntimeError(done.stderr.strip())
        return done.stdout.splitlines()

    commits = git("rev-list", "--first-parent", "--reverse", "HEAD")
    if len(commits) <= GIVEN_COMMITS:
        return "there is no commit of yours on this branch yet"
    changed = set(git("diff", "--name-only", commits[GIVEN_COMMITS - 1], commits[GIVEN_COMMITS]))
    extra = sorted(changed - ALLOWED_FIRST)
    return f"it also changes {', '.join(extra)}" if extra else ""


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: uv run code/check_flatlog.py PATH_TO_FLATLOG", file=sys.stderr)
        return 2
    repo = Path(sys.argv[1]).expanduser().resolve()
    split_evenly, flatlog_main = load(repo)
    checks = [
        ("2 report on shared.csv", check_report, flatlog_main),
        ("3 shares add up and are fair", check_shares, split_evenly),
        ("4 first people carry the rest", check_order, split_evenly),
        ("5 old lines work as before", check_old_lines, flatlog_main),
        ("6 who was away does not pay", check_away, flatlog_main),
        ("7 unknown name is refused", check_unknown_name, flatlog_main),
        ("8 everybody away is refused", check_everybody_away, flatlog_main),
        ("9 first change is small", check_first_diff, repo),
    ]
    failed = 0
    for name, check, subject in checks:
        try:
            problem = check(subject)
        except Exception as error:  # your code is under test here: any crash is a failed check
            problem = f"stopped with {type(error).__name__}: {error}"
        failed += bool(problem)
        print(f"{'NO ' if problem else 'yes'}  {name}" + (f"\n       {problem}" if problem else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
