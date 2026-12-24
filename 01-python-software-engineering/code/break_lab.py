"""Four mornings on which Spendlog is broken, for lesson 1.39.

uv run code/break_lab.py make 1 ~/spendlog-incident-1                 # cases 1 to 4, a new folder each
uv run code/break_lab.py count ~/spendlog-incident-1 route status --since 10:38
uv run code/break_lab.py slow ~/spendlog-incident-1 --route "POST /entries"

All signals are made up with a fixed seed. No service ran, and no disk was filled. The log has the
format of code/project_service. All four cases were built and counted once, with Python 3.13. The
function make() contains the four faults, so read it after you have solved the cases.
"""

import argparse
import math
import random
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

START = datetime(2026, 3, 23, 8, 0)  # a Monday
BLOCKS = 109  # of two minutes each, so the log ends at 11:38
BLOCK = ["POST /entries"] * 3 + ["GET /entries"] * 20 + ["GET /totals"] * 13 + ["GET /health"] * 4
NORMAL_MS = {
    "POST /entries": (8, 25),
    "GET /entries": (30, 60),
    "GET /totals": (25, 50),
    "GET /health": (0.3, 1),
}
LINE = re.compile(
    r"(?P<time>\S+ \S+) \w+ spendlog\.service id=(?P<id>\w+) method=(?P<method>\w+) "
    r"path='(?P<path>[^']*)' status=(?P<status>\d+) ms=(?P<ms>[\d.]+)"
)
CHANGES = """\
08:00  the backup copy runs every half hour (before: once a night)
09:30  the list of keys was tidied up, old entries removed, service restarted
10:40  the job that writes the yearly export was moved from the night to the day
11:05  release 2.4.0 of the service: shorter filter code, new text on the help page
"""


def percentile(values: list[float], share: float) -> float:
    """Nearest rank, as in lesson 1.38."""
    return sorted(values)[math.ceil(round(share * len(values), 9)) - 1]


def read_log(path: Path) -> list[dict]:
    """One dict for each request. Lines of another kind, such as tracebacks, are left out."""
    requests = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = LINE.fullmatch(line)
        if match is None:
            continue
        ended = datetime.strptime(match["time"], "%Y-%m-%d %H:%M:%S,%f")
        requests.append(
            {
                "ended": ended,
                "minute": ended.strftime("%H:%M"),
                "id": match["id"],
                "route": f"{match['method']} {match['path']}",
                "status": int(match["status"]),
                "ms": float(match["ms"]),
            }
        )
    return requests


def count(requests: list[dict], by: list[str]) -> Counter:
    """How many requests for each value of the fields in `by`, such as ["route", "status"]."""
    return Counter(tuple(request[field] for field in by) for request in requests)


def slow(requests: list[dict]) -> list[tuple[str, int, float, float]]:
    """Start of each ten minutes, number of requests, p50 and p95 in milliseconds."""
    groups: dict[str, list[float]] = {}
    for request in requests:
        groups.setdefault(request["minute"][:4] + "0", []).append(request["ms"])
    return [
        (start, len(ms), percentile(ms, 0.5), percentile(ms, 0.95))
        for start, ms in sorted(groups.items())
    ]


def make(case: int, folder: Path, seed: int = 7) -> None:
    """Write service.log, changes.txt and messages.txt for one of the four cases."""
    rng = random.Random(seed * 10 + case)
    lines: list[tuple[datetime, str]] = []

    def at(clock: str) -> datetime:
        hour, minute = clock.split(":")
        return START.replace(hour=int(hour), minute=int(minute))

    def log(started: datetime, route: str, status: int, ms: float, error: str = "") -> None:
        ended = started + timedelta(milliseconds=ms)
        method, path = route.split()
        text = (
            f"{stamp(ended)} INFO spendlog.service id={rng.getrandbits(48):012x} "
            f"method={method} path={path!r} status={status} ms={ms:.1f}"
        )
        if error:  # uvicorn adds a traceback without a time. It is shortened here.
            text += (
                "\nERROR:    Exception in ASGI application\nTraceback (most recent call last):\n"
                f"  ...\nsqlite3.OperationalError: {error}"
            )
        lines.append((ended, text))

    for number in range(BLOCKS):
        block = START + timedelta(minutes=2 * number)
        refused = set(rng.sample(range(36), 2)) if case == 4 and block >= at("09:30") else set()
        for position, route in enumerate(BLOCK):
            started = block + timedelta(seconds=rng.uniform(0, 119))
            status, ms, error = 201 if route.startswith("POST") else 200, 0.0, ""
            ms = rng.uniform(*NORMAL_MS[route])
            capital_letter = route == "GET /entries" and rng.random() < 0.6
            if case == 1 and route == "POST /entries" and started >= at("10:42"):
                status, ms, error = 500, rng.uniform(3, 9), "database or disk is full"
            elif case == 2 and capital_letter and started >= at("11:05"):
                ms = rng.uniform(3, 6)  # nothing found, so nothing to read or send
            elif case == 3 and route == "POST /entries":
                locked_for = 180 - (started - START).total_seconds() % 1800
                if locked_for > 10:
                    status, ms, error = 500, rng.uniform(10_001, 10_030), "database is locked"
                elif locked_for > 0:
                    ms += locked_for * 1000
            elif position in refused:
                status, ms = 401, rng.uniform(1, 2)
            log(started, route, status, ms, error)

    log(at("10:20"), "GET /totals", 200, 2914.0)
    for clock in ("09:30", "11:05"):
        moment = at(clock) + timedelta(seconds=1)
        lines.append((moment, f"{stamp(moment)} INFO spendlog.service started with 9120 entries"))

    folder.mkdir(parents=True)
    lines.sort(key=lambda line: line[0])
    text = "".join(f"{line}\n" for _, line in lines)
    (folder / "service.log").write_text(text, encoding="utf-8")
    (folder / "changes.txt").write_text(CHANGES, encoding="utf-8")
    (folder / "messages.txt").write_text(MESSAGES[case], encoding="utf-8")


def stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M:%S,") + f"{moment.microsecond // 1000:03d}"


MESSAGES = {
    1: """\
10:58  Ann:  I cannot add anything.
11:12  Ben:  Works for me. I looked at my totals a minute ago.
11:20  Cara: Since when is it so slow? This morning I waited three seconds for my totals.
""",
    2: """\
11:16  Ann:  My food list is empty! But the food total is still there.
11:21  Ben:  Works for me. I use curl, with category=food.
11:30  Cara: Did somebody delete my lunches?
""",
    3: """\
09:03  Ann:  Saving took for ever and then failed. I tried again later and it worked.
09:20  Ben:  Works for me.
11:03  Cara: Saving hangs again. Is it the new version? It was the same at half past ten.
""",
    4: """\
09:50  Cara: The app on my old tablet shows nothing since this morning. My phone works.
10:15  Ben:  Works for me.
11:10  Ann:  Is something wrong? The health page says ok.
""",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a broken morning, and count its log.")
    parts = parser.add_subparsers(dest="part", required=True)
    part = parts.add_parser("make", help="write the signals of one case into a new folder")
    part.add_argument("case", type=int, choices=sorted(MESSAGES))
    part.add_argument("folder", type=Path)
    for name, text in (("count", "count requests"), ("slow", "p50 and p95 for ten minutes")):
        part = parts.add_parser(name, help=text)
        part.add_argument("folder", type=Path)
        if name == "count":
            part.add_argument("by", nargs="+", choices=["route", "status", "minute"])
        part.add_argument("--route", help='for example "POST /entries"')
        part.add_argument("--status", type=int)
        part.add_argument("--since", default="00:00", help="first minute, such as 10:38")
        part.add_argument("--until", default="24:00", help="first minute that is left out")
    options = parser.parse_args()

    if options.part == "make":
        if options.folder.exists():
            parser.error(f"{options.folder} already exists. Choose a new folder.")
        make(options.case, options.folder)
        print(f"Ready: {options.folder}. Start with messages.txt.")
        return

    log_file = options.folder / "service.log"
    if not log_file.exists():
        parser.error(f"there is no {log_file}. Build it with the part make.")
    requests = [
        request
        for request in read_log(log_file)
        if options.since <= request["minute"] < options.until
        and options.route in (None, request["route"])
        and options.status in (None, request["status"])
    ]
    if options.part == "count":
        for key, number in sorted(count(requests, options.by).items()):
            print(f"{number:>6}  " + "  ".join(str(value) for value in key))
        print(f"{len(requests):>6}  together")
    else:
        print("start  requests      p50      p95  (ms)")
        for start, number, half, most in slow(requests):
            print(f"{start}  {number:>8} {half:>8.1f} {most:>8.1f}")


if __name__ == "__main__":
    main()
