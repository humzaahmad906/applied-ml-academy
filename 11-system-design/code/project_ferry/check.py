"""Checks my_design.json: what is missing, what contradicts itself, the price, and the five days (project 1, lesson 11.8).

Tried on 24 December 2026 with the old website and a few repaired designs. It says what is wrong, not how to repair it.

python code/project_ferry/check.py
"""
import sys

import brief
from storm import DAYS, SEEDS, load_design, monthly_cost, passes, play

KEYS = {"machines", "status", "status_seconds", "own_copy", "max_line", "payment_timeout_seconds",
        "payment_workers", "silent_after_minutes"}


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_count(value, lowest: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= lowest


def unusable(d: dict) -> list[str]:
    """Mistakes that stop the simulation."""
    if set(d) != KEYS:
        return [f"these names are missing or unknown: {', '.join(sorted(set(d) ^ KEYS))}"]
    found = []
    if not is_count(d["machines"], 1):
        found.append("machines must be a whole number, 1 or more")
    if d["status"] not in ("database", "stored", "file"):
        found.append('status must be "database", "stored" or "file"')
    if not isinstance(d["own_copy"], bool):
        found.append("own_copy must be true or false")
    if d["max_line"] is not None and not is_count(d["max_line"], 0):
        found.append("max_line must be a whole number or null")
    if d["payment_workers"] is not None and not is_count(d["payment_workers"], 1):
        found.append("payment_workers must be a whole number, 1 or more, or null")
    for name in ("status_seconds", "payment_timeout_seconds", "silent_after_minutes"):
        if d[name] is not None and not (is_number(d[name]) and d[name] > 0):
            found.append(f"{name} must be a number above 0, or null")
    return found


def gaps(d: dict) -> list[str]:
    """What the design does not say yet, and what does not fit together."""
    found = []
    for name in ("max_line", "payment_timeout_seconds", "payment_workers", "silent_after_minutes"):
        if d[name] is None:
            found.append(f"missing: {name}")
    if d["status"] != "database" and d["status_seconds"] is None:
        found.append("missing: status_seconds, how old the kept answer may be")
    if d["status"] == "database" and d["status_seconds"] is not None:
        found.append("status_seconds is set, but each status page asks the database")
    if d["status"] != "stored" and d["own_copy"]:
        found.append("own_copy is true, but the machines have no stored answer to copy")
    if d["payment_workers"] is not None and d["payment_workers"] >= d["machines"] * brief.OPEN_REQUESTS:
        found.append("payments may take every place that your machines have")
    if d["payment_timeout_seconds"] is not None and d["payment_timeout_seconds"] <= brief.PAYMENT_NORMAL:
        found.append("the time limit cuts off payments on a normal day")
    if d["silent_after_minutes"] is not None and d["silent_after_minutes"] <= brief.HARBOUR_EVERY:
        found.append('the page says "not confirmed" between two normal messages of the harbour')
    if None not in (d["status_seconds"], d["silent_after_minutes"]) and d["status_seconds"] >= d["silent_after_minutes"] * 60:
        found.append("the kept answer lives longer than you trust the harbour's news")
    return found


def main() -> None:
    design = load_design()
    problems = unusable(design)
    if problems:
        sys.exit("\n".join(problems))
    problems = gaps(design)
    print("\n".join(problems) if problems else "nothing missing, no contradictions")
    print(f"{design['machines']} machines: ${monthly_cost(design['machines'], brief.DOLLARS_PER_HOUR):,.0f} a month")
    all_pass = True
    for day in DAYS:
        good = all(passes(play(design, day, seed)) for seed in (SEEDS if day != "harbour" else [0]))
        all_pass &= good
        print(f"{day:<10}{'pass' if good else 'FAIL'}")
    print("The simulation is satisfied. Now the two pages." if all_pass and not problems else "Not finished yet.")


if __name__ == "__main__":
    main()
