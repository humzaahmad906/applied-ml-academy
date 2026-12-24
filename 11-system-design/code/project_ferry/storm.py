"""Plays five days against the design in my_design.json. It is a simulation: no real website was tested.

Tried on 24 December 2026 with the old website and a few repaired designs, five seeds each. Project 1, lesson 11.8.

python code/project_ferry/storm.py calm         # or: storm, restart, payment, harbour
python code/project_ferry/storm.py              # all five

What is simpler than real life: all machines share one line, a machine never gets slower, nobody presses "reload",
and the database and the file server always keep up.
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))               # the folder with the labs

import brief
from queue_lab import percentile, poisson_arrivals, simulate_limited
from sums_lab import machines, monthly_cost, peak_rate

DAYS = ("calm", "storm", "restart", "payment", "harbour")
SEEDS = range(5)
NO_LIMIT = 10**9


def load_design(path: Path = HERE / "my_design.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def line_limit(design: dict) -> int:
    return NO_LIMIT if design["max_line"] is None else design["max_line"]


def summary(waits: list, work: list[float], servers: int, seconds: float) -> dict:
    """lost: refused at once, or still waiting when their patience ends. slowest: the slowest 1% of the others' waits."""
    accepted = [w for w in waits if w is not None]
    lost = sum(w is None or w > brief.PATIENCE for w in waits)
    done = sum(s for w, s in zip(waits, work) if w is not None)
    return {"requests": len(waits), "lost": lost / len(waits), "slowest": percentile(accepted, 99) if accepted else 0.0,
            "busy": min(1.0, done / (servers * seconds))}


def page_day(design: dict, rate: float, seconds: float, seed: int, store_gone=None) -> dict:
    """Status pages and other pages. store_gone: (from, to) in seconds, while the shared store is empty."""
    rng = random.Random(seed + 1000)
    arrivals, work = [], []
    for now in poisson_arrivals(rate, seconds, seed):
        if rng.random() >= brief.STATUS_SHARE or design["status"] == "database":
            cost = brief.DATABASE_WORK
        elif design["status"] == "file":
            continue                               # another server answers, the program never sees it
        elif store_gone and store_gone[0] <= now < store_gone[1] and not design["own_copy"]:
            cost = brief.DATABASE_WORK
        else:
            cost = brief.MEMORY_WORK
        arrivals.append(now)
        work.append(cost)
    waits = simulate_limited(arrivals, work, design["machines"], line_limit(design))
    return summary(waits, work, design["machines"], seconds)


def payment_day(design: dict, seed: int) -> dict:
    """The summer sale, and the payment company needs 30 seconds. Counts the visitors who do not pay."""
    seconds = brief.SALE_MINUTES * 60
    limit = design["payment_timeout_seconds"]
    hold = brief.PAYMENT_BAD if limit is None else min(limit, brief.PAYMENT_BAD)
    buyers = poisson_arrivals(brief.SALE_TICKETS / seconds, seconds, seed)
    others = poisson_arrivals(brief.SALE_OTHER_RATE, seconds, seed + 500)
    places = design["machines"] * brief.OPEN_REQUESTS
    if design["payment_workers"] is not None:      # payments have places of their own; without one, "pay later"
        places = max(1, places - design["payment_workers"])
        work = [brief.DATABASE_WORK] * len(others)
        return summary(simulate_limited(others, work, places, line_limit(design)), work, places, seconds)
    mixed = sorted([(t, hold, True) for t in buyers] + [(t, brief.DATABASE_WORK, False) for t in others])
    arrivals, work, is_buyer = (list(column) for column in zip(*mixed))
    waits = simulate_limited(arrivals, work, places, line_limit(design))
    busy = summary(waits, work, places, seconds)["busy"]
    not_buyers = [w for w, buyer in zip(waits, is_buyer) if not buyer]
    return summary(not_buyers, [0.0] * len(not_buyers), places, seconds) | {"busy": busy}


def harbour_day(design: dict) -> dict:
    """No news for 40 minutes from the start of the storm. misled: status views that wrongly say "runs as planned"."""
    changes_at = brief.SILENCE if design["silent_after_minutes"] is None else design["silent_after_minutes"]
    views = [brief.storm_rate(minute) * 60 * brief.STATUS_SHARE for minute in range(brief.SILENCE)]
    misled = sum(v for minute, v in enumerate(views) if brief.NEWS_LIMIT <= minute < changes_at)
    return {"requests": round(sum(views)), "misled": round(misled)}


def play(design: dict, day: str, seed: int) -> dict:
    if day == "calm":
        rate = peak_rate(brief.CALM_VISITORS * brief.CALM_REQUESTS, brief.PEAK_FACTOR)
        return page_day(design, rate, 3600, seed)
    if day == "storm":
        return page_day(design, brief.storm_rate(0), 300, seed)
    if day == "restart":
        return page_day(design, brief.storm_rate(0), 300, seed, store_gone=(60, 120))
    if day == "payment":
        return payment_day(design, seed)
    if day == "harbour":
        return harbour_day(design)
    raise ValueError(f"unknown day: {day}")


def passes(result: dict) -> bool:
    if "misled" in result:
        return result["misled"] == 0
    return result["lost"] <= brief.MOST_LOST


def check_hand_sums() -> None:
    """The sums of the lesson."""
    assert round(peak_rate(brief.CALM_VISITORS * brief.CALM_REQUESTS, brief.PEAK_FACTOR), 1) == 8.3
    assert brief.storm_rate(0) == 1000 and round(brief.storm_rate(20)) == 333
    for seconds_of_work, count, dollars in ((10.0, 18, 2628), (1.45, 4, 584), (1.0, 3, 438)):
        assert machines(seconds_of_work, 1) == count
        assert round(monthly_cost(count, brief.DOLLARS_PER_HOUR)) == dollars


def main() -> None:
    check_hand_sums()
    wanted = sys.argv[1:] or DAYS
    for day in wanted:
        if day not in DAYS:
            sys.exit(f"unknown day: {day}. Choose from {', '.join(DAYS)}")
    design = load_design()
    for day in wanted:
        print(day)
        for seed in SEEDS if day != "harbour" else [0]:
            r = play(design, day, seed)
            if day == "harbour":
                print(f"   {r['requests']:,} status views in {brief.SILENCE} minutes, {r['misled']:,} of them misled", end="")
            else:
                print(f"   seed {seed}: {r['requests']:>8,} requests   lost {r['lost']:>6.1%}   "
                      f"slowest 1% wait {r['slowest']:>7.2f} s   busy {r['busy']:>5.0%}", end="")
            print("   pass" if passes(r) else "   FAIL")


if __name__ == "__main__":
    main()
