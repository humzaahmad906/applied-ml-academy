"""Lesson 11.20: ten million pages a day. The full experiment has not been run yet.

Only the functions were checked, on toy inputs and with small settings.

    python code/pipeline_case.py

Part 1 prints the sums: machines for each deadline, people, money. Part 2 simulates a
queue with crashing workers, repeated messages, broken pages and a deadline, and counts
lost, doubled and late pages. All loads, speeds and prices are example values.
Needs only the standard library, and sums_lab.py from lesson 11.4.
"""

import heapq
import itertools
import math
import random
from collections import Counter
from dataclasses import dataclass, replace

from sums_lab import machines

PAGES = 10e6
PER_GPU = 2             # pages a second
BUSY = 0.8
FIXED_PRICE = 3.00      # dollars an hour
CHEAP_PRICE = 1.20      # dollars an hour, may be taken away
WAGE = 20.00            # dollars an hour
USEFUL_HOURS = 7        # checking hours in one person's day
SEEDS = range(5)


# Part 1: the sums

def gpus_needed(pages, hours):
    """GPUs that finish `pages` within `hours`, without a spare."""
    return machines(pages / (hours * 3600), PER_GPU, target_busy=BUSY, spare=0)


def hours_to_finish(pages, gpus):
    """Hours of work, if there is always a page waiting."""
    return pages / (gpus * PER_GPU * BUSY) / 3600


def checking(pages, share, minutes):
    """Return (hours, people, dollars) a day for checking by hand."""
    hours = pages * share * minutes / 60
    return hours, math.ceil(round(hours / USEFUL_HOURS, 9)), hours * WAGE


def print_sums():
    for hours in (24, 22, 18, 8):
        count = gpus_needed(PAGES, hours)
        print(f"{hours:>2} hours: {PAGES / hours / 3600:6.1f} pages a second, {count} GPUs")
    print(f"73 GPUs need {hours_to_finish(PAGES, 73):.1f} hours")
    for share in (0.03, 0.029, 0.003):
        hours, people, dollars = checking(PAGES, share, 1)
        print(f"check {share:.1%}: {hours:,.0f} hours, {people} people, {dollars:,.0f} dollars a day")
    count = gpus_needed(PAGES, 18)
    print(f"cheap machines: {count * 18 * CHEAP_PRICE:,.0f} dollars a day")
    print(f"fixed machines: {count * 24 * FIXED_PRICE:,.0f} dollars a day")
    print(f"22:00, 4 million pages left, 8 hours: {gpus_needed(4e6, 8)} fixed GPUs")


# Part 2: the pipeline

@dataclass(frozen=True)
class Plan:
    delete_first: bool = False      # delete the message before the work instead of after it
    keyed: bool = True              # one row per page, however often it is written
    max_tries: int | None = 3       # then the page goes to the side queue
    retry_alone: bool = True        # a page that failed before gets a batch of its own


@dataclass(frozen=True)
class World:
    pages: int = 20_000
    workers: int = 10
    seconds_per_page: float = 0.5
    batch: int = 32
    broken: float = 0.001           # share of pages that crash the worker, every time
    crash: float = 0.02             # chance that a batch is lost for another reason
    delete_lost: float = 0.01       # chance that the work is saved but the delete is not
    restart: float = 60.0
    hidden: float = 60.0            # seconds before an undeleted message comes back
    deadline: float = 1_500.0
    stop: float = 6_000.0           # end of the simulation


def run(world, plan, seed):
    """Simulate one day. Return counts of lost, doubled, late, side and innocent pages."""
    rng = random.Random(seed)
    broken = {page for page in range(world.pages) if rng.random() < world.broken}
    order = itertools.count()
    queue = [(0.0, next(order), page, 0) for page in range(world.pages)]   # visible at, order, page, tries
    heapq.heapify(queue)
    free = [(0.0, worker) for worker in range(world.workers)]
    heapq.heapify(free)
    rows, first_done, side = Counter(), {}, set()

    while queue:
        now, worker = heapq.heappop(free)
        now = max(now, queue[0][0])
        if now >= world.stop:
            break
        batch = take_batch(queue, now, world.batch, plan.retry_alone)
        end = now + len(batch) * world.seconds_per_page

        if any(page in broken for page, _ in batch) or rng.random() < world.crash:
            crashed = now + rng.random() * (end - now)
            if not plan.delete_first:
                for page, tries in batch:
                    if plan.max_tries is not None and tries + 1 >= plan.max_tries:
                        side.add(page)
                    else:
                        heapq.heappush(queue, (now + world.hidden, next(order), page, tries + 1))
            heapq.heappush(free, (crashed + world.restart, worker))
            continue

        for page, _ in batch:
            rows[page] = 1 if plan.keyed else rows[page] + 1
            first_done.setdefault(page, end)
        if not plan.delete_first and rng.random() < world.delete_lost:
            for page, tries in batch:
                heapq.heappush(queue, (max(end, now + world.hidden), next(order), page, tries + 1))
        heapq.heappush(free, (end, worker))

    side -= set(rows)               # a page with a result needs no attention
    return {
        "lost": world.pages - len(rows) - len(side),
        "doubled": sum(count > 1 for count in rows.values()),
        "late": sum(end > world.deadline for end in first_done.values()),
        "side": len(side),
        "innocent": len(side - broken),
    }


def take_batch(queue, now, size, retry_alone):
    """Take up to `size` visible messages as (page, tries)."""
    batch = []
    while queue and queue[0][0] <= now and len(batch) < size:
        failed_before = queue[0][3] > 0
        if retry_alone and failed_before and batch:
            break
        _, _, page, tries = heapq.heappop(queue)
        batch.append((page, tries))
        if retry_alone and failed_before:
            break
    return batch


def main():
    print_sums()
    good = Plan()
    plans = {
        "delete first": replace(good, delete_first=True),
        "delete after, add a row": replace(good, keyed=False),
        "no limit on tries": replace(good, max_tries=None),
        "limit, retry in batches": replace(good, retry_alone=False),
        "all four rules": good,
    }
    print(f"\nlowest to highest of {len(SEEDS)} seeds")
    names = ("lost", "doubled", "late", "side", "innocent")
    print(f"{'':<26}" + "".join(f"{name:>16}" for name in names))
    for label, plan in plans.items():
        results = [run(World(), plan, seed) for seed in SEEDS]
        cells = (f"{min(r[n] for r in results):,} to {max(r[n] for r in results):,}" for n in names)
        print(f"{label:<26}" + "".join(f"{cell:>16}" for cell in cells))


if __name__ == "__main__":
    main()
