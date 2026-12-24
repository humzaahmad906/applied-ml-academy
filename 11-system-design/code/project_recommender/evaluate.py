"""Not run yet at its full size. The tests of project 1. Tried only on toy settings.

uv pip install numpy
python code/project_recommender/evaluate.py sums     # sizes on paper, no simulation
python code/project_recommender/evaluate.py dev      # choose the settings, as often as you like
python code/project_recommender/evaluate.py test     # new worlds, once
python code/project_recommender/evaluate.py load     # the busy hour, a restarted cache, ten times the load
"""
import heapq
import json
import sys
from pathlib import Path

import numpy as np

# reader_app comes first: it adds the folder with the labs to the path
from reader_app import SLOTS, Recommender, old_system_log, page_value
from queue_lab import percentile, poisson_arrivals, simulate_queue
from ranking_lab import make_world
from sums_lab import machines, monthly_cost, peak_rate

HERE = Path(__file__).resolve().parent
SETTINGS, RESULTS = HERE / "settings.json", HERE / "results_test.json"

# ---------- The pass mark. Change it now if you must, not after the test ----------
MARK = {
    "gain over popular articles": 0.10,         # at least, and above 0 in every world
    "gain over the first stage alone": 0.10,    # at least, and above 0 in every world
    "full pages, with the 40% rule": 1.00,      # at least
    "clicks lost to shuffled pages": 0.01,      # at most
    "popular page: the peak": 0.01,             # at most this share of readers
    "popular page: one core lost": 0.01,        # at most
    "popular page: cache restarts": 0.10,       # at most
}

# ---------- The world ----------
USERS, ITEMS, PAGES = 1500, 3000, 30
SHARE = 0.05                                    # shuffled pages
DEV_SEEDS, TEST_SEEDS = range(3), range(100, 110)
DEPTHS, FOLLOW_SHARES = (50, 100, 200, 500), (0.0, 0.25, 0.5)

# ---------- The load. Example values, replace them by your own ----------
READERS, OPENS, PEAK_FACTOR = 3e6, 4, 4
FIRST_STAGE, PER_ITEM, FROM_CACHE = 0.010, 20e-6, 0.001     # seconds of work on one core
HITS, REFILL = 0.6, 120.0                       # share answered from the cache, seconds to fill it again
MAX_WAIT = 0.050                                # a longer wait gives the popular page
CORE_HOUR = 0.05                                # example price in dollars
LOAD_SECONDS, LOAD_SEEDS = 180, range(3)


def work_on_miss(depth):
    return FIRST_STAGE + depth * PER_ITEM


def sums(depth=500):
    peak = peak_rate(READERS * OPENS, PEAK_FACTOR)
    miss = work_on_miss(depth)
    mixed = HITS * FROM_CACHE + (1 - HITS) * miss
    print(f"peak {peak:.0f} pages a second, {miss * 1000:.1f} ms without the cache, {mixed * 1000:.1f} ms with it")
    for name, work in (("counting on the cache", mixed), ("as if there were no cache", miss)):
        n = machines(peak, 1 / work)
        print(f"{name:28}{n:4} cores, {monthly_cost(n, CORE_HOUR):7.0f} dollars a month")
    rows = READERS * OPENS * SLOTS
    print(f"log: {rows / 1e6:.0f} million rows a day, {rows * 50 / 1e9:.1f} GB a day at 50 bytes each")


# ---------- Quality ----------
def build(seed, users=USERS, items=ITEMS, pages=PAGES, correct=(True,)):
    """One world, its log, and a recommender per entry of `correct`. Two thirds of the users
    train the second stage. The other third is only for scoring."""
    world = make_world(users, items, seed)
    log = old_system_log(world, pages, SHARE, seed + 1000)
    cut = users * 2 // 3
    return world, range(cut, users), [Recommender(world, log, np.arange(cut), c) for c in correct]


def average(world, users, make_page):
    return float(np.mean([page_value(world, u, make_page(u)) for u in users]))


def dev(seeds=DEV_SEEDS, **size):
    worlds = [build(s, **size) for s in seeds]
    table = {(d, f): [average(w, users, lambda u: r.page(u, d, f)) for w, users, (r,) in worlds]
             for d in DEPTHS for f in FOLLOW_SHARES}
    print("expected clicks per page, mean over worlds (lowest to highest), and work for each page")
    for (d, f), x in table.items():
        print(f"  {d:4} candidates, {f:4.0%} from follows: {np.mean(x):.3f} ({min(x):.3f} to {max(x):.3f})"
              f"  {work_on_miss(d) * 1000:.0f} ms")
    top = max(np.mean(x) for x in table.values())
    good = [k for k, x in table.items() if np.mean(x) >= 0.99 * top]    # the cheapest within 1% of the best
    depth, follow = min(good, key=lambda k: (k[0], -np.mean(table[k])))
    SETTINGS.write_text(json.dumps({"depth": depth, "follow_share": follow}))
    print(f"saved: {depth} candidates, {follow:.0%} from followed authors")


def one_world(seed, depth, follow, **size):
    world, users, (rec, raw) = build(seed, correct=(True, False), **size)
    items = len(world.item_topic)
    forbidden = np.flatnonzero(np.random.default_rng(seed + 2000).random(items) < 0.4)
    rng = np.random.default_rng(seed + 3000)
    plans = {
        "popular": lambda u: rec.popular(u),
        "first stage": lambda u: rec.first_stage_page(u),
        "two stages": lambda u: rec.page(u, depth, follow),
        "two stages, raw clicks": lambda u: raw.page(u, depth, follow),
        "two stages, shuffled page": lambda u: rng.permutation(rec.page(u, depth, follow)),
        "rule, late": lambda u: rec.page(u, depth, follow, forbidden, late_rule=True),
        "rule, early": lambda u: rec.page(u, depth, follow, forbidden),
    }
    result = {name: average(world, users, plan) for name, plan in plans.items()}
    for name in ("rule, late", "rule, early"):
        result["full pages, " + name] = float(np.mean([len(plans[name](u)) == SLOTS for u in users]))
    return result


def test(seeds=TEST_SEEDS, **size):
    if RESULTS.exists():
        sys.exit(f"{RESULTS.name} exists. The test worlds were used. New seeds are needed for a new test.")
    if not SETTINGS.exists():
        sys.exit("run dev first")
    s = json.loads(SETTINGS.read_text())
    runs = [one_world(seed, s["depth"], s["follow_share"], **size) for seed in seeds]
    RESULTS.write_text(json.dumps({"settings": s, "runs": runs}, indent=1))
    column = {k: np.array([r[k] for r in runs]) for k in runs[0]}
    for name, x in column.items():
        print(f"{name:32}{x.mean():.3f}  ({x.min():.3f} to {x.max():.3f})")
    print()
    for name, base in (("gain over popular articles", "popular"),
                       ("gain over the first stage alone", "first stage")):
        gain = column["two stages"] / column[base] - 1
        verdict(name, gain.mean(), gain.mean() >= MARK[name] and gain.min() > 0,
                f"worst world {gain.min():+.1%}", "+.1%")
    full = column["full pages, rule, early"].min()
    verdict("full pages, with the 40% rule", full, full >= MARK["full pages, with the 40% rule"], "", ".1%")
    lost = SHARE * (1 - column["two stages, shuffled page"] / column["two stages"]).mean()
    verdict("clicks lost to shuffled pages", lost, lost <= MARK["clicks lost to shuffled pages"], "", ".2%")


def verdict(name, value, good, note="", form=".1f"):
    print(f"{'pass' if good else 'FAIL':6}{name:36}{value:{form}}  (mark {MARK[name]})  {note}")


# ---------- Load ----------
def serve(arrivals, works, servers, max_wait):
    """Like simulate_queue, but a reader who would wait longer than max_wait gets the popular page
    at once. That page comes from memory and takes no place in the line. Returns None for those."""
    free_at, waits = [0.0] * servers, []
    for arrived, work in zip(arrivals, works):
        wait = max(0.0, free_at[0] - arrived)
        if wait > max_wait:
            waits.append(None)
            continue
        waits.append(wait)
        heapq.heapreplace(free_at, arrived + wait + work)
    return waits


def works_for(arrivals, miss, restart, rng):
    """Seconds of work for each request. After a restart the cache is empty and fills up evenly."""
    t = np.array(arrivals)
    hit = np.full(len(t), HITS)
    if restart is not None:
        hit = np.where(t >= restart, HITS * np.clip((t - restart) / REFILL, 0, 1), HITS)
    return np.where(rng.random(len(t)) < hit, FROM_CACHE, miss).tolist()


def load(seconds=LOAD_SECONDS, seeds=LOAD_SEEDS):
    depth = json.loads(SETTINGS.read_text())["depth"] if SETTINGS.exists() else 500
    peak, miss = peak_rate(READERS * OPENS, PEAK_FACTOR), work_on_miss(depth)
    mixed = HITS * FROM_CACHE + (1 - HITS) * miss
    plans = (("counts on the cache", machines(peak, 1 / mixed)), ("no cache in the sum", machines(peak, 1 / miss)))
    cases = (("the peak", 1, 0, None), ("one core lost", 1, 1, None),
             ("cache restarts", 1, 0, seconds / 3), ("ten times the load", 10, 0, None))
    for plan, cores in plans:
        print(f"\n{plan}: {cores} cores")
        for case, times, lost, restart in cases:
            slow, endless, popular = [], [], []
            for seed in seeds:
                arrivals = poisson_arrivals(peak * times, seconds, seed)
                works = works_for(arrivals, miss, restart, np.random.default_rng(seed + 4000))
                waits = serve(arrivals, works, cores - lost, MAX_WAIT)
                kept = [w for w in waits if w is not None]
                slow.append(percentile(kept, 99) * 1000)
                popular.append(1 - len(kept) / len(waits))
                endless.append(percentile(simulate_queue(arrivals, works, cores - lost), 99) * 1000)
            print(f"  {case:20} slowest 1% wait: {max(slow):6.1f} ms, popular page for {max(popular):6.2%}"
                  f"   without the fallback: {max(endless):9.1f} ms   (worst of {len(seeds)} seeds)")
            name = f"popular page: {case}"
            if name in MARK:
                verdict(name, max(popular), max(popular) <= MARK[name], "", ".2%")


if __name__ == "__main__":
    steps = {"sums": sums, "dev": dev, "test": test, "load": load}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]]()
