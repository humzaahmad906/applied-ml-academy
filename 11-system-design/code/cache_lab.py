"""Not run in full for the lesson. Caches in plain Python: LRU, expiry, a crowd at one key, a restart (lesson 11.6).

python code/cache_lab.py            # all five experiments, plain Python, no packages

Only toy checks were made: the functions on a few keys, and the experiments with very small settings.
The database here is a counter. The lab counts calls; it does not measure real speed.
"""
import hashlib
import itertools
import json
import random
import threading
import time
from collections import OrderedDict

from queue_lab import poisson_arrivals, simulate_queue

ITEMS, REQUESTS = 10_000, 200_000
SEEDS = range(5)


# ---------- 1. Two caches with a fixed number of places ----------
class LRU:
    """When it is full, it drops the key that was used longest ago."""

    def __init__(self, places: int):
        if places < 1:
            raise ValueError("places must be at least 1")
        self.places, self.data = places, OrderedDict()

    def get(self, key, load):
        """Return (value, hit)."""
        if key in self.data:
            self.data.move_to_end(key)             # now the newest
            return self.data[key], True
        value = load(key)
        self.data[key] = value
        if len(self.data) > self.places:
            self.data.popitem(last=False)          # the oldest
        return value, False


class RandomOut:
    """When it is full, it drops any key. The honest rival: it remembers nothing about use."""

    def __init__(self, places: int, rng: random.Random):
        if places < 1:
            raise ValueError("places must be at least 1")
        self.places, self.rng, self.data, self.keys = places, rng, {}, []

    def get(self, key, load):
        if key in self.data:
            return self.data[key], True
        value = load(key)
        if len(self.keys) < self.places:
            self.keys.append(key)
        else:
            spot = self.rng.randrange(self.places)
            del self.data[self.keys[spot]]
            self.keys[spot] = key
        self.data[key] = value
        return value, False


def hit_rate(cache, keys, skip=0) -> float:
    """Share of the requests after the first `skip` that were found in the cache."""
    hits = [cache.get(key, lambda k: k)[1] for key in keys]
    return sum(hits[skip:]) / len(hits[skip:])


def requested_keys(count: int, items: int, flat: bool, seed: int) -> list[int]:
    """flat: all items equally popular. Otherwise item number r is asked for in proportion to 1/r."""
    rng = random.Random(seed)
    if flat:
        return [rng.randint(1, items) for _ in range(count)]
    totals = list(itertools.accumulate(1 / r for r in range(1, items + 1)))
    return rng.choices(range(1, items + 1), cum_weights=totals, k=count)


def best_fixed(places: int, items: int, flat: bool) -> float:
    """Hit rate of a cache that always holds the most popular items. Needs knowledge you do not have."""
    if flat:
        return places / items
    return sum(1 / r for r in range(1, places + 1)) / sum(1 / r for r in range(1, items + 1))


# ---------- 2. Expiry, and one refill at a time ----------
class ExpiringCache:
    """Keeps a value for `keep` seconds. With share=True only one thread refills a key, the others wait."""

    def __init__(self, load, keep: float, share: bool = True, clock=time.monotonic):
        self.load, self.keep, self.share, self.clock = load, keep, share, clock
        self.data, self.locks, self.guard = {}, {}, threading.Lock()

    def fresh(self, key):
        entry = self.data.get(key)
        return entry if entry and self.clock() < entry[1] else None

    def refill(self, key):
        value = self.load(key)
        self.data[key] = (value, self.clock() + self.keep)
        return value

    def get(self, key):
        entry = self.fresh(key)
        if entry:
            return entry[0]
        if not self.share:
            return self.refill(key)
        with self.guard:
            lock = self.locks.setdefault(key, threading.Lock())
        with lock:
            entry = self.fresh(key)                # look again: somebody may have filled it while we waited
            return entry[0] if entry else self.refill(key)


def expiry_hit_rate(arrivals: list[float], keep: float) -> float:
    """One key, refilled at once on a miss. Share of requests that find a fresh value."""
    hits, good_until = 0, -1.0
    for now in arrivals:
        if now < good_until:
            hits += 1
        else:
            good_until = now + keep
    return hits / len(arrivals)


# ---------- 3. Keys, and which cache machine holds them ----------
def cache_key(kind: str, *, who: str, version: str, **inputs) -> str:
    """who and version have no default, so forgetting them is an error. Write who="everyone" on purpose."""
    text = json.dumps([kind, who, version, inputs], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def number(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def by_remainder(key: str, machines: list[str]) -> str:
    return machines[number(key) % len(machines)]


def by_highest(key: str, machines: list[str]) -> str:
    """Every machine gets a score for this key, and the highest wins (rendezvous hashing)."""
    return max(machines, key=lambda name: number(f"{name}|{key}"))


def share_moved(place, keys: list[str], before: list[str], after: list[str]) -> float:
    return sum(place(k, before) != place(k, after) for k in keys) / len(keys)


# ---------- 4. Experiments ----------
def spread(values):
    return f"{min(values):.1%} to {max(values):.1%}"


def experiment_popularity():
    print(f"1. Hit rate, {ITEMS:,} items. No cache: 0%. First half of each run not counted")
    for flat in (False, True):
        print(f"\n{'flat' if flat else 'uneven (1/rank)'} popularity")
        print(f"{'places':>8}{'LRU':>20}{'random out':>20}{'best fixed set':>18}")
        for places in (ITEMS // 100, ITEMS // 10, ITEMS // 2):
            lru, rand = [], []
            for seed in SEEDS:
                keys = requested_keys(REQUESTS, ITEMS, flat, seed)
                lru.append(hit_rate(LRU(places), keys, REQUESTS // 2))
                rand.append(hit_rate(RandomOut(places, random.Random(seed)), keys, REQUESTS // 2))
            print(f"{places:>8}{spread(lru):>20}{spread(rand):>20}{best_fixed(places, ITEMS, flat):>18.1%}")


def experiment_expiry(hours=200):
    print("\n2. One key with expiry. Requests a minute, minutes kept, formula, simulated")
    for rate, keep in ((2, 5), (2, 0.5), (0.002, 5)):
        rates = [expiry_hit_rate(poisson_arrivals(rate, max(hours * 60, 2000 / rate), seed), keep) for seed in SEEDS]
        print(f"{rate:>8}{keep:>8}{rate * keep / (1 + rate * keep):>10.1%}{spread(rates):>20}")


def experiment_crowd(rate=500, refill=0.2, connections=10):
    print(f"\n3. One key expires. {rate} requests a second want it, a refill takes {refill} s")
    for shared in (False, True):
        calls, clear = [], []
        for seed in SEEDS:
            arrivals = poisson_arrivals(rate, 5, seed)
            until = arrivals[0] + refill           # from then on the value is in the cache
            asked = [a for a in arrivals if a < until]
            if shared:
                asked = asked[:1]
            waits = simulate_queue(asked, [refill] * len(asked), connections)
            calls.append(len(asked))
            clear.append(max(a + w + refill for a, w in zip(asked, waits)) - asked[0])
        print(f"{'one refill' if shared else 'everyone refills':18} calls {min(calls)} to {max(calls)}, "
              f"database busy with it for {min(clear):.1f} to {max(clear):.1f} s")


def experiment_threads(threads=50):
    print(f"\n4. {threads} real threads ask for one missing key")
    for share in (False, True):
        calls = itertools.count()
        made = []

        def slow_load(key):
            made.append(next(calls))
            time.sleep(0.05)
            return key

        cache, start = ExpiringCache(slow_load, keep=60, share=share), threading.Barrier(threads)

        def ask():
            start.wait()
            cache.get("front page")

        group = [threading.Thread(target=ask) for _ in range(threads)]
        for t in group:
            t.start()
        for t in group:
            t.join()
        print(f"{'one refill' if share else 'everyone refills':18} {len(made)} calls")


def experiment_restart(rate=1000, places=ITEMS // 2, warm=100, after=60):
    print(f"\n5. {rate} requests a second. The cache is emptied after {warm} s. Database calls in each second")
    keys = requested_keys(rate * (warm + after), ITEMS, False, 0)
    cache, calls = LRU(places), []
    for second in range(warm + after):
        if second == warm:
            cache = LRU(places)
        part = keys[second * rate:(second + 1) * rate]
        calls.append(sum(not cache.get(k, lambda x: x)[1] for k in part))
    print(f"average of the last 10 s before: {sum(calls[warm - 10:warm]) / 10:.0f}")
    for s in (0, 1, 2, 5, 10, 20, 30, 59):
        if s < after:
            print(f"second {s + 1:>2} after: {calls[warm + s]}")
    names = [f"cache-{i}" for i in range(10)]
    some = [f"item-{i}" for i in range(ITEMS)]
    for label, place in (("remainder", by_remainder), ("highest score", by_highest)):
        print(f"10 cache machines, one lost, keys that move with {label}: {share_moved(place, some, names, names[:-1]):.0%}")


if __name__ == "__main__":
    experiment_popularity()
    experiment_expiry()
    experiment_crowd()
    experiment_threads()
    experiment_restart()
