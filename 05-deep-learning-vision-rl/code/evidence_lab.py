"""How much does a test prove? Ranges, rare cases, simulators and a release gate (lesson 5.43).

What was tried on 24 December 2026: `hand`, `films` and `sim`, from start to end on a CPU. All data
is drawn at random with a known truth. No camera, robot or trained model was tested.
The Final Project (lesson 5.44) imports group_range and gate.

    python code/evidence_lab.py hand     checks the sums of the lesson
    python code/evidence_lab.py films    how often two kinds of range contain the truth
    python code/evidence_lab.py sim      what 40 real trips add to 10,000 simulated ones
"""
import argparse
import math

import numpy as np

from world_model_lab import wilson


# ---------- 1. Things that belong together ----------
def effective_n(n, per_group, similarity):
    """How many independent results n results are worth, in groups of equal size.

    `similarity` is the intraclass correlation: 0 if groups do not matter, 1 if all results
    of a group are equal.
    """
    return n / (1 + (per_group - 1) * similarity)


def similarity_of(right, groups):
    """Intraclass correlation of the results, for groups of equal size (one-way ANOVA)."""
    right, (names, codes) = np.asarray(right, float), np.unique(groups, return_inverse=True)
    size = len(right) / len(names)
    means = np.bincount(codes, weights=right) / np.bincount(codes)
    between = size * means.var(ddof=1)
    within = ((right - means[codes]) ** 2).sum() / (len(right) - len(names))
    return (between - within) / (between + (size - 1) * within)


def plain_range(right):
    """Mean and 95% range (Wilson) if every result were independent."""
    right = np.asarray(right, float)
    return (float(right.mean()), *wilson(right.sum(), len(right)))


def group_range(right, groups, rounds=2000, seed=0):
    """Mean and 95% bootstrap range, drawing whole groups: films, days, trips, seeds.

    `right` may be any number per result, also a difference of two systems on the same results.
    """
    right = np.asarray(right, float)
    names, codes = np.unique(groups, return_inverse=True)
    total, count = np.bincount(codes, weights=right), np.bincount(codes)
    pick = np.random.default_rng(seed).integers(len(names), size=(rounds, len(names)))
    means = total[pick].sum(1) / count[pick].sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(right.mean()), float(low), float(high)


# ---------- 2. What people feel ----------
def per_hour(rate, per_second):
    return rate * per_second * 3600


def events(flags, min_length=1):
    """Joins neighbouring flagged pictures. Returns (first, last) of each run that is long enough."""
    padded = np.concatenate([[0], np.asarray(flags, int), [0]])
    starts, ends = np.flatnonzero(np.diff(padded) == 1), np.flatnonzero(np.diff(padded) == -1)
    return [(int(a), int(b - 1)) for a, b in zip(starts, ends) if b - a >= min_length]


def at_least(need, window, rate):
    """Chance that `need` or more of `window` INDEPENDENT pictures are flagged."""
    return sum(math.comb(window, k) * rate ** k * (1 - rate) ** (window - k)
               for k in range(need, window + 1))


# ---------- 3. Rare cases ----------
def weighted_rate(rates, shares, counts):
    """Total rate from separate tests of each kind of case, and half of its 95% range."""
    rates, shares, counts = (np.asarray(x, float) for x in (rates, shares, counts))
    if not math.isclose(shares.sum(), 1):
        raise ValueError("the shares must add up to 1")
    error = math.sqrt((shares ** 2 * rates * (1 - rates) / counts).sum())
    return float(shares @ rates), 1.96 * error


def at_most(tries, chance=0.05):
    """The largest true rate that still gives no failure in `tries` with this chance."""
    return 1 - chance ** (1 / tries)


# ---------- 4. A simulator and a few real tries ----------
def corrected(sim_all, sim_pairs, real_pairs):
    """Real success rate from many simulated tries and a few situations tried in both worlds.

    Returns the corrected rate and half of its 95% range. With only a few pairs that differ,
    this simple range is too narrow.
    """
    sim_all, gap = np.asarray(sim_all, float), np.asarray(real_pairs, float) - np.asarray(sim_pairs, float)
    error = math.sqrt(gap.var() / len(gap) + sim_all.var() / len(sim_all))
    return float(sim_all.mean() + gap.mean()), 1.96 * error


# ---------- 5. Many slices, and the gate ----------
def unlucky(slices, level=0.05):
    """Chance that at least one of several unchanged, independent slices fails by luck."""
    return 1 - (1 - level) ** slices


def gate(results, limits):
    """Compares results with limits that were written before. Returns (passed, lines).

    results: {name: (value, low, high)} or {name: value} if there is no range
    limits:  {name: ("min", number)} or {name: ("max", number)}
    A line passes only if the bad end of its range is inside the limit.
    """
    lines, passed = [], True
    for name, (kind, limit) in limits.items():
        if kind not in ("min", "max"):
            raise ValueError(f"{name}: a limit is ('min', x) or ('max', x)")
        if name not in results:
            verdict, shown = "missing", "no result"
        else:
            result = results[name]
            value, low, high = result if isinstance(result, (tuple, list)) else (result,) * 3
            bad, good = (low, high) if kind == "min" else (high, low)
            inside = (lambda x: x >= limit) if kind == "min" else (lambda x: x <= limit)
            verdict = "passes" if inside(bad) else "undecided" if inside(good) else "fails"
            shown = f"{value:.4g} ({low:.4g} to {high:.4g})"
        passed &= verdict == "passes"
        lines.append(f"{name}: {verdict}, {shown}, {kind} {limit:.4g}")
    return passed, lines


# ---------- commands ----------
def the_forty_films():
    """2,000 pictures in 40 films. Two films have 10 wrong pictures each."""
    right, films = np.ones((40, 50)), np.repeat(np.arange(40), 50)
    right[:2, :10] = 0
    return right.reshape(-1), films


def hand():
    near = lambda a, b, tol: abs(a - b) <= tol
    right, films = the_forty_films()
    assert right.mean() == 0.99
    means = right.reshape(40, 50).mean(1)
    error = means.std(ddof=1) / math.sqrt(40)
    assert near(means.var(ddof=1), 0.00195, 1e-5) and near(error, 0.0070, 5e-5)
    assert near(1.96 * error, 0.0137, 1e-4)
    assert near(1.96 * math.sqrt(0.99 * 0.01 / 2000), 0.0044, 1e-4)
    assert near(0.0099 / error ** 2, 203, 0.5) and near(effective_n(2000, 50, 0.18), 204, 0.5)
    assert near(similarity_of(right, films), 0.18, 0.01)
    _, low, high = group_range(right, films)
    assert near(low, 0.975, 0.0051) and high == 1
    assert near(effective_n(1200, 50, 0.5), 47, 0.1)

    assert near(per_hour(0.001, 10), 36, 1e-9) and near(36000 * at_least(3, 5, 0.001), 0.00036, 1e-5)
    assert events([0, 1, 1, 0, 1, 0, 1, 1, 1]) == [(1, 2), (4, 4), (6, 8)]
    assert events([0, 1, 1, 0, 1, 0, 1, 1, 1], 3) == [(6, 8)] and events([0, 0]) == []
    assert near(per_hour(0.0002, 15) * 8, 86.4, 1e-9)

    total, half = weighted_rate([0.01, 0.05, 0.15], [0.95, 0.04, 0.01], [200] * 3)
    assert near(total, 0.013, 1e-9) and near(half, 0.013, 5e-4)
    assert near(1.96 * math.sqrt(0.013 * 0.987 / 600), 0.009, 1e-4)
    total, _ = weighted_rate([2 / 300, 12 / 300, 30 / 300], [0.95, 0.04, 0.01], [300] * 3)
    assert near(total, 0.0089, 5e-5)
    assert near(at_most(60), 0.05, 0.002) and near(at_most(3000), 0.001, 1e-5)
    assert near(at_most(3), 0.63, 0.002)

    sim_all = np.r_[np.ones(9600), np.zeros(400)]
    real = np.r_[np.zeros(5), np.ones(35)]
    case_a, half_a = corrected(sim_all, np.r_[0, np.ones(39)], real)
    case_b, half_b = corrected(sim_all, np.r_[np.zeros(4), np.ones(36)], real)
    assert near(case_a, 0.86, 1e-9) and near(half_a, 0.093, 5e-4)
    assert near(case_b, 0.935, 1e-9) and near(half_b, 0.049, 5e-4)
    assert near(1.96 * real.std() / math.sqrt(40), 0.102, 5e-4)
    assert near(unlucky(20), 0.64, 0.002)

    good = {"right": (0.991, 0.986, 0.995), "hand": (4 / 60, *wilson(4, 60)), "time": 70}
    limits = {"right": ("min", 0.983), "hand": ("max", 0.10), "time": ("max", 100)}
    passed, lines = gate(good, limits)
    assert not passed and [line.split(": ")[1].split(",")[0] for line in lines] == [
        "passes", "undecided", "passes"]
    assert near(wilson(3, 200)[1], 0.043, 5e-4)
    assert gate({}, limits)[0] is False and gate({**good, "hand": 0.05}, limits)[0]
    print("All sums of the lesson hold.")


def films(sets, truth=0.97, similarity=0.2, per_film=50):
    """Many test sets from one camera with a known truth. Counts the ranges that contain it."""
    rng = np.random.default_rng(0)
    spread = 1 / similarity - 1                    # Beta(a, b) has similarity 1 / (a + b + 1)
    print(f"truth {truth:.0%} right, similarity {similarity}, {sets} test sets each")
    print("films  pictures  plain range holds it  width   group range holds it  width")
    for count in (10, 40, 160):
        names, hits, widths = np.repeat(np.arange(count), per_film), np.zeros(2), np.zeros(2)
        for i in range(sets):
            rates = rng.beta(truth * spread, (1 - truth) * spread, count)
            right = rng.random((count, per_film)) < rates[:, None]
            ranges = plain_range(right.reshape(-1)), group_range(right.reshape(-1), names, 500, i)
            hits += [low <= truth <= high for _, low, high in ranges]
            widths += [high - low for _, low, high in ranges]
        plain, group = hits / sets
        print(f"{count:5}  {count * per_film:8}  {plain:20.0%}  {widths[0] / sets:.3f}   "
              f"{group:20.0%}  {widths[1] / sets:.3f}")


def sim(rounds, pairs=40, real_fails=0.12, sim_fails=0.04):
    """The simulator repeats the real result with chance `copies`. Else it fails on its own,
    in cases that have nothing to do with the real ones, and less often: it is too friendly."""
    rng = np.random.default_rng(0)
    truth = 1 - real_fails
    print(f"truth {truth:.0%} good, {pairs} pairs, {rounds} rounds")
    print("simulator agrees   half range: corrected  real alone   holds it: corrected  real alone")
    for name, copies in (("a lot", 0.9), ("a little", 0.4), ("not at all", 0.0)):
        halves, hits = np.zeros(2), np.zeros(2)
        for _ in range(rounds):
            real = rng.random(pairs) >= real_fails
            own = rng.random(pairs) >= sim_fails
            simulated = np.where(rng.random(pairs) < copies, real, own)
            many = rng.random(10_000) >= copies * real_fails + (1 - copies) * sim_fails
            rate, half = corrected(many, simulated, real)
            alone = 1.96 * real.std() / math.sqrt(pairs)
            halves += half, alone
            hits += abs(rate - truth) <= half, abs(real.mean() - truth) <= alone
        halves, hits = halves / rounds, hits / rounds
        print(f"{name:15}   {halves[0]:21.3f}  {halves[1]:10.3f}   {hits[0]:19.0%}  {hits[1]:10.0%}")


def main():
    parser = argparse.ArgumentParser(description="How much evidence is enough?")
    parser.add_argument("command", choices=["hand", "films", "sim"])
    parser.add_argument("--sets", type=int, default=1000, help="test sets or rounds to draw")
    parser.add_argument("--similarity", type=float, default=0.2, help="between 0 and 1, for films")
    args = parser.parse_args()
    if args.command == "hand":
        hand()
    elif args.command == "films":
        if not 0 < args.similarity < 1:
            parser.error("--similarity must lie between 0 and 1")
        films(args.sets, similarity=args.similarity)
    else:
        sim(args.sets)


if __name__ == "__main__":
    main()
