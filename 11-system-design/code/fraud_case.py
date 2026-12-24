"""Lesson 11.13, payment fraud and ad auctions: not run in full yet; a very small version was started once to see that it does not crash.

Part 1 compares ways to decide on made-up payments whose true chance of fraud is
known. Part 2 runs made-up ad auctions with wrong click predictions.

All costs, rates and prices are example values. Standard library only.
"""

import heapq
import math
import random

LOSS, BLOCKED, CHECK = 80.0, 5.0, 2.0     # missed fraud, good customer blocked, manual check
SLOTS_PER_PAYMENT = 3_200 / 10_000_000    # checks we can do for each payment
PAYMENTS = 200_000                        # one simulated day
REPORTED = 0.4                            # share of fraud already reported at training time
SEEDS = range(10)


def costs(p: float, loss: float = LOSS, check: float = CHECK, catch: float = 1.0) -> dict[str, float]:
    """Expected dollars of each action. `catch` is the share of fraud a reviewer sees."""
    return {
        "allow": p * loss,
        "check": check + (1 - catch) * p * loss,
        "block": (1 - p) * BLOCKED,
    }


def band(loss: float = LOSS, check: float = CHECK, catch: float = 1.0) -> tuple[float, float] | None:
    """The chances between which a check is cheapest, or None if it never is."""
    low = check / (catch * loss)
    high = (BLOCKED - check) / (BLOCKED + (1 - catch) * loss)
    return (low, high) if low < high else None


def gain_of_check(p: float) -> float:
    """Dollars saved by a check, against the better of allow and block."""
    c = costs(p)
    return min(c["allow"], c["block"]) - c["check"]


def decide(predicted: list[float], slots: int) -> list[str]:
    """Checks go where they save most. Everything else is allowed or blocked."""
    best = heapq.nlargest(slots, range(len(predicted)), key=lambda i: gain_of_check(predicted[i]))
    chosen = {i for i in best if gain_of_check(predicted[i]) > 0}
    turn = BLOCKED / (BLOCKED + LOSS)
    return ["check" if i in chosen else "block" if p > turn else "allow"
            for i, p in enumerate(predicted)]


def day_cost(actions: list[str], true_p: list[float]) -> float:
    """Expected dollars, using the true chances, so luck in the labels plays no part."""
    return sum(costs(p)[action] for action, p in zip(actions, true_p))


def reliability_table(predicted: list[float], happened: list[int],
                      edges: list[float]) -> list[tuple[float, float, int, float, int]]:
    """(from, to, rows, events we predicted, events we saw) for each group of predictions."""
    rows = []
    for low, high in zip(edges, edges[1:]):
        inside = [(p, y) for p, y in zip(predicted, happened) if low <= p < high]
        rows.append((low, high, len(inside), sum(p for p, _ in inside), sum(y for _, y in inside)))
    return rows


def log_odds(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-max(min(z, 30.0), -30.0)))


def fit_platt(predicted: list[float], happened: list[int], steps: int = 25) -> tuple[float, float]:
    """Slope a and shift b, so that sigmoid(a * log_odds(p) + b) fits. Newton's method."""
    x = [log_odds(p) for p in predicted]
    a, b = 1.0, 0.0
    for _ in range(steps):
        ga = gb = haa = hab = hbb = 0.0
        for xi, y in zip(x, happened):
            q = sigmoid(a * xi + b)
            error, w = q - y, q * (1 - q)
            ga, gb = ga + error * xi, gb + error
            haa, hab, hbb = haa + w * xi * xi, hab + w * xi, hbb + w
        det = haa * hbb - hab * hab
        if det < 1e-12:
            raise ValueError("cannot fit: too few events or only one predicted value")
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-9:
            break
    return a, b


def make_day(n: int, rng: random.Random) -> tuple[list[float], list[int]]:
    """True chances with an average of 0.1%, and what happened."""
    true_p = [rng.betavariate(0.01, 9.99) for _ in range(n)]
    return true_p, [int(rng.random() < p) for p in true_p]


def auction(ads: list[tuple[float, float]], floor: float) -> int | None:
    """Ads are (bid for a click, predicted click chance). Return the winner's place, or None."""
    worth = [bid * p for bid, p in ads]
    best = max(range(len(ads)), key=worth.__getitem__)
    return best if worth[best] >= floor else None


def fraud_part() -> None:
    names = ["block or allow, true chances", "queue, true chances", "queue, late labels", "queue, repaired"]
    results = {name: [] for name in names}
    for seed in SEEDS:
        rng = random.Random(seed)
        old_p, old_y = make_day(PAYMENTS, rng)       # fully reported by now: repair on this
        true_p, _ = make_day(PAYMENTS, rng)          # score on this
        a, b = fit_platt([p * REPORTED for p in old_p], old_y)
        late = [p * REPORTED for p in true_p]
        repaired = [sigmoid(a * log_odds(p) + b) for p in late]
        slots = round(PAYMENTS * SLOTS_PER_PAYMENT)
        plans = [decide(true_p, 0), decide(true_p, slots), decide(late, slots), decide(repaired, slots)]
        for name, actions in zip(names, plans):
            results[name].append(day_cost(actions, true_p) / PAYMENTS * 1000)
        if seed == SEEDS[0]:
            print("late labels, first seed: predicted range, rows, events predicted, events seen")
            for row in reliability_table([p * REPORTED for p in old_p], old_y, [0, 0.01, 0.025, 0.06, 0.2, 1]):
                print(f"  {row[0]:5.3f} to {row[1]:5.3f}{row[2]:9,}{row[3]:9.1f}{row[4]:6}")
    print("\ndollars per 1,000 payments: mean, lowest and highest over the seeds")
    for name, values in results.items():
        print(f"  {name:<30}{sum(values) / len(values):8.2f}{min(values):8.2f}{max(values):8.2f}")


def ads_part(rounds: int = 20_000, floor: float = 0.015) -> None:
    rng = random.Random(0)
    wrong = {
        "true": lambda p: p,
        "halved": lambda p: p / 2,
        "one point too high": lambda p: p + 0.01,
    }
    worth = dict.fromkeys(wrong, 0.0)
    empty = dict.fromkeys(wrong, 0)
    for _ in range(rounds):
        ads = [(rng.uniform(0.3, 3.0), rng.uniform(0.002, 0.03)) for _ in range(3)]
        for name, change in wrong.items():
            winner = auction([(bid, change(p)) for bid, p in ads], floor)
            if winner is None:
                empty[name] += 1
            else:
                worth[name] += ads[winner][0] * ads[winner][1]
    print("\nads: true worth shown for 1,000 places, and places left empty")
    for name in wrong:
        print(f"  {name:<20}{worth[name] / rounds * 1000:8.2f}{empty[name]:8,}")


if __name__ == "__main__":
    fraud_part()
    ads_part()
