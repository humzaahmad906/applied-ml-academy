"""Run once in full on 25 December 2026, to see that it works. Two-stage ranking in a made-up world where the truth is known.

uv pip install numpy
python code/ranking_lab.py

Tried only on a toy world (a few hundred users) to check that the code works.
No result from this file is quoted in the lesson. No GPU, no downloads.
"""
from dataclasses import dataclass

import numpy as np

USERS, ITEMS, AUTHORS = 2000, 5000, 100
VIEWS = 400                     # items each user was shown in the past
LIST = 10                       # length of the page
SIZE = 16                       # numbers per vector in the first stage
DEPTHS = (20, 50, 100, 200, 500)
SECONDS_PER_ITEM = 20e-6        # example cost of the second stage, not a measurement
SEEDS = range(5)


# ---------- 1. The world ----------
@dataclass
class World:
    user_taste: np.ndarray      # (users, 8)
    item_topic: np.ndarray      # (items, 8)
    quality: np.ndarray         # (items,)
    author: np.ndarray          # (items,)
    follows: np.ndarray         # (users, authors), True if the user follows the author


def make_world(users, items, seed, authors=AUTHORS):
    rng = np.random.default_rng(seed)
    return World(
        user_taste=rng.normal(size=(users, 8)),
        item_topic=rng.normal(size=(items, 8)) / np.sqrt(8),
        quality=rng.normal(0, 0.7, items),
        author=rng.integers(authors, size=items),
        follows=rng.random((users, authors)) < 0.05,
    )


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def like_chance(world, user, items):
    """The truth: the chance that this user likes each item. A real system never sees it."""
    return sigmoid(-4 + 1.5 * world.item_topic[items] @ world.user_taste[user]
                   + world.quality[items] + 2.0 * world.follows[user, world.author[items]])


def make_log(world, views, seed):
    """Shows every user `views` random items, once each. Returns items and clicks, (users, views)."""
    rng = np.random.default_rng(seed)
    users, items = len(world.user_taste), len(world.item_topic)
    shown = np.stack([rng.choice(items, views, replace=False) for _ in range(users)])
    chance = np.stack([like_chance(world, u, shown[u]) for u in range(users)])
    return shown, (rng.random(shown.shape) < chance).astype(float)


# ---------- 2. First stage: one vector per user, one per item ----------
def batch_loss(scores, item_share=None):
    """Softmax loss with the other items of the batch as wrong answers.
    scores[i, j]: user i against item j, right answers on the diagonal.
    item_share[j]: share of all clicks that belong to item j. Given, the correction is applied.
    Returns the mean loss and its gradient for each score, before averaging."""
    if item_share is not None:
        scores = scores - np.log(item_share)
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    return float(-np.log(np.diag(p)).mean()), p - np.eye(len(p))


def factorize(shown, clicks, items, size=SIZE):
    """The table of clicks (users x items) as a product of two thin tables, by SVD."""
    table = np.zeros((len(shown), items))
    np.add.at(table, (np.arange(len(shown))[:, None], shown), clicks)
    left, strength, right = np.linalg.svd(table, full_matrices=False)
    root = np.sqrt(strength[:size])
    return left[:, :size] * root, right[:size].T * root


def best(scores, k, blocked=()):
    """Places of the k highest scores, best first, without the blocked ones."""
    scores = np.array(scores, dtype=float)
    scores[list(blocked)] = -np.inf
    k = min(k, int(np.isfinite(scores).sum()))
    top = np.argpartition(-scores, k - 1)[:k] if k else np.array([], dtype=int)
    return top[np.argsort(-scores[top], kind="stable")]


# ---------- 3. Second stage: looks at the user and the item together ----------
def item_rate(shown, clicks, items, extra=20):
    """Clicks over views for each item, pulled toward the average when views are few."""
    views = np.bincount(shown.ravel(), minlength=items)
    wins = np.bincount(shown.ravel(), weights=clicks.ravel(), minlength=items)
    return (wins + extra * clicks.mean()) / (views + extra)


def features(world, user, items, user_vec, item_vec, rate):
    """One row per item. The last column is a fact about the pair, not about one side."""
    logit = np.log(rate[items] / (1 - rate[items]))
    return np.column_stack([np.ones(len(items)), item_vec[items] @ user_vec[user], logit,
                            world.follows[user, world.author[items]].astype(float)])


def fit_logistic(x, target, steps=25, ridge=1.0):
    """Logistic regression by Newton's method. The target may be 0 or 1, or a corrected
    click above 1 (lesson 11.11): the gradient is x'(p - target) in both cases."""
    w = np.zeros(x.shape[1])
    keep = ridge * np.eye(x.shape[1])
    for _ in range(steps):
        p = sigmoid(x @ w)
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + keep,
                               x.T @ (p - target) + keep @ w)
        w -= np.clip(step, -2, 2)
    return w


# ---------- 4. The experiment ----------
def prepare(seed, users=USERS, items=ITEMS, views=VIEWS):
    """A world, its log, and both stages. The first half of the views builds the vectors and
    the second half fits the ranker, so a vector never contains the click it helps to predict."""
    world = make_world(users, items, seed)
    shown, clicks = make_log(world, views, seed + 1000)
    half = views // 2
    user_vec, item_vec = factorize(shown[:, :half], clicks[:, :half], items)
    rate = item_rate(shown[:, :half], clicks[:, :half], items)
    x = np.concatenate([features(world, u, shown[u, half:], user_vec, item_vec, rate)
                        for u in range(users)])
    weights = fit_logistic(x, clicks[:, half:].ravel())
    return world, shown, user_vec, item_vec, rate, weights


def evaluate(parts, pick, rule=None):
    """Average over users. pick(user, seen) returns (candidates, page).
    Returns: wanted items among the candidates, wanted items on the page (both out of 10),
    the sum of true like chances on the page, and items on the page."""
    world, shown, *_ = parts
    items, rows = len(world.item_topic), []
    for u in range(len(shown)):
        truth = like_chance(world, u, np.arange(items))
        blocked = shown[u] if rule is None else np.union1d(shown[u], np.flatnonzero(rule))
        wanted = best(truth, LIST, blocked)
        candidates, page = pick(u, shown[u])
        rows.append((np.isin(wanted, candidates).sum(), np.isin(wanted, page).sum(),
                     truth[page].sum(), len(page)))
    return np.mean(rows, axis=0)


def two_stage(parts, depth, follow_source=0, perfect=False, rule=None, rule_first=True):
    """rule: True for each item that may not be shown. rule_first=False removes them
    from the finished page, which is the mistake the lesson warns about."""
    world, _, user_vec, item_vec, rate, weights = parts

    def pick(u, seen):
        blocked = seen if rule is None or not rule_first else np.union1d(seen, np.flatnonzero(rule))
        candidates = best(item_vec @ user_vec[u], depth, blocked)
        if follow_source:                       # a second source: good items by followed authors
            theirs = np.where(world.follows[u, world.author], rate, -np.inf)
            candidates = np.union1d(candidates, best(theirs, follow_source, blocked))
        if perfect:
            score = like_chance(world, u, candidates)
        else:
            score = features(world, u, candidates, user_vec, item_vec, rate) @ weights
        page = candidates[best(score, LIST)]
        if rule is not None and not rule_first:
            page = page[~rule[page]]
        return candidates, page
    return pick


def simple(parts, by):
    """One stage only: by popularity, or by the vectors."""
    _, _, user_vec, item_vec, rate, _ = parts

    def pick(u, seen):
        page = best(rate if by == "popular" else item_vec @ user_vec[u], LIST, seen)
        return page, page
    return pick


def show(name, runs, scored):
    runs = np.array(runs)
    cells = "  ".join(f"{m:6.2f} ({a:.2f} to {b:.2f})"
                      for m, a, b in zip(runs.mean(0), runs.min(0), runs.max(0)))
    print(f"{name:34} {cells}  {scored:>6} scored, {scored * SECONDS_PER_ITEM * 1000:.1f} ms")


def main(seeds=SEEDS, users=USERS, items=ITEMS, views=VIEWS, depths=DEPTHS):
    worlds = [prepare(s, users, items, views) for s in seeds]
    print("Mean over seeds (lowest to highest seed): wanted among candidates, wanted on the page, "
          "likes expected, items on the page")
    middle = depths[len(depths) // 2]
    plans = [("popular items", lambda p: simple(p, "popular"), 0),
             ("first stage only", lambda p: simple(p, "vectors"), 0)]
    plans += [(f"two stages, {d} candidates", lambda p, d=d: two_stage(p, d), d) for d in depths]
    plans += [(f"  {middle}, half from followed authors",
               lambda p: two_stage(p, middle - middle // 2, middle // 2), middle),
              (f"  {middle}, perfect second stage", lambda p: two_stage(p, middle, perfect=True), middle),
              ("second stage on every item", lambda p: two_stage(p, items), items)]
    for name, plan, scored in plans:
        show(name, [evaluate(p, plan(p)) for p in worlds], scored)

    print("\nA rule forbids 40% of the items")
    rules = [np.random.default_rng(s + 2000).random(items) < 0.4 for s in seeds]
    for name, first in (("rule applied to the finished page", False), ("rule applied before ranking", True)):
        show(name, [evaluate(p, two_stage(p, middle, rule=r, rule_first=first), r)
                    for p, r in zip(worlds, rules)], middle)


if __name__ == "__main__":
    main()
