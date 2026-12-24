"""Not run yet at its full size. The recommender of project 1: a log, two stages, sources, rules, a fallback.

Tried only on a toy world to check that the code works. Needs numpy. Used by evaluate.py.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clicks_lab import estimate_look, looking
from ranking_lab import best, factorize, features, fit_logistic, item_rate, like_chance

SLOTS = 10                      # articles on a page
LOOK = looking(SLOTS)           # the truth about the readers. Only the simulator may use it
FLOOR = 0.1                     # smallest looking chance we divide by
EPS = 0.001


@dataclass
class Log:
    """What the old system wrote down. All arrays start with (users, pages)."""
    shown: np.ndarray           # (users, pages, SLOTS): article at each place
    clicked: np.ndarray         # same shape, True or False
    shuffled: np.ndarray        # (users, pages): True if the order was random


def old_system_log(world, pages, share, seed):
    """The old system guesses the quality of each article once, draws the articles of each page
    with a preference for good guesses, and puts the best guess on top. A share is shuffled."""
    rng = np.random.default_rng(seed)
    users, items = len(world.user_taste), len(world.item_topic)
    guess = world.quality + rng.normal(0, 0.7, items)
    shown = np.empty((users, pages, SLOTS), dtype=int)
    clicked = np.empty(shown.shape, dtype=bool)
    shuffled = rng.random((users, pages)) < share
    for u in range(users):
        drawn = best(guess + rng.gumbel(size=items), pages * SLOTS)     # no article twice
        page = rng.permutation(drawn).reshape(pages, SLOTS)
        page = np.take_along_axis(page, np.argsort(-guess[page], axis=1), axis=1)
        page[shuffled[u]] = rng.permuted(page[shuffled[u]], axis=1)
        shown[u] = page
        clicked[u] = rng.random(page.shape) < like_chance(world, u, page.ravel()).reshape(page.shape) * LOOK
    return Log(shown, clicked, shuffled)


class Recommender:
    """Learns from the log only. `train_users` are the users whose clicks fit the second stage."""

    def __init__(self, world, log, train_users, correct=True):
        self.world, items = world, len(world.item_topic)        # of the world it reads follows and authors
        self.look = np.maximum(estimate_look(log.clicked, log.shuffled), FLOOR) if correct else np.ones(SLOTS)
        users, pages, _ = log.shown.shape
        target = log.clicked / self.look                        # lesson 11.11: a click counts 1 / chance
        half = pages // 2                                       # older pages: vectors. Newer pages: ranker
        old_shown = log.shown[:, :half].reshape(users, -1)
        old_target = target[:, :half].reshape(users, -1)
        self.user_vec, self.item_vec = factorize(old_shown, old_target, items)
        self.rate = np.clip(item_rate(old_shown, old_target, items), EPS, 1 - EPS)
        rows = [features(world, u, log.shown[u, half:].ravel(), self.user_vec, self.item_vec, self.rate)
                for u in train_users]
        self.weights = fit_logistic(np.concatenate(rows), target[train_users, half:].ravel())
        self.seen = log.shown.reshape(users, -1)

    def candidates(self, user, depth, follow_share, forbidden=()):
        """Two sources: vectors, and good articles by followed authors. Returns {article: source}."""
        blocked = np.union1d(self.seen[user], np.asarray(forbidden, dtype=int))
        from_follows = round(depth * follow_share)
        found = {int(i): "vectors" for i in
                 best(self.item_vec @ self.user_vec[user], depth - from_follows, blocked)}
        if from_follows:
            theirs = np.where(self.world.follows[user, self.world.author], self.rate, -np.inf)
            for i in best(theirs, from_follows, blocked):
                found.setdefault(int(i), "follows")
        return found

    def popular(self, user, forbidden=()):
        """The fallback. It needs no vectors and no second stage."""
        return best(self.rate, SLOTS, np.union1d(self.seen[user], np.asarray(forbidden, dtype=int)))

    def first_stage_page(self, user):
        return best(self.item_vec @ self.user_vec[user], SLOTS, self.seen[user])

    def page(self, user, depth, follow_share, forbidden=(), late_rule=False):
        """The finished page. late_rule=True applies the rule to the finished page: the mistake to study."""
        found = np.array(list(self.candidates(user, depth, follow_share, () if late_rule else forbidden)))
        score = features(self.world, user, found, self.user_vec, self.item_vec, self.rate) @ self.weights
        page = found[best(score, SLOTS)]
        if late_rule:
            return page[~np.isin(page, forbidden)]
        if len(page) < SLOTS:                                   # too few candidates: fill up
            extra = [i for i in self.popular(user, forbidden) if i not in page]
            page = np.concatenate([page, extra[:SLOTS - len(page)]]).astype(int)
        return page


def page_value(world, user, page):
    """Expected clicks on this page. Uses the truth, so it exists only in the simulation."""
    return float((like_chance(world, user, page) * LOOK[:len(page)]).sum())
