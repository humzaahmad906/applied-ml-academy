"""Lesson 2.9 lab: Bayes by table, by odds and by simulation. Run on 24 December 2026: all checks passed.

Run from the course folder:  python code/bayes_lab.py
Needs only NumPy.
"""

from collections import Counter

import numpy as np

SPAM = ["free prize now", "free free money", "claim prize money now"]
HAM = ["meeting notes", "lunch money", "meeting friday", "project meeting", "free lunch"]


def odds(p):
    return p / (1 - p)


def probability(o):
    return o / (1 + o)


def update(prior, p_if_true, p_if_false):
    """Chance of the claim after seeing evidence with these two likelihoods."""
    return probability(odds(prior) * p_if_true / p_if_false)


def by_table(total, base_rate, catch_rate, false_rate):
    """The same answer from counts: keep the rows that rang, then divide."""
    fraud = total * base_rate
    good = total - fraud
    fraud_rings = fraud * catch_rate
    good_rings = good * false_rate
    return fraud_rings / (fraud_rings + good_rings)


def move_base_rate(p, old_rate, new_rate):
    """Correct a probability when only the base rate has changed."""
    return probability(odds(p) * odds(new_rate) / odds(old_rate))


def simulate(rng, n, base_rate, catch_rate, false_rate, copy=0.0):
    """n payments and two alarms. With chance `copy`, alarm 2 repeats alarm 1."""
    fraud = rng.random(n) < base_rate
    ring_rate = np.where(fraud, catch_rate, false_rate)
    first = rng.random(n) < ring_rate
    own_opinion = rng.random(n) < ring_rate
    copied = rng.random(n) < copy
    second = np.where(copied, first, own_opinion)
    return fraud, first, second


class NaiveBayes:
    """Two classes, word counts, add-one smoothing, everything in log odds."""

    def fit(self, spam, ham):
        spam_counts = Counter(w for text in spam for w in text.split())
        ham_counts = Counter(w for text in ham for w in text.split())
        vocabulary = sorted(set(spam_counts) | set(ham_counts))
        spam_total = sum(spam_counts.values()) + len(vocabulary)
        ham_total = sum(ham_counts.values()) + len(vocabulary)
        self.prior = np.log(len(spam) / len(ham))
        self.weight = {
            w: np.log((spam_counts[w] + 1) / spam_total)
            - np.log((ham_counts[w] + 1) / ham_total)
            for w in vocabulary
        }
        return self

    def log_odds(self, text, count_repeats=True):
        words = text.split()
        if not count_repeats:
            words = sorted(set(words))
        return self.prior + sum(self.weight.get(w, 0.0) for w in words)

    def spam_probability(self, text, count_repeats=True):
        return probability(np.exp(self.log_odds(text, count_repeats)))


def check_hand_sums():
    """Every number worked by hand in the lesson. Silent if they agree."""
    after_one = update(0.01, 0.9, 0.05)
    assert np.isclose(after_one, 90 / 585)
    assert np.isclose(by_table(10_000, 0.01, 0.9, 0.05), after_one)
    assert np.isclose(update(after_one, 0.9, 0.05), 324 / 423)
    assert np.isclose(update(0.01, 0.1, 0.95), 10 / 9415)

    half_copy = update(after_one, 0.95, 0.525)
    assert np.isclose(half_copy, 0.2476, atol=5e-5)
    assert np.isclose(move_base_rate(0.9, 0.5, 0.01), 1 / 12)

    model = NaiveBayes().fit(SPAM, HAM)
    assert np.isclose(np.exp(model.weight["free"]), 2)
    assert np.isclose(np.exp(model.weight["money"]), 1.5)
    assert np.isclose(np.exp(model.weight["meeting"]), 0.25)
    assert np.isclose(model.spam_probability("free money"), 1.8 / 2.8)
    assert np.isclose(model.spam_probability("free free free money"), 7.2 / 8.2)
    print("Hand sums agree with the code.")


def alarm_experiment():
    """How much is a second ring worth when the alarms share their reasons?"""
    rng = np.random.default_rng(17)
    first_alarm = update(0.01, 0.9, 0.05)
    independent_formula = update(first_alarm, 0.9, 0.05)
    print(f"formula, one ring: {first_alarm:.3f}")
    print(f"formula, two rings, independent alarms: {independent_formula:.3f}")
    print("copy   one ring   two rings   middle 95% for two rings")
    for copy in (0.0, 0.25, 0.5, 0.75, 1.0):
        one, two = [], []
        for _ in range(200):
            fraud, a, b = simulate(rng, 100_000, 0.01, 0.9, 0.05, copy)
            one.append(fraud[a].mean())
            two.append(fraud[a & b].mean())
        low, high = np.percentile(two, [2.5, 97.5])
        print(f"{copy:4.2f}   {np.mean(one):8.3f}   {np.mean(two):9.3f}   {low:.3f} to {high:.3f}")


def spam_demo():
    model = NaiveBayes().fit(SPAM, HAM)
    print("message, chance of spam counting repeats, chance counting each word once")
    for text in ("free money", "free free free money", "free meeting", "hello"):
        print(f"{text!r}: {model.spam_probability(text):.3f}, "
              f"{model.spam_probability(text, count_repeats=False):.3f}")


if __name__ == "__main__":
    check_hand_sums()
    alarm_experiment()
    spam_demo()
