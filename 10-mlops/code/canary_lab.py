"""Lesson 10.18: a canary with a stop rule. The experiment has not been run for the lesson.

Only the small functions were tried, on toy input.

    python canary_lab.py rules        three stop rules, on simulated requests
    python canary_lab.py clustered    the same, when failures come in groups

Other lessons import Sprt and in_canary. Needs numpy and scipy.
"""

import argparse
import hashlib
import math

import numpy as np
from scipy.stats import binom


class Sprt:
    """Sequential test of a failure rate. p_ok is normal, p_bad must be caught.

    alpha: the chance to stop a release whose rate is p_ok.
    beta: the chance to promote a release whose rate is p_bad.
    """

    def __init__(self, p_ok, p_bad, alpha=0.05, beta=0.20):
        if not 0 < p_ok < p_bad < 1:
            raise ValueError("need 0 < p_ok < p_bad < 1")
        if not (alpha > 0 and beta > 0 and alpha + beta < 1):
            raise ValueError("need alpha > 0, beta > 0 and alpha + beta < 1")
        self.if_failed = math.log(p_bad / p_ok)
        self.if_fine = math.log((1 - p_bad) / (1 - p_ok))
        self.stop_at = math.log((1 - beta) / alpha)
        self.promote_at = math.log(beta / (1 - alpha))
        self.score = 0.0
        self.answer = "go on"

    def update(self, failed):
        """Add one request. Returns "go on", "stop" or "promote". A decision is final."""
        if self.answer == "go on":
            self.score += self.if_failed if failed else self.if_fine
            if self.score >= self.stop_at:
                self.answer = "stop"
            elif self.score <= self.promote_at:
                self.answer = "promote"
        return self.answer


def in_canary(customer, share, salt):
    """True for about `share` of all customers. Same customer and salt, same answer."""
    if isinstance(customer, float):  # 12345.0 and 12345 are one customer; NaN raises
        customer = int(customer)
    digest = hashlib.sha256(f"{salt}:{customer}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < share


# ---------- the experiment ----------

def fixed_plan(p_ok, p_bad, alpha=0.05, beta=0.20):
    """Smallest (requests, failures that stop) which keeps both promises with one look."""
    for n in range(10, 100_000):
        limit = int(binom.isf(alpha, n, p_ok)) + 1  # P(failures >= limit) <= alpha
        if binom.sf(limit - 1, n, p_bad) >= 1 - beta:
            return n, limit
    raise ValueError("no plan found")


def one_look(failed, n, limit):
    """Wait for all n requests, then decide."""
    return ("stop" if failed[:n].sum() >= limit else "promote"), n


def many_looks(failed, n, p_ok, looks=5, alpha=0.05):
    """The usual mistake: test at `alpha` at every look and stop at the first alarm."""
    for look in range(1, looks + 1):
        seen = round(n * look / looks)
        if binom.sf(failed[:seen].sum() - 1, seen, p_ok) <= alpha:
            return "stop", seen
    return "promote", n


def sequential(failed, p_ok, p_bad):
    """Our test. If the requests run out first, the answer is still "go on"."""
    test = Sprt(p_ok, p_bad)
    for seen, one in enumerate(failed, start=1):
        answer = test.update(bool(one))
        if answer != "go on":
            return answer, seen
    return "go on", len(failed)


def independent(rng, rate, n):
    return rng.random(n) < rate


def in_groups(rng, rate, n, per_customer=5):
    """`rate` of the customers fail every time, the others never. Same average rate."""
    broken = rng.random(math.ceil(n / per_customer)) < rate
    return np.repeat(broken, per_customer)[:n]


def experiment(draw, rates, p_ok=0.01, p_bad=0.03, rounds=2000, longest=2000, seed=0):
    n, limit = fixed_plan(p_ok, p_bad)
    print(f"One look: {n} requests, stop at {limit} failures.")
    print(f"{'true rate':>9}  {'rule':<11}{'stop':>7}{'promote':>9}{'open':>7}{'requests':>10}")
    for rate in rates:
        rng = np.random.default_rng(seed)
        results = {"one look": [], "five looks": [], "sequential": []}
        for _ in range(rounds):
            failed = draw(rng, rate, longest)  # all three rules see the same requests
            results["one look"].append(one_look(failed, n, limit))
            results["five looks"].append(many_looks(failed, n, p_ok))
            results["sequential"].append(sequential(failed, p_ok, p_bad))
        for rule, pairs in results.items():
            answers = [answer for answer, _ in pairs]
            share = {a: answers.count(a) / rounds for a in ("stop", "promote", "go on")}
            used = np.mean([seen for _, seen in pairs])
            print(f"{rate:>9.1%}  {rule:<11}{share['stop']:>7.1%}{share['promote']:>9.1%}"
                  f"{share['go on']:>7.1%}{used:>10.0f}")
    print(f"A share near 5% can be off by about {1.96 * math.sqrt(0.05 * 0.95 / rounds):.1%}, "
          f"one near 50% by {1.96 * math.sqrt(0.25 / rounds):.1%} (luck of {rounds} rounds).")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=["rules", "clustered"])
    part = parser.parse_args().part
    if part == "rules":
        experiment(independent, rates=[0.01, 0.02, 0.03, 0.06])
    else:
        experiment(in_groups, rates=[0.01, 0.03])


if __name__ == "__main__":
    main()
