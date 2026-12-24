"""Lesson 4.37: bandits on made-up visitors: regret, groups of visitors, late answers, and old logs.

Tried on a CPU: every part below. There is no real data in this lab. Needs only numpy.

Usage, from the course folder:
  python code/bandit_lab.py check
  python code/bandit_lab.py            less than a minute
"""
import sys

import numpy as np

RATES = np.array([[0.05, 0.04, 0.02]])              # one group of visitors, three banners
GROUPS = np.array([[0.06, 0.02], [0.02, 0.05]])     # phone and computer, two banners
LOG_RATES = np.array([[0.06, 0.02], [0.08, 0.15]])  # the same groups in the old log of section 4


# ---------- 1. Policies. wins and shown have shape (runs, arms); each returns one arm per run ----------
def best_of(score, rng):
    """The arm with the highest score. Ties are broken at random."""
    return (score + 1e-9 * rng.random(score.shape)).argmax(axis=1)


def greedy(wins, shown, t, rng):
    return best_of(np.where(shown > 0, wins / np.maximum(shown, 1), np.inf), rng)


def epsilon_greedy(wins, shown, t, rng, epsilon=0.1):
    random_arm = rng.integers(wins.shape[1], size=len(wins))
    return np.where(rng.random(len(wins)) < epsilon, random_arm, greedy(wins, shown, t, rng))


def ucb1(wins, shown, t, rng):
    n = np.maximum(shown, 1)
    return best_of(np.where(shown > 0, wins / n + np.sqrt(2 * np.log(t + 1) / n), np.inf), rng)


def thompson(wins, shown, t, rng):
    return rng.beta(1 + wins, 1 + shown - wins).argmax(axis=1)


def test_then_commit(test_rounds):
    """An A/B/C test with equal shares, then the winner of the test for good."""
    chosen = {}

    def policy(wins, shown, t, rng):
        if t < test_rounds:
            return np.full(len(wins), t % wins.shape[1])
        if "arm" not in chosen:
            chosen["arm"] = greedy(wins, shown, t, rng)
        return chosen["arm"]
    return policy


# ---------- 2. The simulation ----------
def simulate(policy, rates, rounds=20_000, runs=200, seed=0, use_group=False, delay=0, early_zero=False):
    """Regret per run, and the final wins and shown counts.

    delay:      a click becomes known only after this many rounds.
    early_zero: WRONG on purpose: count the banner as shown at once, so a late click looks like no click.
    """
    rng = np.random.default_rng(seed)
    n_groups, n_arms = rates.shape
    row = np.arange(runs)
    wins = np.zeros((runs, n_groups if use_group else 1, n_arms))
    shown, regret, waiting = wins.copy(), np.zeros(runs), []
    for t in range(rounds):
        group = rng.integers(n_groups, size=runs)
        seen = group if use_group else np.zeros(runs, dtype=int)
        arm = policy(wins[row, seen], shown[row, seen], t, rng)
        click = rng.random(runs) < rates[group, arm]
        regret += rates[group].max(axis=1) - rates[group, arm]
        if early_zero:
            shown[row, seen, arm] += 1
        waiting.append((seen, arm, click))
        if len(waiting) > delay:
            old_seen, old_arm, old_click = waiting.pop(0)
            wins[row, old_seen, old_arm] += old_click
            if not early_zero:
                shown[row, old_seen, old_arm] += 1
    return regret, wins, shown


def line(name, regret):
    low, high = np.percentile(regret, [10, 90])
    print(f"  {name:<30}{regret.mean():8.1f}   {low:7.1f} to {high:7.1f}")


# ---------- 3. A linear bandit ----------
class LinUCB:
    """One ridge regression per arm (lesson 4.7). Score = prediction + alpha * doubt."""
    def __init__(self, n_arms, n_features, alpha=1.0):
        self.alpha = alpha
        self.A = np.stack([np.eye(n_features)] * n_arms)
        self.b = np.zeros((n_arms, n_features))

    def scores(self, x):
        inverse = np.linalg.inv(self.A)
        mean = np.einsum("kij,kj,i->k", inverse, self.b, x)
        doubt = np.sqrt(np.einsum("i,kij,j->k", x, inverse, x))
        return mean + self.alpha * doubt

    def update(self, x, arm, reward):
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x


# ---------- 4. A new policy on an old log ----------
def ips_scores(reward, shown_arm, shown_prob, wanted_arm):
    """One number per row. The mean estimates the reward if `wanted_arm` had been shown."""
    return (shown_arm == wanted_arm) * reward / shown_prob


def doubly_robust_scores(reward, shown_arm, shown_prob, wanted_arm, predicted):
    """predicted has shape (rows, arms), from a model that did not see these rows."""
    row = np.arange(len(reward))
    miss = reward - predicted[row, shown_arm]
    return predicted[row, wanted_arm] + (shown_arm == wanted_arm) * miss / shown_prob


def old_log(n, seed):
    """The old rule gave everybody banner 0 with chance 0.9. More phones than computers visit."""
    rng = np.random.default_rng(seed)
    group = (rng.random(n) < 0.3).astype(int)
    arm = (rng.random(n) < 0.1).astype(int)
    prob = np.where(arm == 0, 0.9, 0.1)
    return group, arm, prob, (rng.random(n) < LOG_RATES[group, arm]).astype(float)


def log_lab(n=50_000):
    group, arm, prob, click = old_log(n, seed=1)
    wanted = LOG_RATES.argmax(axis=1)[group]                                 # the new rule: by group
    g0, a0, _, c0 = old_log(n, seed=2)                                       # separate rows for the model
    table = np.array([[c0[(g0 == g) & (a0 == a)].mean() for a in (0, 1)] for g in (0, 1)])
    parts = {
        "average of matching rows": click[arm == wanted],
        "weighted (IPS)": ips_scores(click, arm, prob, wanted),
        "doubly robust": doubly_robust_scores(click, arm, prob, wanted, table[group]),
    }
    print(f"\nNew rule on an old log. True value {0.7 * LOG_RATES[0].max() + 0.3 * LOG_RATES[1].max():.4f}")
    for name, values in parts.items():
        half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
        print(f"  {name:<30}{values.mean():8.4f}   {values.mean() - half:.4f} to {values.mean() + half:.4f}")


def check():
    assert np.isclose(2000 * 0.05 - (1000 * 0.04 + 1000 * 0.02), 40)
    width = np.sqrt(2 * np.log(100) / np.array([70, 30]))
    assert np.allclose(width, [0.363, 0.554], atol=5e-4)
    bandit = LinUCB(n_arms=1, n_features=1)
    bandit.update(np.array([2.0]), 0, 2.0)
    assert np.isclose(bandit.scores(np.array([1.0]))[0], 0.8 + np.sqrt(1 / 5))
    assert np.isclose(bandit.scores(np.array([3.0]))[0], 2.4 + np.sqrt(9 / 5))
    log = np.array([1, 0, 1, 0]), np.array([0, 0, 1, 1]), np.array([0.8, 0.8, 0.2, 0.2]), np.array([0, 1, 1, 0])
    assert np.isclose(ips_scores(*log).mean(), (1.25 + 5) / 4)
    draws = np.random.default_rng(0)
    a, b = draws.beta(1, 2, 400_000), draws.beta(1, 1, 400_000)
    assert abs((a > b).mean() - 1 / 3) < 0.005
    print("hand sums agree")


def main():
    policies = {"greedy": greedy, "epsilon-greedy, 0.1": epsilon_greedy, "UCB1": ucb1, "Thompson": thompson}
    print("Clicks lost against always showing the best banner: mean, and 80% of the runs")
    line("equal shares for ever", simulate(test_then_commit(20_000), RATES)[0])
    line("test 6,000, then the winner", simulate(test_then_commit(6_000), RATES)[0])
    for name, policy in policies.items():
        regret, wins, shown = simulate(policy, RATES)
        line(name, regret)
    print("\nClick rates measured by Thompson sampling: mean over the runs, beside the truth")
    print("  measured", np.round((wins / np.maximum(shown, 1)).mean(axis=(0, 1)), 4), " truth", RATES[0])
    print("\nTwo groups of visitors")
    line("Thompson, blind to the group", simulate(thompson, GROUPS)[0])
    line("Thompson, one per group", simulate(thompson, GROUPS, use_group=True)[0])
    print("\nClicks that arrive 2,000 rounds late")
    for name in ("greedy", "UCB1", "Thompson"):
        line(name, simulate(policies[name], RATES, delay=2_000)[0])
    line("Thompson, late counted as no", simulate(thompson, RATES, delay=2_000, early_zero=True)[0])
    log_lab()


if __name__ == "__main__":
    check() if "check" in sys.argv else main()
