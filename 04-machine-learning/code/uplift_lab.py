"""Not run yet. Lesson 4.35: who should get a voucher? Uplift on a generated randomised test.

Only t_learner and x_learner were tried, on a small made-up table. The experiment itself has not been run.

uv pip install numpy scipy statsmodels scikit-learn
python code/uplift_lab.py            # both worlds: effects that differ, and one effect for everybody
uv pip install econml
python code/uplift_lab.py --econml   # the same T-learner from the EconML library, compared with ours
"""
import argparse

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

VALUE, COST = 20.0, 1.0         # example values: profit of one sale, cost of one voucher
TREAT_PROB = 0.5                # the coin of the test
COLUMNS = ["orders", "mail_off", "months", "noise"]


# ---------- the method ----------

def new_model():
    """Boosting with small trees and large leaves. It predicts a mean, so y may be 0/1 or money."""
    return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=100, max_leaf_nodes=8,
                                         min_samples_leaf=50, early_stopping=False, random_state=0)


def t_learner(X, treated, y, X_new):
    """Predicted effect for each row of X_new: one model per arm, then the difference."""
    X, treated, y = np.asarray(X), np.asarray(treated), np.asarray(y)
    with_it = new_model().fit(X[treated == 1], y[treated == 1])
    without = new_model().fit(X[treated == 0], y[treated == 0])
    return with_it.predict(np.asarray(X_new)) - without.predict(np.asarray(X_new))


def x_learner(X, treated, y, X_new, treat_prob):
    """For arms of very different size: guess each person's effect with the other arm's model, then fit the guesses."""
    X, treated, y, X_new = np.asarray(X), np.asarray(treated), np.asarray(y), np.asarray(X_new)
    t, c = treated == 1, treated == 0
    with_it, without = new_model().fit(X[t], y[t]), new_model().fit(X[c], y[c])
    effect_t = new_model().fit(X[t], y[t] - without.predict(X[t]))
    effect_c = new_model().fit(X[c], with_it.predict(X[c]) - y[c])
    return treat_prob * effect_c.predict(X_new) + (1 - treat_prob) * effect_t.predict(X_new)


def policy_scores(y, treated, treat_prob, policy, cost):
    """One number per person. Their mean estimates the value of the policy."""
    y, treated, policy = np.asarray(y, float), np.asarray(treated), np.asarray(policy).astype(int)
    chance = np.where(policy == 1, treat_prob, 1 - treat_prob)    # chance that the coin agreed with the policy
    return (treated == policy) * y / chance - cost * policy


def policy_value(y, treated, treat_prob, policy, cost):
    """Mean outcome minus treatment cost per person, if we had followed `policy`."""
    return float(policy_scores(y, treated, treat_prob, policy, cost).mean())


def mean_range(values):
    """Mean with a 95% range, for independent rows."""
    values = np.asarray(values, float)
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(values.mean() - half), float(values.mean() + half)


def top_share(score, share, seed=0):
    """Policy that treats the given share of people with the highest score. Ties are broken at random."""
    score = np.asarray(score, float)
    order = np.lexsort((np.random.default_rng(seed).random(len(score)), -score))
    policy = np.zeros(len(score), dtype=int)
    policy[order[:round(len(score) * share)]] = 1
    return policy


def qini_curve(score, treated, y, seed=0):
    """Extra sales among the treated, when we walk down the ranking. Returns (share walked, extra sales)."""
    score, treated, y = np.asarray(score, float), np.asarray(treated), np.asarray(y, float)
    order = np.lexsort((np.random.default_rng(seed).random(len(score)), -score))
    t, sales = treated[order], y[order]
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    control_sales = np.cumsum(sales * (1 - t))
    scaled = np.divide(control_sales * n_t, n_c, out=np.zeros(len(t)), where=n_c > 0)
    extra = np.cumsum(sales * t) - scaled
    share = np.arange(1, len(t) + 1) / len(t)
    return np.r_[0.0, share], np.r_[0.0, extra]


def qini_area(share, extra):
    """Area between the curve and the straight line to its end point."""
    gap = extra - share * extra[-1]
    return float(np.sum((gap[1:] + gap[:-1]) / 2 * np.diff(share)))


# ---------- the generated test ----------

def make_test(n=40_000, seed=0, same_effect=False):
    """A randomised voucher test. Returns X, treated, bought, and the true chances without and with a voucher."""
    rng = np.random.default_rng(seed)
    orders = rng.integers(0, 12, n)
    mail_off = rng.integers(0, 2, n)
    X = np.column_stack([orders, mail_off, rng.integers(1, 61, n), rng.normal(size=n)]).astype(float)
    group = np.where(orders >= 8, 1, np.where(mail_off == 1, 2, 0))      # 0 new, 1 loyal, 2 easily annoyed
    p_without = np.array([0.20, 0.80, 0.15])[group]
    effect = np.full(n, 0.10) if same_effect else np.array([0.10, 0.00, -0.05])[group]
    p_with = p_without + effect
    treated = (rng.random(n) < TREAT_PROB).astype(int)
    bought = (rng.random(n) < np.where(treated == 1, p_with, p_without)).astype(int)
    return X, treated, bought, p_without, p_with


# ---------- the experiment ----------

def buckets(title, predicted, treated, bought, parts=5):
    """Predicted effect against the effect measured in the test, from the highest predictions down."""
    from ab_analysis_lab import diff_in_rates
    print(f"\n{title}\nbucket  predicted  measured (95% range)")
    order = np.argsort(-predicted, kind="stable")
    for i, rows in enumerate(np.array_split(order, parts), 1):
        t, b = treated[rows], bought[rows]
        diff, low, high = diff_in_rates(b[t == 0].sum(), (t == 0).sum(), b[t == 1].sum(), (t == 1).sum())
        print(f"{i:>6}  {predicted[rows].mean():+9.3f}  {diff:+.3f} ({low:+.3f} to {high:+.3f})")


def experiment(same_effect):
    print("\n=== " + ("one effect for everybody" if same_effect else "effects that differ") + " ===")
    X, treated, bought, p_without, p_with = make_test(same_effect=same_effect)
    order = np.random.default_rng(1).permutation(len(X))
    learn, judge = order[:len(X) // 2], order[len(X) // 2:]

    uplift = t_learner(X[learn], treated[learn], bought[learn], X)
    got_it = learn[treated[learn] == 1]
    response = new_model().fit(X[got_it], bought[got_it]).predict(X)     # who buys after a voucher?

    buckets("Learning half (do not trust)", uplift[learn], treated[learn], bought[learn])
    buckets("Judging half", uplift[judge], treated[judge], bought[judge])

    T, money = treated[judge], VALUE * bought[judge]
    policies = {
        "nobody": np.zeros(len(judge), dtype=int),
        "everybody": np.ones(len(judge), dtype=int),
        "top third by response": top_share(response[judge], 1 / 3),
        "top third by uplift": top_share(uplift[judge], 1 / 3),
        "uplift above cost": (uplift[judge] * VALUE > COST).astype(int),
    }
    base = policy_scores(money, T, TREAT_PROB, policies["nobody"], COST)
    print("\npolicy                 treated  gain per person against nobody (95% range)  true gain")
    for name, policy in policies.items():
        gain = mean_range(policy_scores(money, T, TREAT_PROB, policy, COST) - base)
        true = np.mean(policy * (VALUE * (p_with - p_without)[judge] - COST))
        print(f"{name:<22} {policy.mean():6.0%}  {gain[0]:+.2f} ({gain[1]:+.2f} to {gain[2]:+.2f})  {true:+.2f}")
    a, b = (policy_scores(money, T, TREAT_PROB, policies[f"top third by {n}"], COST) for n in ("uplift", "response"))
    print("uplift minus response, same number of vouchers: {:+.2f} ({:+.2f} to {:+.2f})".format(*mean_range(a - b)))
    for name, score in (("uplift", uplift), ("response", response)):
        print(f"Qini area, {name}: {qini_area(*qini_curve(score[judge], T, bought[judge])):.1f}")


def compare_with_econml():
    from econml.metalearners import TLearner
    X, treated, bought, _, _ = make_test(n=10_000)
    library = TLearner(models=new_model())
    library.fit(bought, treated, X=X)
    gap = np.abs(library.effect(X).ravel() - t_learner(X, treated, bought, X)).max()
    print(f"largest difference between EconML and our T-learner: {gap:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--econml", action="store_true")
    if parser.parse_args().econml:
        compare_with_econml()
    else:
        experiment(same_effect=False)
        experiment(same_effect=True)
