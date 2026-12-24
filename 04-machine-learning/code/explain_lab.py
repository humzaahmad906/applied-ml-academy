"""Lesson 4.17: explanations and fairness.

What was tried: the hand checks, and the whole lab once on its made-up data, on a CPU with scikit-learn 1.8.
The numbers are not quoted in the lesson. The functions `with_shap` and `with_fairlearn` were not run,
because those packages were not installed.

python code/explain_lab.py check      # only the sums of the lesson
python code/explain_lab.py            # checks, then the lab (needs numpy and scikit-learn)
"""
import sys
from itertools import combinations
from math import factorial

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

SEED = 0
COLUMNS = ["debt", "debt_copy", "missed", "support_calls", "region", "noise"]


# ---------- 1. Explain one prediction ----------
def coalition_value(predict, row, background, known):
    """Average prediction when the columns in `known` come from `row` and the rest from the background."""
    mixed = background.copy()
    mixed[:, list(known)] = row[list(known)]
    return float(np.mean(predict(mixed)))


def shapley_values(predict, row, background):
    """Exact Shapley values by trying every set of columns. Returns (base value, one value per column)."""
    row, background = np.asarray(row, float), np.asarray(background, float)
    d = len(row)
    sets = [s for size in range(d + 1) for s in combinations(range(d), size)]
    value = {s: coalition_value(predict, row, background, s) for s in sets}
    out = np.zeros(d)
    for j in range(d):
        for s in sets:
            if j not in s:
                weight = factorial(len(s)) * factorial(d - len(s) - 1) / factorial(d)
                out[j] += weight * (value[tuple(sorted(s + (j,)))] - value[s])
    return value[()], out


# ---------- 2. Explain the whole model ----------
def permutation_rise(predict, loss, X, y, columns, repeats=10, seed=SEED):
    """Mean rise of the loss when `columns` are shuffled together."""
    rng = np.random.default_rng(seed)
    base, rises = loss(y, predict(X)), []
    for _ in range(repeats):
        shuffled = X.copy()
        shuffled[:, columns] = X[rng.permutation(len(X))][:, columns]
        rises.append(loss(y, predict(shuffled)) - base)
    return float(np.mean(rises))


def individual_curves(predict, X, column, grid):
    """One line per row: its prediction when `column` is set to each value of the grid."""
    curves = np.empty((len(X), len(grid)))
    for j, value in enumerate(grid):
        changed = X.copy()
        changed[:, column] = value
        curves[:, j] = predict(changed)
    return curves                       # the mean over the rows is the partial dependence


# ---------- 3. Compare groups ----------
def group_rates(good, approved, group):
    """good: 1 if the person would repay. approved: 1 if the model says yes."""
    good, approved, group = (np.asarray(a) for a in (good, approved, group))
    table = {}
    for name in np.unique(group):
        g, a = good[group == name].astype(bool), approved[group == name].astype(bool)
        table[str(name)] = {"people": len(g), "base rate": g.mean(), "approved": a.mean(),
                            "good approved": a[g].mean(), "bad approved": a[~g].mean(),
                            "repaid if approved": g[a].mean() if a.any() else np.nan}
    return table


def gap_range(good, approved, group, measure, rounds=500, seed=SEED):
    """B minus A for one measure, with a 95% bootstrap range over people."""
    rng = np.random.default_rng(seed)

    def gap(rows):
        table = group_rates(good[rows], approved[rows], group[rows])
        return table["B"][measure] - table["A"][measure]

    everyone = np.arange(len(good))
    draws = [gap(rng.integers(0, len(good), len(good))) for _ in range(rounds)]
    return gap(everyone), *np.percentile(draws, [2.5, 97.5])


# ---------- 4. The sums of the lesson ----------
def toy_model(X):
    """Risk points: debt, missed payment, new account (0 or 1 each)."""
    debt, missed, new = np.asarray(X, float).T
    return 10 + 10 * debt + 20 * missed + 30 * debt * new


def check():
    row = [1, 1, 1]
    base, values = shapley_values(toy_model, row, [[0, 0, 0]])
    assert base == 10 and np.allclose(values, [25, 20, 15])
    base, values = shapley_values(toy_model, row, [[1, 0, 0]])
    assert base == 20 and np.allclose(values, [0, 20, 30])
    base, values = shapley_values(toy_model, row, [[0, 0, 0], [1, 0, 0]])
    assert base == 15 and np.allclose(values, [12.5, 20, 22.5])
    people = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 1], [1, 1, 1]], float)
    curves = individual_curves(toy_model, people, 0, [0, 1])
    assert np.allclose(curves[:, 1] - curves[:, 0], [10, 10, 40, 40])

    x = np.random.default_rng(SEED).normal(size=(200_000, 1))
    twins = np.hstack([x, x])
    for c in (0, -0.5, 5):                     # the same prediction on every real row
        def model(X, c=c):
            return X[:, 0] + c * (X[:, 0] - X[:, 1])
        def squared(y, p):
            return np.mean((y - p) ** 2)
        first, second = (permutation_rise(model, squared, twins, x[:, 0], [j], repeats=3) for j in (0, 1))
        assert np.allclose([first, second], [2 * (1 + c) ** 2, 2 * c ** 2], rtol=0.03, atol=0.01)

    good = np.repeat([1, 0, 1, 0, 1, 0, 1, 0], [600, 150, 100, 150, 200, 50, 300, 450])
    yes = np.repeat([1, 1, 0, 0, 1, 1, 0, 0], [600, 150, 100, 150, 200, 50, 300, 450])
    table = group_rates(good, yes, np.repeat(["A", "B"], 1000))
    assert np.allclose([table["A"][k] for k in ("approved", "good approved", "bad approved", "repaid if approved")],
                       [0.75, 6 / 7, 0.5, 0.8])
    assert np.allclose([table["B"][k] for k in ("approved", "good approved", "bad approved", "repaid if approved")],
                       [0.25, 0.4, 0.1, 0.8])
    print("the sums of the lesson hold")


# ---------- 5. The lab: a world where we know the causes ----------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def make_loans(n, seed, no_support_calls=False):
    """Hidden trouble causes both support calls and default. The calls themselves do nothing."""
    rng = np.random.default_rng(seed)
    group = np.where(rng.random(n) < 0.3, "B", "A")
    in_b = group == "B"
    trouble = rng.normal(0.6 * in_b, 1)                       # the hidden cause, more common in B
    debt = rng.normal(0, 1, n)
    debt_copy = debt + rng.normal(0, 0.1, n)
    missed = (rng.random(n) < sigmoid(trouble - 1)).astype(float)
    calls = rng.poisson(np.exp(0.2 + 0.6 * trouble)).astype(float)
    region = np.where(rng.random(n) < 0.9, in_b, ~in_b).astype(float)      # a stand-in for the group
    noise = rng.normal(0, 1, n)
    chance = sigmoid(-1.2 + 0.9 * debt + 0.8 * trouble + 0.6 * missed)
    default = (rng.random(n) < chance).astype(int)
    if no_support_calls:                                      # we close the phone line. Nothing else moves
        calls = np.zeros(n)
    return np.column_stack([debt, debt_copy, missed, calls, region, noise]), default, group


def boosted(X, y):
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                          random_state=SEED).fit(X, y)


def lab():
    X, y, _ = make_loans(8000, seed=1)
    X_new, y_new, group = make_loans(8000, seed=2)
    models = {"logistic": LogisticRegression(max_iter=1000).fit(X, y), "boosting": boosted(X, y)}

    print("\nPART 1. Which columns matter? Rise in log loss on new rows")
    everything = list(range(len(COLUMNS)))
    questions = [[j] for j in everything] + [[0, 1]]
    for name, model in models.items():
        def predict(rows, model=model):
            return model.predict_proba(rows)[:, 1]
        full = log_loss(y_new, predict(X_new))
        print(f"{name}: log loss {full:.4f}\n  {'columns':18s} shuffled  left out and refitted")
        for columns in questions:
            keep = [j for j in everything if j not in columns]
            smaller = (LogisticRegression(max_iter=1000) if name == "logistic" else boosted(X, y)).fit(X[:, keep], y)
            refit = log_loss(y_new, smaller.predict_proba(X_new[:, keep])[:, 1]) - full
            rise = permutation_rise(predict, log_loss, X_new, y_new, columns)
            print(f"  {' + '.join(COLUMNS[j] for j in columns):18s} {rise:+.4f}   {refit:+.4f}")

    print("\nPART 2. One refused person, two backgrounds (boosting, in log-odds)")
    explained = models["boosting"].decision_function
    risk = models["boosting"].predict_proba(X_new)[:, 1]
    rng = np.random.default_rng(SEED)
    refused = X_new[np.argsort(risk)[int(0.9 * len(risk))]]
    p_old = models["boosting"].predict_proba(X)[:, 1]
    backgrounds = {"everybody": X[rng.choice(len(X), 200, replace=False)],
                   "just accepted": X[rng.choice(np.flatnonzero((p_old > 0.2) & (p_old < 0.3)), 200)]}
    for name, background in backgrounds.items():
        base, values = shapley_values(explained, refused, background)
        assert np.isclose(base + values.sum(), explained(refused[None])[0])
        parts = "  ".join(f"{c} {v:+.2f}" for c, v in zip(COLUMNS, values))
        print(f"  {name:14s} start {base:+.2f}  {parts}")

    print("\nPART 3. Close the phone line. What the model expects, and what the world does")
    X_closed, y_closed, _ = make_loans(8000, seed=2, no_support_calls=True)
    for name, model in models.items():
        print(f"  {name}: mean predicted default {model.predict_proba(X_new)[:, 1].mean():.3f} -> "
              f"{model.predict_proba(X_closed)[:, 1].mean():.3f}")
    print(f"  real default rate {y_new.mean():.3f} -> {y_closed.mean():.3f}")

    print("\nPART 4. Two groups. Approve when the predicted default is below 0.3")
    good, no_region = 1 - y_new, [0, 1, 2, 3, 5]
    choices = {"with region": risk,
               "without region": boosted(X[:, no_region], y).predict_proba(X_new[:, no_region])[:, 1]}
    for name, p in choices.items():
        approved = (p < 0.3).astype(int)
        print(f"  {name}")
        for g, rates in group_rates(good, approved, group).items():
            print(f"    {g}: " + "  ".join(f"{k} {v:.3f}" if k != "people" else f"{k} {v}" for k, v in rates.items()))
        for measure in ("approved", "good approved", "bad approved", "repaid if approved"):
            gap, low, high = gap_range(good, approved, group, measure)
            print(f"    B minus A, {measure:19s} {gap:+.3f} ({low:+.3f} to {high:+.3f})")


# ---------- 6. The tools at work (not run here) ----------
def with_shap(model, background, rows):
    import shap
    explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
    explanation = explainer(rows)
    shap.plots.waterfall(explanation[0])
    return explanation


def with_fairlearn(good, approved, group):
    from fairlearn.metrics import MetricFrame, false_positive_rate, selection_rate, true_positive_rate
    frame = MetricFrame(metrics={"approved": selection_rate, "good approved": true_positive_rate,
                                 "bad approved": false_positive_rate},
                        y_true=good, y_pred=approved, sensitive_features=group)
    return frame.by_group, frame.difference()


if __name__ == "__main__":
    check()
    if sys.argv[1:] != ["check"]:
        lab()
