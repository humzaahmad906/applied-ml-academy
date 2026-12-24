"""Not run yet: the Bank Marketing experiment in this file has not been run, so lesson 4.11 states no results from it.

Scores, a threshold chosen from costs, and three ways to train on a rare class.

python code/thresholds_lab.py                                    # check our functions against scikit-learn on made-up scores
python code/thresholds_lab.py data/bank-additional-full.csv      # the experiment
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline

SEED = 0
COST_FP, COST_FN = 5, 50                 # example costs: one wasted call, one missed buyer
NUMERIC = ["age", "campaign", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month",
               "day_of_week", "poutcome"]


# ---------- 1. Scores from scratch ----------
def counts(y, p, threshold):
    """True positives, false positives, false negatives, true negatives."""
    y, flag = np.asarray(y) == 1, np.asarray(p) >= threshold
    return int((flag & y).sum()), int((flag & ~y).sum()), int((~flag & y).sum()), int((~flag & ~y).sum())


def precision_recall(y, p, threshold):
    """Precision is nan when nobody is flagged, because 0/0 has no answer."""
    tp, fp, fn, _ = counts(y, p, threshold)
    return tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn)


def roc_auc(y, p):
    """Share of (positive, negative) pairs where the positive scores higher. A tie counts as half."""
    y, p = np.asarray(y), np.asarray(p, float)
    negatives = np.sort(p[y == 0])
    below = np.searchsorted(negatives, p[y == 1], side="left")
    below_or_equal = np.searchsorted(negatives, p[y == 1], side="right")
    return float((below + below_or_equal).sum() / 2 / (len(below) * len(negatives)))


def average_precision(y, p):
    """Walk down the thresholds. Each gain in recall is weighted by the precision at that point."""
    total, last_recall = 0.0, 0.0
    for threshold in np.unique(p)[::-1]:
        precision, recall = precision_recall(y, p, threshold)
        total += (recall - last_recall) * precision
        last_recall = recall
    return float(total)


def precision_at_k(y, p, k):
    """Share of positives among the k highest scores. Ties keep the order of the rows."""
    top = np.argsort(-np.asarray(p, float), kind="stable")[:k]
    return float(np.asarray(y)[top].mean())


# ---------- 2. Costs ----------
def row_costs(y, p, threshold, cost_fp, cost_fn):
    """What each row costs. Right decisions cost nothing."""
    y, flag = np.asarray(y) == 1, np.asarray(p) >= threshold
    return cost_fp * (flag & ~y) + cost_fn * (~flag & y)


def total_cost(y, p, threshold, cost_fp, cost_fn):
    return float(row_costs(y, p, threshold, cost_fp, cost_fn).sum())


def best_threshold(y, p, cost_fp, cost_fn):
    """Cheapest threshold on the data given, and its cost. Use validation data only.

    Tries every score that occurs, and infinity, which flags nobody. On a tie the lowest threshold wins.
    """
    candidates = np.append(np.unique(p), np.inf)
    costs = [total_cost(y, p, t, cost_fp, cost_fn) for t in candidates]
    best = int(np.argmin(costs))
    return float(candidates[best]), costs[best]


# ---------- 3. Data ----------
def load_bank(path):
    """Features known before the call, and y as 0 or 1. The rows stay in time order."""
    table = pd.read_csv(path, sep=";")
    return table[NUMERIC + CATEGORICAL], (table["y"] == "yes").to_numpy().astype(int)


def undersample(y, seed=SEED):
    """Row positions of all positives and equally many random negatives."""
    y = np.asarray(y)
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    kept = np.random.default_rng(seed).choice(negatives, size=len(positives), replace=False)
    return np.sort(np.concatenate([positives, kept]))


def logistic(class_weight=None):
    from features_lab import make_preprocessor
    return Pipeline([("prep", make_preprocessor(NUMERIC, CATEGORICAL)),
                     ("model", LogisticRegression(class_weight=class_weight, max_iter=2000))])


# ---------- 4. Check, then the experiment ----------
def check():
    y, p = np.array([1, 0, 1, 0, 0]), np.array([0.9, 0.6, 0.4, 0.3, 0.1])     # the example in the lesson
    assert np.isclose(roc_auc(y, p), 5 / 6)
    assert np.isclose(average_precision(y, p), 5 / 6)
    assert best_threshold(y, p, 5, 50) == (0.4, 5.0)
    rng = np.random.default_rng(SEED)
    y, p = rng.integers(0, 2, 500), rng.integers(0, 50, 500) / 50               # many ties on purpose
    assert np.isclose(roc_auc(y, p), roc_auc_score(y, p))
    assert np.isclose(average_precision(y, p), average_precision_score(y, p))
    precision, recall, thresholds = precision_recall_curve(y, p)
    ours = np.array([precision_recall(y, p, t) for t in thresholds])
    assert np.allclose(ours[:, 0], precision[:-1]) and np.allclose(ours[:, 1], recall[:-1])
    print("our scores agree with scikit-learn")


def experiment(path):
    from cross_validation_lab import paired_range
    from leakage_lab import time_split

    X, y = load_bank(path)
    earlier, test = time_split(len(y), 0.2)
    train, valid = time_split(len(earlier), 0.25)               # 60% train, 20% validation, 20% test
    for name, rows in [("train", train), ("validation", valid), ("test", test)]:
        print(f"{name:11s} rows {len(rows):6d}   positives {y[rows].sum():5d}   share {y[rows].mean():.3f}")

    small = train[undersample(y[train])]
    models = {
        "plain": logistic().fit(X.iloc[train], y[train]),
        "weighted": logistic("balanced").fit(X.iloc[train], y[train]),
        "undersampled": logistic().fit(X.iloc[small], y[small]),
    }
    formula = COST_FP / (COST_FP + COST_FN)
    blocks = np.arange(len(test)) // 200                        # neighbouring rows are resampled together
    per_row = {}

    print("\nmodel         mean p  ROC AUC  avg prec  prec@1000")
    chosen = {}
    for name, model in models.items():
        p_valid = model.predict_proba(X.iloc[valid])[:, 1]
        p_test = model.predict_proba(X.iloc[test])[:, 1]
        chosen[name] = best_threshold(y[valid], p_valid, COST_FP, COST_FN)[0]
        print(f"{name:12s}  {p_test.mean():.3f}   {roc_auc(y[test], p_test):.3f}    "
              f"{average_precision(y[test], p_test):.3f}     {precision_at_k(y[test], p_test, 1000):.3f}")
        for rule, threshold in [("0.5", 0.5), ("formula", formula), ("validation", chosen[name])]:
            per_row[f"{name}, {rule}"] = row_costs(y[test], p_test, threshold, COST_FP, COST_FN)

    nobody, everybody = np.zeros(len(test)), np.ones(len(test))
    bought_before = (X["poutcome"].iloc[test] == "success").to_numpy().astype(float)
    for name, flags in [("call nobody", nobody), ("call everybody", everybody), ("call old buyers", bought_before)]:
        per_row[name] = row_costs(y[test], flags, 0.5, COST_FP, COST_FN)

    print("\nthresholds chosen on validation:", {name: round(t, 3) for name, t in chosen.items()})
    print("\ncost per 1,000 customers on the test rows, and the difference from 'plain, validation'")
    reference = per_row["plain, validation"]
    for name, costs in per_row.items():
        mean, low, high = paired_range(reference, costs, groups=blocks)
        print(f"{name:26s} {1000 * costs.mean():8.0f}   {1000 * mean:+8.0f}  ({1000 * low:+.0f} to {1000 * high:+.0f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?")
    args = parser.parse_args()
    check()
    if args.path:
        experiment(args.path)
