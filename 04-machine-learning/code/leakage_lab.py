"""Not run yet. Show what a leaking column, a random split and twin rows do to a score.

Usage: python code/leakage_lab.py data/bank-additional-full.csv
"""
import argparse
import math

import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
BLOCK = 500               # neighbouring calls that are resampled together


# ---------- 1. Splits from scratch ----------
def random_split(n_rows, test_share=0.2, seed=SEED):
    order = np.random.default_rng(seed).permutation(n_rows)
    n_test = round(n_rows * test_share)
    return np.sort(order[n_test:]), np.sort(order[:n_test])


def time_split(n_rows, test_share=0.2, gap=0):
    """Rows must already be in time order. `gap` rows before the test are dropped."""
    n_test = round(n_rows * test_share)
    first_test = n_rows - n_test
    if n_test < 1 or gap < 0 or first_test - gap < 1:
        raise ValueError("no rows left for train or test")
    return np.arange(first_test - gap), np.arange(first_test, n_rows)


def group_split(groups, test_share=0.2, seed=SEED):
    """Send every row of one group to the same side."""
    names = np.unique(groups)
    n_test = math.ceil(len(names) * test_share)
    test_names = np.random.default_rng(seed).permutation(names)[:n_test]
    in_test = np.isin(groups, test_names)
    return np.flatnonzero(~in_test), np.flatnonzero(in_test)


def check_against_library():
    train, test = time_split(100, 0.2, gap=5)
    folds = TimeSeriesSplit(n_splits=2, test_size=20, gap=5).split(np.zeros((100, 1)))
    lib_train, lib_test = list(folds)[-1]
    assert np.array_equal(train, lib_train) and np.array_equal(test, lib_test)

    groups = np.repeat(np.arange(50), 2)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    lib_split = next(splitter.split(groups, groups=groups))
    for train, test in (group_split(groups), lib_split):
        assert not set(groups[train]) & set(groups[test])
        assert len(test) == 20


# ---------- 2. Bank calls ----------
def make_model():
    prepare = make_column_transformer(
        (StandardScaler(), make_column_selector(dtype_include="number")),
        (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
    )
    return make_pipeline(prepare, LogisticRegression(max_iter=1000))


def fit_and_score(X, y, train, test):
    model = make_model().fit(X.iloc[train], y[train])
    return model.predict_proba(X.iloc[test])[:, 1]


def auc_gap_range(y, old, new, rounds=1000, seed=SEED):
    """AUC of new minus old on the same rows, with a 95% range from blocks of rows."""
    blocks = np.array_split(np.arange(len(y)), max(1, len(y) // BLOCK))
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(rounds):
        rows = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        gaps.append(roc_auc_score(y[rows], new[rows]) - roc_auc_score(y[rows], old[rows]))
    low, high = np.percentile(gaps, [2.5, 97.5])
    return roc_auc_score(y, new) - roc_auc_score(y, old), low, high


def bank_lab(path):
    data = pd.read_csv(path, sep=";")            # the file is in date order
    y = (data["y"] == "yes").to_numpy().astype(int)
    leaky = data.drop(columns="y")
    honest = leaky.drop(columns="duration")

    past, future = time_split(len(data))
    for split, (train, test) in (("random", random_split(len(data))), ("time", (past, future))):
        rule = (data["poutcome"].iloc[test] == "success").to_numpy().astype(int)
        with_leak = fit_and_score(leaky, y, train, test)
        without = fit_and_score(honest, y, train, test)
        print(f"\n{split} split, share of yes in test: {y[test].mean():.3f}")
        print(f"  AUC simple rule       {roc_auc_score(y[test], rule):.3f}")
        print(f"  AUC without duration  {roc_auc_score(y[test], without):.3f}")
        print(f"  AUC with duration     {roc_auc_score(y[test], with_leak):.3f}")
        print("  duration minus none: {:.3f}, 95% range {:.3f} to {:.3f}".format(
            *auc_gap_range(y[test], without, with_leak)))
        print("  model minus rule:    {:.3f}, 95% range {:.3f} to {:.3f}".format(
            *auc_gap_range(y[test], rule, without)))

    # Same exam for both: only the training rows differ.
    exam, neighbours = future[::2], future[1::2]
    rng = np.random.default_rng(SEED)
    kept = rng.choice(past, size=len(past) - len(neighbours), replace=False)
    peeking = np.sort(np.concatenate([kept, neighbours]))
    from_past = fit_and_score(honest, y, past, exam)
    from_peeking = fit_and_score(honest, y, peeking, exam)
    print("\nsame exam, training that saw the future minus past only: "
          "{:.3f}, 95% range {:.3f} to {:.3f}".format(
              *auc_gap_range(y[exam], from_past, from_peeking)))


# ---------- 3. Twin rows ----------
def make_twins(customers, rng):
    """Two nearly equal rows per customer. The label is a coin flip per customer."""
    person = rng.normal(size=(customers, 5))
    label = rng.integers(0, 2, size=customers)
    groups = np.repeat(np.arange(customers), 2)
    X = person[groups] + rng.normal(scale=0.01, size=(2 * customers, 5))
    return X, label[groups], groups


def twin_lab(customers=1000):
    X, y, groups = make_twins(customers, np.random.default_rng(SEED))
    print("\ntwin rows, labels are coin flips")
    for name, (train, test) in (("random", random_split(len(y))), ("group", group_split(groups))):
        model = KNeighborsClassifier(n_neighbors=1).fit(X[train], y[train])
        twins = np.isin(groups[test], groups[train]).mean()
        print(f"  {name:6} split: twin in training {twins:.3f}, "
              f"accuracy {model.score(X[test], y[test]):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="bank-additional-full.csv")
    args = parser.parse_args()
    check_against_library()
    twin_lab()
    bank_lab(args.path)
