"""Lesson 4.8. Cross-validation, paired differences and the cost of picking a winner. Not run yet.

python code/cross_validation_lab.py                       # three labs on generated data
python code/cross_validation_lab.py --bike data/day.csv   # adds the Bike Sharing lab
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import (KFold, RandomizedSearchCV, StratifiedKFold, TimeSeriesSplit,
                                     cross_val_score, cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from leakage_lab import time_split


# ---------- 1. Folds from scratch ----------
def make_folds(n_rows, k=5, groups=None, seed=0):
    """List of (train, valid) row positions. With groups, a whole group goes to one fold."""
    labels = np.arange(n_rows) if groups is None else np.asarray(groups)
    names, code = np.unique(labels, return_inverse=True)
    if len(names) < k:
        raise ValueError(f"{len(names)} groups cannot fill {k} folds")
    order = np.random.default_rng(seed).permutation(len(names))
    fold_of_group = np.empty(len(names), dtype=int)
    fold_of_group[order] = np.arange(len(names)) % k      # deal the groups out like cards
    fold = fold_of_group[code]
    return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(k)]


# ---------- 2. Is the new method better? ----------
def paired_range(old_loss, new_loss, groups=None, rounds=2000, seed=0):
    """Mean of new_loss - old_loss with a 95% bootstrap range. Below zero: the new method is better."""
    diff = np.asarray(new_loss, dtype=float) - np.asarray(old_loss, dtype=float)
    labels = np.arange(len(diff)) if groups is None else np.asarray(groups)
    if len(labels) != len(diff):
        raise ValueError("groups needs one label per row")
    names, code = np.unique(labels, return_inverse=True)
    if len(names) < 2:
        raise ValueError("need at least two groups to resample")
    total = np.bincount(code, weights=diff)               # summed difference per group
    rows = np.bincount(code)                              # rows per group
    rng = np.random.default_rng(seed)
    means = np.empty(rounds)
    for r in range(rounds):
        pick = rng.integers(len(names), size=len(names))  # whole groups, with repeats
        means[r] = total[pick].sum() / rows[pick].sum()
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


# ---------- 3. Lab A: does the ranking survive a new split? ----------
def ranking_lab(n_rows=300, repeats=50):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_rows, 8))
    logit = X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 2]
    y = (rng.random(n_rows) < 1 / (1 + np.exp(-logit))).astype(int)
    a = make_pipeline(StandardScaler(), LogisticRegression())
    b = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25))
    single, folded = [], []
    for seed in range(repeats):
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        single.append(b.fit(X_tr, y_tr).score(X_va, y_va) - a.fit(X_tr, y_tr).score(X_va, y_va))
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)   # same folds for both
        folded.append(np.mean(cross_val_score(b, X, y, cv=cv) - cross_val_score(a, X, y, cv=cv)))
    print("\nLab A. accuracy of k-NN minus accuracy of logistic regression, over", repeats, "seeds")
    for name, gaps in [("one split", np.array(single)), ("5 folds", np.array(folded))]:
        print(f"{name:10s} mean {gaps.mean():+.3f}  SD {gaps.std(ddof=1):.3f}  "
              f"k-NN ahead {np.mean(gaps > 0):.0%}  logistic ahead {np.mean(gaps < 0):.0%}")


# ---------- 4. Lab B: search on labels that are pure noise ----------
def noise_search_lab(n_rows=200, n_columns=40, budgets=(1, 10, 100, 500)):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n_rows, n_columns))
    y = rng.integers(0, 2, size=n_rows)                   # coin flips: nothing can be learned
    X_new = rng.normal(size=(20_000, n_columns))
    y_new = rng.integers(0, 2, size=20_000)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    trials = []
    for _ in range(max(budgets)):
        columns = rng.choice(n_columns, size=rng.integers(1, 11), replace=False)
        c = float(loguniform.rvs(1e-3, 1e3, random_state=rng))
        score = cross_val_score(LogisticRegression(C=c), X[:, columns], y, cv=cv).mean()
        trials.append((score, columns, c))
    print("\nLab B. labels are coin flips, so the true accuracy of every setting is 0.5")
    for budget in budgets:
        score, columns, c = max(trials[:budget], key=lambda t: t[0])
        fresh = LogisticRegression(C=c).fit(X[:, columns], y).score(X_new[:, columns], y_new)
        print(f"settings tried {budget:4d}  best fold score {score:.3f}  same setting on fresh rows {fresh:.3f}")


# ---------- 5. Lab C: preparation outside the pipeline ----------
def selection_leak_lab(n_rows=100, n_columns=2000, keep=10):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(n_rows, n_columns))
    y = rng.integers(0, 2, size=n_rows)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    chosen = SelectKBest(f_classif, k=keep).fit_transform(X, y)      # the mistake: sees every label
    wrong = cross_val_score(LogisticRegression(), chosen, y, cv=cv)
    right = cross_val_score(make_pipeline(SelectKBest(f_classif, k=keep), LogisticRegression()), X, y, cv=cv)
    print("\nLab C. pick 10 of 2,000 noise columns")
    print(f"picked before the folds {wrong.mean():.3f}   picked inside each fold {right.mean():.3f}")


# ---------- 6. Lab D: Bike Sharing ----------
def bike_table(path):
    """Columns known in advance only: no weather, no casual, no registered."""
    df = pd.read_csv(path).sort_values("dteday").reset_index(drop=True)
    X = pd.DataFrame({"years": np.arange(len(df)) / 365.25,
                      "workingday": df["workingday"], "holiday": df["holiday"]}, dtype=float)
    for m in range(1, 13):
        X[f"month_{m}"] = (df["mnth"] == m).astype(float)
    for d in range(7):
        X[f"weekday_{d}"] = (df["weekday"] == d).astype(float)
    week = np.arange(len(df)) // 7
    return df, X.to_numpy(), df["cnt"].to_numpy(dtype=float), week


def month_weekday_mean(df, y, train, test):
    """Baseline: the training mean for this month and weekday, or the overall mean if never seen."""
    past = df.iloc[train].assign(target=y[train])
    table = past.groupby(["mnth", "weekday"])["target"].mean()
    keys = zip(df["mnth"].iloc[test], df["weekday"].iloc[test])
    return np.array([table.get(key, y[train].mean()) for key in keys], dtype=float)


def bike_lab(path, n_iter=30):
    df, X, y, week = bike_table(path)
    train, test = time_split(len(y), 0.2)                 # the last part stays locked
    base_loss = np.abs(y[test] - month_weekday_mean(df, y, train, test))
    print(f"\nLab D. month and weekday mean: MAE on the locked days {base_loss.mean():.0f}")
    models = {"ridge": (Ridge(), {"ridge__alpha": loguniform(1e-2, 1e4)}),
              "k-NN": (KNeighborsRegressor(), {"kneighborsregressor__n_neighbors": randint(1, 61)})}
    fold_plans = {"shuffled": KFold(n_splits=5, shuffle=True, random_state=0),
                  "time": TimeSeriesSplit(n_splits=5)}
    for name, (model, space) in models.items():
        for plan, cv in fold_plans.items():
            search = RandomizedSearchCV(make_pipeline(StandardScaler(), model), space, n_iter=n_iter,
                                        cv=cv, scoring="neg_mean_absolute_error", random_state=0)
            search.fit(X[train], y[train])
            loss = np.abs(y[test] - search.predict(X[test]))
            mean, low, high = paired_range(base_loss, loss, groups=week[test])
            print(f"{name:6s} {plan:9s} fold MAE {-search.best_score_:6.0f}  locked MAE {loss.mean():6.0f}  "
                  f"minus baseline {mean:+.0f} ({low:+.0f} to {high:+.0f})  {search.best_params_}")
    # Nested: the whole search is repeated inside each outer training part.
    inner = RandomizedSearchCV(make_pipeline(StandardScaler(), Ridge()), models["ridge"][1], n_iter=n_iter,
                               cv=TimeSeriesSplit(n_splits=4), scoring="neg_mean_absolute_error", random_state=0)
    outer = cross_validate(inner, X[train], y[train], cv=TimeSeriesSplit(n_splits=5),
                           scoring="neg_mean_absolute_error", return_estimator=True)
    print("nested time folds, ridge:", np.round(-outer["test_score"]),
          "chosen alpha:", [float(f"{e.best_params_['ridge__alpha']:.3g}") for e in outer["estimator"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bike", help="path to day.csv from the UCI Bike Sharing dataset")
    args = parser.parse_args()
    a = [0.80, 0.84, 0.78, 0.86, 0.82]
    b = [0.82, 0.85, 0.80, 0.87, 0.84]
    gaps = np.subtract(b, a)
    print(f"hand example: mean gap {gaps.mean():.3f}, SD of the gaps {gaps.std(ddof=1):.4f}")
    ranking_lab()
    noise_search_lab()
    selection_leak_lab()
    if args.bike:
        bike_lab(args.bike)
