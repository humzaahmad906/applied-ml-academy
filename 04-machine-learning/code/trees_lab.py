"""Lesson 4.9: trees and forests. This script has not been run yet.

Run from the course folder:  python code/trees_lab.py
Needs numpy and scikit-learn. The data is generated, so the true answer is known.
"""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from cross_validation_lab import paired_range

COLUMNS = ["discount", "is_new", "visits", "page_views", "noise_a", "noise_b"]
LEAF_SIZES = [1, 5, 20, 50]


# --- One tree, from scratch ---

def gini(y):
    """Chance that two rows drawn with replacement have different labels (0 or 1)."""
    p = np.mean(y)
    return 2 * p * (1 - p)


def best_split(X, y, columns):
    """Return (gain, column, cut) for the best single question, or (0, None, None)."""
    n, parent = len(y), gini(y)
    best = (0.0, None, None)
    for column in columns:
        order = np.argsort(X[:, column])
        x, labels = X[order, column], y[order]
        n_left = np.arange(1, n)
        ones_left = np.cumsum(labels)[:-1]
        p_left = ones_left / n_left
        p_right = (labels.sum() - ones_left) / (n - n_left)
        weighted = (n_left * 2 * p_left * (1 - p_left)
                    + (n - n_left) * 2 * p_right * (1 - p_right)) / n
        weighted[x[1:] == x[:-1]] = np.inf       # no cut between equal values
        i = int(np.argmin(weighted))
        gain = parent - weighted[i]
        if gain > best[0] + 1e-12:
            best = (gain, column, (x[i] + x[i + 1]) / 2)
    return best


def grow(X, y, depth, n_columns=None, rng=None):
    """Return a nested dict. A leaf holds the share of ones among its rows."""
    leaf = {"p": float(np.mean(y))}
    if depth == 0 or gini(y) == 0:
        return leaf
    columns = np.arange(X.shape[1])
    if n_columns is not None:
        columns = rng.choice(columns, size=n_columns, replace=False)
    _, column, cut = best_split(X, y, columns)
    if column is None:
        return leaf
    left = X[:, column] <= cut
    return {"column": int(column), "cut": float(cut),
            "left": grow(X[left], y[left], depth - 1, n_columns, rng),
            "right": grow(X[~left], y[~left], depth - 1, n_columns, rng)}


def predict_tree(tree, X):
    if "p" in tree:
        return np.full(len(X), tree["p"])
    left = X[:, tree["column"]] <= tree["cut"]
    out = np.empty(len(X))
    out[left] = predict_tree(tree["left"], X[left])
    out[~left] = predict_tree(tree["right"], X[~left])
    return out


# --- A forest, from scratch ---

def grow_forest(X, y, n_trees, depth, n_columns, seed=0):
    """Return the trees and the out-of-bag prediction for every training row."""
    rng = np.random.default_rng(seed)
    n = len(y)
    trees, total, votes = [], np.zeros(n), np.zeros(n)
    for _ in range(n_trees):
        rows = rng.integers(0, n, size=n)                  # with replacement
        tree = grow(X[rows], y[rows], depth, n_columns=n_columns, rng=rng)
        out = np.setdiff1d(np.arange(n), rows)             # rows this tree never saw
        total[out] += predict_tree(tree, X[out])
        votes[out] += 1
        trees.append(tree)
    oob = np.divide(total, votes, out=np.full(n, np.nan), where=votes > 0)
    return trees, oob


def predict_forest(trees, X):
    return np.mean([predict_tree(tree, X) for tree in trees], axis=0)


# --- Permutation importance, from scratch ---

def permutation_drop(predict, X, y, columns, repeats=20, seed=0):
    """Mean rise in squared error when `columns` are shuffled together."""
    rng = np.random.default_rng(seed)
    base = np.mean((y - predict(X)) ** 2)
    rises = []
    for _ in range(repeats):
        shuffled = X.copy()
        order = rng.permutation(len(X))
        shuffled[:, columns] = X[order][:, columns]
        rises.append(np.mean((y - predict(shuffled)) ** 2) - base)
    return float(np.mean(rises))


# --- The lab ---

def make_orders(n, seed):
    """Orders where a discount helps new customers only. Returns X, y, true chance."""
    rng = np.random.default_rng(seed)
    discount = rng.uniform(0, 30, n)
    is_new = rng.integers(0, 2, n)
    visits = rng.normal(4, 1.5, n)
    page_views = visits + rng.normal(0, 0.3, n)            # nearly a copy of visits
    noise = rng.normal(size=(n, 2))
    log_odds = np.where(is_new == 1, -1.5 + 0.10 * discount, 0.5) + 0.4 * (visits - 4)
    chance = 1 / (1 + np.exp(-log_odds))
    y = (rng.random(n) < chance).astype(int)
    X = np.column_stack([discount, is_new, visits, page_views, noise])
    return X, y, chance


def with_product(X):
    """Add the hand-made column: discount for new customers, else zero."""
    return np.column_stack([X, X[:, 0] * X[:, 1]])


def tuned_tree(X, y):
    search = GridSearchCV(DecisionTreeClassifier(random_state=0),
                          {"min_samples_leaf": LEAF_SIZES},
                          scoring="neg_brier_score", cv=5)
    return search.fit(X, y).best_estimator_


def tuned_forest(X, y, max_features):
    """Choose the leaf size by out-of-bag squared error. No extra split needed."""
    best_error, best_model = np.inf, None
    for leaf in LEAF_SIZES:
        model = RandomForestClassifier(n_estimators=300, max_features=max_features,
                                       min_samples_leaf=leaf, oob_score=True,
                                       n_jobs=-1, random_state=0).fit(X, y)
        error = np.nanmean((y - model.oob_decision_function_[:, 1]) ** 2)
        if error < best_error:
            best_error, best_model = error, model
    return best_model


def fit_all(X, y):
    def logistic():
        return make_pipeline(StandardScaler(), LogisticRegression())
    plain, product = logistic().fit(X, y), logistic().fit(with_product(X), y)
    models = {
        "base rate": DummyClassifier(strategy="prior").fit(X, y),
        "logistic": plain,
        "deep tree": DecisionTreeClassifier(random_state=0).fit(X, y),
        "tuned tree": tuned_tree(X, y),
        "bagged trees": tuned_forest(X, y, None),
        "random forest": tuned_forest(X, y, "sqrt"),
    }
    predict = {name: (lambda Z, m=m: m.predict_proba(Z)[:, 1]) for name, m in models.items()}
    predict["logistic + product"] = lambda Z: product.predict_proba(with_product(Z))[:, 1]
    return models, predict


def check_against_library():
    X, y, _ = make_orders(1000, seed=1)
    ours = predict_tree(grow(X, y, depth=3), X)
    library = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    gap = np.abs(ours - library.predict_proba(X)[:, 1])
    print(f"tree: largest gap between our leaves and scikit-learn {gap.max():.6f}")

    X_new, _, chance = make_orders(5000, seed=2)
    trees, oob = grow_forest(X, y, n_trees=100, depth=8, n_columns=2)
    forest = RandomForestClassifier(n_estimators=100, max_depth=8, max_features=2,
                                    n_jobs=-1, random_state=0).fit(X, y)
    print(f"our forest: out-of-bag squared error {np.nanmean((y - oob) ** 2):.4f}")
    for name, p in [("our forest", predict_forest(trees, X_new)),
                    ("scikit-learn", forest.predict_proba(X_new)[:, 1])]:
        print(f"{name}: error against the true chance {np.mean((p - chance) ** 2):.4f}")


def compare_models(repeats=20):
    X_test, _, chance = make_orders(20000, seed=999)
    errors = {}
    for repeat in range(repeats):
        X, y, _ = make_orders(2000, seed=100 + repeat)
        _, predict = fit_all(X, y)
        for name, f in predict.items():
            errors.setdefault(name, []).append(np.mean((f(X_test) - chance) ** 2))
    print("\nmean squared gap to the true chance, over", repeats, "training sets")
    for name, values in errors.items():
        print(f"{name:20s} {np.mean(values):.4f}")
    for old, new in [("logistic", "random forest"), ("tuned tree", "random forest"),
                     ("bagged trees", "random forest"),
                     ("random forest", "logistic + product")]:
        mean, low, high = paired_range(np.array(errors[old]), np.array(errors[new]))
        print(f"{new} minus {old}: {mean:+.4f} ({low:+.4f} to {high:+.4f})")


def show_importance():
    X, y, _ = make_orders(2000, seed=100)
    X_test, y_test, _ = make_orders(5000, seed=998)
    models, predict = fit_all(X, y)
    forest, f = models["random forest"], predict["random forest"]
    library = permutation_importance(forest, X_test, y_test, scoring="neg_brier_score",
                                     n_repeats=20, random_state=0)
    print("\ncolumn, impurity importance, shuffle (library), shuffle (ours)")
    for j, name in enumerate(COLUMNS):
        print(f"{name:12s} {forest.feature_importances_[j]:.3f} "
              f"{library.importances_mean[j]:.4f} "
              f"{permutation_drop(f, X_test, y_test, [j]):.4f}")
    both = permutation_drop(f, X_test, y_test, [2, 3])
    print(f"visits and page_views shuffled together: {both:.4f}")


if __name__ == "__main__":
    check_against_library()
    compare_models()
    show_importance()
