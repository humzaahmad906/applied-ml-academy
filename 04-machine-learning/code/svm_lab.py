"""Lesson 4.16. A support vector machine from scratch, and a fair race against its rivals.

What was tried: `check` ran without an error (hand sums, and our solver against scikit-learn 1.8). The
experiment was only started on a very small sample, to see that the code works. The full experiment has not
been run, so lesson 4.16 states no results from it.

uv pip install numpy pandas scipy scikit-learn
python code/svm_lab.py check          # the hand sums, and our solver against scikit-learn
python code/svm_lab.py                # the experiment; the digits come with scikit-learn, nothing is downloaded
"""
import sys

import numpy as np
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from cross_validation_lab import paired_range

SEED = 0


# ---------- 1. The pieces ----------
def hinge(y, score):
    """y is -1 or +1. Zero for a row on the right side with room to spare."""
    return np.maximum(0.0, 1.0 - y * score)


def linear_kernel(A, B):
    return A @ B.T


def rbf_kernel(A, B, gamma):
    squared = (A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(squared, 0.0))      # rounding can make a zero slightly negative


# ---------- 2. The solver ----------
def fit_svm(K, y, C, rounds=2000, tol=1e-7):
    """One alpha per row. Add 1 to the kernel before the call: that gives the model its intercept."""
    alpha, score = np.zeros(len(y)), np.zeros(len(y))
    for _ in range(rounds):
        largest = 0.0
        for i in range(len(y)):
            wanted = alpha[i] + (1.0 - y[i] * score[i]) / K[i, i]    # would put row i exactly on the edge
            step = min(max(wanted, 0.0), C) - alpha[i]
            alpha[i] += step
            score += step * y[i] * K[:, i]
            largest = max(largest, abs(step))
        if largest < tol:
            break
    return alpha


def svm_scores(K_new, y, alpha):
    """K_new has one row per new point and one column per training row."""
    return K_new @ (alpha * y)


# ---------- 3. Check ----------
def check():
    assert np.allclose(hinge(np.array([1, 1, 1, -1]), np.array([2, 0.5, -1, -3])), [0, 0.5, 2, 0])

    # Sections 2 and 4: the street without, then with, the odd row at 5
    x, y = np.array([1, 2, 6, 6, 7.0]), np.array([-1, -1, 1, 1, 1])
    hard = SVC(kernel="linear", C=100).fit(x[:, None], y)
    assert np.isclose(hard.coef_[0, 0], 0.5, atol=1e-3) and np.isclose(hard.intercept_[0], -2, atol=1e-2)
    x, y = np.append(x, 5.0), np.append(y, -1)
    for C, w, border in [(0.3, 0.5, 4), (1, 1, 5), (1.5, 1.5, 16 / 3), (2, 2, 5.5), (10, 2, 5.5)]:
        model = SVC(kernel="linear", C=C, tol=1e-8).fit(x[:, None], y)
        assert np.isclose(model.coef_[0, 0], w, atol=1e-3)
        assert np.isclose(-model.intercept_[0] / model.coef_[0, 0], border, atol=1e-3)

    # Section 5: a kernel is a dot product in a longer table
    def long_row(v):
        return np.array([v[0] ** 2, np.sqrt(2) * v[0] * v[1], v[1] ** 2])
    a, b = np.array([1.0, 2.0]), np.array([3.0, 1.0])
    assert np.isclose(long_row(a) @ long_row(b), 25) and np.isclose((a @ b) ** 2, 25)

    # Section 6: four rows with votes of equal weight
    rows, votes = np.array([-2, -1, 1, 2.0])[:, None], np.array([1, -1, -1, 1])
    scores = rbf_kernel(np.array([[0.0], [1.6]]), rows, 0.5) @ votes
    assert np.allclose(scores, [-0.942, 0.055], atol=1e-3)

    # Our solver against LinearSVC, which also penalises the intercept, so both solve the same problem
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(120, 2))
    y = np.where((X ** 2).sum(axis=1) + 0.5 * rng.normal(size=120) > 1.4, 1, -1)
    K = linear_kernel(X, X) + 1
    ours = svm_scores(K, y, fit_svm(K, y, C=1.0))
    library = LinearSVC(loss="hinge", dual=True, C=1.0, tol=1e-9, max_iter=1_000_000).fit(X, y)
    assert np.allclose(ours, library.decision_function(X), atol=1e-3)

    # The curved case: rows of L are explicit columns whose dot products give the RBF kernel
    K = rbf_kernel(X, X, 0.5)
    L = np.linalg.cholesky(K + 1e-8 * np.eye(len(K)))
    ours = svm_scores(K + 1, y, fit_svm(K + 1, y, C=1.0))
    library = LinearSVC(loss="hinge", dual=True, C=1.0, tol=1e-9, max_iter=1_000_000).fit(L, y)
    assert np.allclose(ours, library.decision_function(L), atol=1e-2)
    print("the hand sums and the solver agree with scikit-learn")


# ---------- 4. The experiment ----------
def gamma_grid(X):
    """Steps around the scikit-learn default, 1 / (columns * variance)."""
    return (np.array([0.1, 0.3, 1, 3, 10]) / (X.shape[1] * X.var())).tolist()


def candidates(X):
    """Name -> (unfitted model, settings to try)."""
    costs = [0.01, 0.1, 1, 10, 100]
    return {
        "largest class": (DummyClassifier(), {}),
        "logistic": (LogisticRegression(max_iter=5000), {"C": costs}),
        "linear SVM": (SVC(kernel="linear"), {"C": costs}),
        "k-NN": (KNeighborsClassifier(), {"n_neighbors": [1, 3, 5, 11, 21]}),
        "RBF SVM": (SVC(), {"C": costs, "gamma": gamma_grid(X)}),
        "boosting": (HistGradientBoostingClassifier(early_stopping=False, random_state=SEED),
                     {"min_samples_leaf": [5, 20], "max_iter": [50, 200]}),
    }


def race(X_train, y_train, X_test, y_test):
    """Tune every model on the training rows only. Print test errors, and the gap to boosting."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    wrong, notes = {}, {}
    for name, (model, grid) in candidates(X_train).items():
        search = GridSearchCV(model, grid, cv=cv).fit(X_train, y_train)
        wrong[name] = (search.predict(X_test) != y_test).astype(float)
        notes[name] = search.best_params_
        if isinstance(search.best_estimator_, SVC):
            notes[name]["support vectors"] = len(search.best_estimator_.support_)
    for name, errors in wrong.items():
        mean, low, high = paired_range(wrong["boosting"], errors)
        print(f"  {name:14s} error {errors.mean():.3f}   minus boosting {mean:+.3f} [{low:+.3f}, {high:+.3f}]"
              f"   {notes[name]}")


def digits_lab(sizes=(100, 300, 1000), test_rows=600):
    X, y = load_digits(return_X_y=True)
    X = X / 16                                            # every pixel has the same unit, so one fixed scale
    X_pool, X_test, y_pool, y_test = train_test_split(X, y, test_size=test_rows, stratify=y, random_state=SEED)
    for size in sizes:
        print(f"\ndigits, {size} training rows")
        race(X_pool[:size], y_pool[:size], X_test, y_test)


def boxes(rows, rng, useless=20):
    """The label follows two yes/no questions. The other columns hold nothing. One label in ten is flipped."""
    X = rng.normal(size=(rows, 2 + useless))
    y = ((X[:, 0] > 0.5) | (X[:, 1] > 1.0)).astype(int)
    flipped = rng.random(rows) < 0.1
    return X, np.where(flipped, 1 - y, y)


def boxes_lab(train_rows=1000, test_rows=5000):
    rng = np.random.default_rng(SEED)
    X_train, y_train = boxes(train_rows, rng)
    X_test, y_test = boxes(test_rows, rng)
    print(f"\nboxes, {train_rows} training rows; no model can get below an error of about 0.1")
    race(X_train, y_train, X_test, y_test)


def units_lab(train_rows=1000, test_rows=600):
    """Write one column in a unit 1,000 times smaller, and see who notices."""
    X, y = load_digits(return_X_y=True)
    X = X / 16
    X[:, 20] *= 1000
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=train_rows, test_size=test_rows,
                                                        stratify=y, random_state=SEED)
    print("\ndigits with one column in another unit")
    for name, model in {"RBF SVM, as it is": SVC(), "RBF SVM, scaled": make_pipeline(StandardScaler(), SVC())}.items():
        print(f"  {name:18s} error {np.mean(model.fit(X_train, y_train).predict(X_test) != y_test):.3f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    else:
        digits_lab()
        boxes_lab()
        units_lab()
