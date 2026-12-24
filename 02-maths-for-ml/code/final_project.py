"""Run once on a CPU without errors. Final project of course 2: 64 pixels or 20 PCA scores, which model do we ship?

python code/final_project.py check    gradient and merge checks on random numbers, no digits needed
python code/final_project.py tune     choose the settings of A and B on the validation images
python code/final_project.py test     open the test images, once
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from classifier_project import fit, gradients, objective, predict
from gradients_lab import numeric_gradient
from intervals_lab import bootstrap, wilson
from softmax_lab import cross_entropy
from tests_lab import sign_flip_test

# Fixed before any score was seen. Write your reasons in the report.
MARGIN = 0.01
COMPONENTS = 20
RATES = (0.1, 0.5, 1.0)
PENALTIES = (0.0, 1e-4, 1e-3, 1e-2)
STEPS = 500
SEED = 27

RESULTS = Path(__file__).resolve().parent / "final_project_results"
CLASSES = 10


def split():
    """450 test images, 449 for validation, the rest for training. Also returns the row numbers."""
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    rows = np.arange(len(y))
    rest, test = train_test_split(rows, test_size=450, random_state=SEED, stratify=y)
    train, val = train_test_split(rest, test_size=449, random_state=SEED, stratify=y[rest])
    return X, y, train, val, test


def fit_pca(X_train, k):
    """Mean (d,) and the first k directions (k, d), from training rows only."""
    mean = X_train.mean(axis=0)
    _, _, Vt = np.linalg.svd(X_train - mean, full_matrices=False)
    return mean, Vt[:k]


def merge(W, b, mean, V):
    """Turn 'PCA, then a linear layer' into one linear layer on the pixels."""
    W_pixels = W @ V
    return W_pixels, b - W_pixels @ mean


def check():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(6, 5)), np.array([0, 1, 2, 2, 1, 0])
    mean, V = fit_pca(X, 2)
    X_small, l2 = (X - mean) @ V.T, 0.1
    W_small, b_small = rng.normal(size=(3, 2)), rng.normal(size=3)
    W, b = merge(W_small, b_small, mean, V)

    # the merged layer is the same model, with the same penalty
    assert np.allclose(X_small @ W_small.T + b_small, X @ W.T + b)
    assert np.isclose(objective(W_small, b_small, X_small, y, l2), objective(W, b, X, y, l2))

    # B's gradient: against small nudges, and against A's gradient (section 3 of the lesson)
    G_small, _ = gradients(W_small, b_small, X_small, y, l2)
    nudged = numeric_gradient(lambda w: objective(w, b_small, X_small, y, l2), W_small)
    assert np.allclose(G_small, nudged, atol=1e-6)
    G, G_b = gradients(W, b, X, y, l2)
    assert np.allclose(G_small, G @ V.T - np.outer(G_b, V @ mean))

    invented = np.r_[np.ones(14), -np.ones(6), np.zeros(430)]
    half = 1.96 * invented.std() / np.sqrt(450)
    assert np.allclose((invented.mean() - half, invented.mean() + half), (-0.0016, 0.0372), atol=5e-5)
    assert np.isclose(sign_flip_test(invented), 0.115, atol=0.015)
    print("All checks passed.")


def tune_one(X_train, y_train, X_val, y_val):
    """The same 12 settings for both models. The lowest validation loss wins, as in lesson 2.24."""
    tried = []
    for lr in RATES:
        for l2 in PENALTIES:
            W, b = fit(X_train, y_train, CLASSES, lr=lr, steps=STEPS, l2=l2)
            tried.append({"lr": lr, "l2": l2,
                          "train_objective": objective(W, b, X_train, y_train, l2),
                          "val_loss": cross_entropy(X_val @ W.T + b, y_val),
                          "val_accuracy": np.mean(predict(X_val, W, b) == y_val)})
    return min(tried, key=lambda t: t["val_loss"]), tried


def tune():
    X, y, train, val, _ = split()
    mean, V = fit_pca(X[train], COMPONENTS)
    choice = {}
    for name, view in (("A", lambda Z: Z), ("B", lambda Z: (Z - mean) @ V.T)):
        best, tried = tune_one(view(X[train]), y[train], view(X[val]), y[val])
        choice[name] = {"lr": best["lr"], "l2": best["l2"]}
        print(f"Model {name}")
        for t in tried:
            print("  ", "  ".join(f"{key} {value:.4f}" for key, value in t.items()))
        print("   chosen:", choice[name])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "choice.json").write_text(json.dumps(choice, indent=2))


def verdict(low, high, margin):
    """The decision rule from the lesson, in order."""
    if low > 0:
        return "B is better"
    if high < 0:
        return "B is worse"
    if low > -margin:
        return "B is not worse by more than the margin"
    return "cannot tell"


def draw(image):
    shades = " .:-=+*#%@"
    for row in image.reshape(8, 8):
        print("   ", "".join(shades[int(round(v * 9))] * 2 for v in row))


def test():
    report_file = RESULTS / "report.json"
    if report_file.exists():
        sys.exit(f"{report_file} exists. The test images have been used.")
    choice = json.loads((RESULTS / "choice.json").read_text())

    X, y, train, _, test_rows = split()
    mean, V = fit_pca(X[train], COMPONENTS)
    W_a, b_a = fit(X[train], y[train], CLASSES, steps=STEPS, **choice["A"])
    W_b, b_b = fit((X[train] - mean) @ V.T, y[train], CLASSES, steps=STEPS, **choice["B"])
    W_b, b_b = merge(W_b, b_b, mean, V)        # from here on both models read 64 pixels

    X_test, y_test = X[test_rows], y[test_rows]
    answer_a, answer_b = predict(X_test, W_a, b_a), predict(X_test, W_b, b_b)
    right_a, right_b = (answer_a == y_test).astype(int), (answer_b == y_test).astype(int)
    diff, n = right_b - right_a, len(y_test)
    low, high = bootstrap(diff)
    report = {
        "n": n,
        "A": [int(right_a.sum()), *wilson(int(right_a.sum()), n)],
        "B": [int(right_b.sum()), *wilson(int(right_b.sum()), n)],
        "only_A_right": int(np.sum(diff == -1)),
        "only_B_right": int(np.sum(diff == 1)),
        "difference": [float(diff.mean()), low, high],
        "p_value": sign_flip_test(diff),
        "margin": MARGIN,
        "verdict": verdict(low, high, MARGIN),
    }
    report_file.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    print("\nImages that both models miss")
    for i in np.flatnonzero((right_a == 0) & (right_b == 0)):
        print(f"\nrow {test_rows[i]}: label {y_test[i]}, A says {answer_a[i]}, B says {answer_b[i]}")
        draw(X_test[i])


if __name__ == "__main__":
    commands = {"check": check, "tune": tune, "test": test}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]]()
