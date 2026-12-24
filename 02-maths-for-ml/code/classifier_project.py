"""Lesson 2.24, project 2. This script has not been run yet.

A softmax classifier in NumPy, and the tool that checks its gradient first.

    python code/classifier_project.py check
    python code/classifier_project.py tune
    python code/classifier_project.py test --lr 0.5 --l2 0.001     (your chosen values)
"""
import argparse

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from gradients_lab import numeric_gradient
from softmax_lab import cross_entropy, score_gradient

SEED = 0
CLASSES = 10
RATES = (0.1, 0.5, 1.0)
PENALTIES = (0.0, 1e-4, 1e-3, 1e-2)


def objective(W, b, X, y, l2):
    """Mean cross-entropy plus the penalty on W."""
    return cross_entropy(X @ W.T + b, y) + 0.5 * l2 * np.sum(W**2)


def gradients(W, b, X, y, l2):
    D = score_gradient(X @ W.T + b, y)          # (n, classes), already divided by n
    return D.T @ X + l2 * W, D.sum(axis=0)


def fit(X, y, classes, lr=0.5, steps=500, l2=1e-3):
    """Full-batch gradient descent from zeros."""
    W, b = np.zeros((classes, X.shape[1])), np.zeros(classes)
    for _ in range(steps):
        G_W, G_b = gradients(W, b, X, y, l2)
        W = W - lr * G_W
        b = b - lr * G_b
    return W, b


def predict(X, W, b):
    return np.argmax(X @ W.T + b, axis=1)


def check(f, grad, w):
    """Largest error between grad(w) and the numeric gradient of f at w."""
    exact, numeric = grad(w), numeric_gradient(f, w)
    if exact.shape != w.shape:
        raise ValueError(f"gradient has shape {exact.shape}, weights have {w.shape}")
    scale = np.maximum(1, np.maximum(np.abs(exact), np.abs(numeric)))
    return float(np.max(np.abs(exact - numeric) / scale))


# ---------- the data ----------

def load_splits():
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    rest, test = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    train, val = train_test_split(
        rest, test_size=0.25, stratify=y[rest], random_state=SEED)
    return {name: (X[rows], y[rows])
            for name, rows in (("train", train), ("val", val), ("test", test))}


# ---------- stage 1: check ----------

def hand_example():
    X, y = np.array([[1.0, 2.0], [2.0, -1.0]]), np.array([1, 0])
    W, b = np.zeros((2, 2)), np.zeros(2)
    assert np.isclose(objective(W, b, X, y, 0), np.log(2))
    G_W, G_b = gradients(W, b, X, y, 0)
    assert np.allclose(G_W, [[-0.25, 0.75], [0.25, -0.75]])
    assert np.allclose(G_b, 0)
    W, b = fit(X, y, 2, lr=0.5, steps=1, l2=0)
    assert np.allclose(W[1] - W[0], [-0.25, 0.75])
    assert np.isclose(objective(W, b, X, y, 0), 0.252, atol=5e-4)


def planted_bugs():
    """Four classes and four features, so W is square on purpose."""
    rng = np.random.default_rng(SEED)
    X, y = rng.normal(size=(12, 4)), rng.integers(0, 4, 12)
    W, b, l2 = rng.normal(size=(4, 4)), rng.normal(size=4), 0.1

    def f(w):
        return objective(w, b, X, y, l2)

    def right(w):
        return gradients(w, b, X, y, l2)[0]

    versions = {
        "correct": right,
        "missing 1/n": lambda w: len(y) * (right(w) - l2 * w) + l2 * w,
        "wrong sign": lambda w: -right(w),
        "forgotten penalty": lambda w: right(w) - l2 * w,
        "transposed": lambda w: right(w).T,
    }
    print("version | shape is right | error at random W | error at W = 0")
    for name, grad in versions.items():
        print(f"{name:17s} | {grad(W).shape == W.shape} | {check(f, grad, W):.1e} | "
              f"{check(f, grad, np.zeros_like(W)):.1e}")
    bias_error = check(lambda v: objective(W, v, X, y, l2),
                       lambda v: gradients(W, v, X, y, l2)[1], b)
    print(f"bias gradient, error {bias_error:.1e}")


def check_on_digits(X, y):
    rng = np.random.default_rng(SEED)
    X, y = X[:20], y[:20]
    W, b = rng.normal(0, 0.1, (CLASSES, X.shape[1])), np.zeros(CLASSES)
    error = check(lambda w: objective(w, b, X, y, 1e-3),
                  lambda w: gradients(w, b, X, y, 1e-3)[0], W)
    print(f"digits, 20 images, error {error:.1e}")
    start = objective(np.zeros_like(W), b, X, y, 0)
    assert np.isclose(start, np.log(CLASSES))
    W, b = fit(X, y, CLASSES, lr=0.5, steps=5000, l2=0)
    print(f"20 images without a penalty: loss {start:.3f} at the start, "
          f"{objective(W, b, X, y, 0):.4f} after 5000 steps")


# ---------- stage 2: tune ----------

def tune(splits):
    (X, y), (X_val, y_val) = splits["train"], splits["val"]
    print("lr | l2 | training objective | validation loss | validation accuracy")
    best = None
    for lr in RATES:
        for l2 in PENALTIES:
            W, b = fit(X, y, CLASSES, lr=lr, l2=l2)
            val_loss = cross_entropy(X_val @ W.T + b, y_val)
            accuracy = np.mean(predict(X_val, W, b) == y_val)
            print(f"{lr} | {l2} | {objective(W, b, X, y, l2):.4f} | "
                  f"{val_loss:.4f} | {accuracy:.3f}")
            if best is None or val_loss < best[0]:
                best = (val_loss, lr, l2)
    print(f"lowest validation loss: --lr {best[1]} --l2 {best[2]}")


# ---------- stage 3: test ----------

def nearest_average(X, y, classes):
    """The nearest class average, written as a linear classifier."""
    M = np.array([X[y == k].mean(axis=0) for k in range(classes)])
    return M, -0.5 * np.sum(M**2, axis=1)


def test(splits, lr, l2):
    (X, y), (X_test, y_test) = splits["train"], splits["test"]
    W, b = fit(X, y, CLASSES, lr=lr, l2=l2)
    assert np.allclose(W.sum(axis=0), 0)        # see section 5 of the lesson

    # written for scikit-learn 1.8; from 1.10 on use alpha=len(y) * l2 instead of C
    C = np.inf if l2 == 0 else 1 / (len(y) * l2)
    library = LogisticRegression(C=C, max_iter=5000, tol=1e-6).fit(X, y)
    ours = objective(W, b, X, y, l2)
    theirs = objective(library.coef_, library.intercept_, X, y, l2)
    print(f"training objective: ours {ours:.5f}, library {theirs:.5f}")

    answers = {
        "most common class": np.full(len(y_test), np.bincount(y).argmax()),
        "nearest average": predict(X_test, *nearest_average(X, y, CLASSES)),
        "ours": predict(X_test, W, b),
        "scikit-learn": library.predict(X_test),
    }
    for name, guess in answers.items():
        right = int(np.sum(guess == y_test))
        share = right / len(y_test)
        error = np.sqrt(share * (1 - share) / len(y_test))
        print(f"{name:17s} | {right} of {len(y_test)} | {share:.3f} | "
              f"standard error {error:.3f}")
    print(f"ours and scikit-learn differ on "
          f"{np.sum(answers['ours'] != answers['scikit-learn'])} images")

    table = np.zeros((CLASSES, CLASSES), dtype=int)
    np.add.at(table, (y_test, answers["ours"]), 1)
    print("rows: true digit, columns: our answer")
    print(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("check", "tune", "test"))
    parser.add_argument("--lr", type=float)
    parser.add_argument("--l2", type=float)
    args = parser.parse_args()
    splits = load_splits()
    if args.stage == "check":
        hand_example()
        planted_bugs()
        check_on_digits(*splits["train"])
    elif args.stage == "tune":
        tune(splits)
    elif args.lr is None or args.l2 is None:
        parser.error("test needs --lr and --l2, the values you chose with tune")
    else:
        test(splits, args.lr, args.l2)


if __name__ == "__main__":
    main()
