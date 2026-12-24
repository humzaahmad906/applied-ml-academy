"""Run once on a CPU without errors. Mini-batch steps, momentum and Adam, compared with equal tuning.

python code/optimisers_lab.py          # hand checks first, then the comparison
python code/optimisers_lab.py check    # only the hand checks

uv pip install numpy
"""
import sys
from itertools import combinations

import numpy as np

ROWS, FEATURES = 2000, 10
BATCH, STEPS = 32, 1000
RATES = 10.0 ** np.arange(-4, 1.01, 0.5)        # 0.0001 to 10, the same list for every method
TUNE_SEEDS = range(5)
TEST_SEEDS = range(100, 120)                    # never used to choose a rate
FAILED = 9.0                                    # score of a run that blew up


# --- the three methods: weights and gradient in, new weights out ----------------

def sgd_step(w, g, state, lr):
    return w - lr * g


def momentum_step(w, g, state, lr, beta=0.9):
    state["v"] = beta * state.get("v", 0.0) + g
    return w - lr * state["v"]


def adam_step(w, g, state, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    t = state["t"] = state.get("t", 0) + 1
    state["m"] = beta1 * state.get("m", 0.0) + (1 - beta1) * g
    state["v"] = beta2 * state.get("v", 0.0) + (1 - beta2) * g ** 2
    m_hat = state["m"] / (1 - beta1 ** t)
    v_hat = state["v"] / (1 - beta2 ** t)
    return w - lr * m_hat / (np.sqrt(v_hat) + eps)


METHODS = {"SGD": sgd_step, "momentum": momentum_step, "Adam": adam_step}


# --- the examples from the text ---------------------------------------------------

def check():
    # all batches of two from four row gradients: right on average, and the spread
    rows = np.array([6.0, 2.0, -1.0, 1.0])
    batches = np.array([np.mean(b) for b in combinations(rows, 2)])
    assert np.allclose(sorted(batches), [0, 0.5, 1.5, 2.5, 3.5, 4])
    assert np.isclose(batches.mean(), rows.mean())
    assert np.isclose(rows.var(), 6.5)
    assert np.isclose(batches.var(), 6.5 / 2 * (4 - 2) / (4 - 1))

    # a rate of 1/t turns SGD on 0.5 * (x - c)^2 into a running mean
    x = 0.0
    for t, c in enumerate(rows, start=1):
        x = sgd_step(x, x - c, {}, 1 / t)
    assert np.isclose(x, rows.mean())

    # momentum with a steady gradient and with one that flips its sign
    steady, flipping = {}, {}
    for t in range(200):
        momentum_step(0.0, 1.0, steady, 0.1)
        momentum_step(0.0, (-1.0) ** t, flipping, 0.1)
    assert np.isclose(steady["v"], 10)
    assert np.isclose(abs(flipping["v"]), 1 / 1.9)

    # momentum on curvatures 1 and 100: both directions shrink by 9/11 per step
    beta, lr = (9 / 11) ** 2, 4 / 121
    for curvature in (1, 100):
        roots = np.roots([1, -(1 + beta - lr * curvature), beta])
        assert np.allclose(np.abs(roots), 9 / 11, atol=1e-6)

    # Adam, gradients 4 then 2, no epsilon
    state = {}
    first = adam_step(0.0, 4.0, state, 1.0, eps=0.0)
    second = adam_step(first, 2.0, state, 1.0, eps=0.0)
    assert np.isclose(first, -1)
    assert np.isclose(state["m"], 0.56) and np.isclose(state["v"], 0.019984)
    assert np.isclose(state["m"] / (1 - 0.9 ** 2), 2.9474, atol=1e-4)
    assert np.isclose(state["v"] / (1 - 0.999 ** 2), 9.9970, atol=1e-4)
    assert np.isclose(first - second, 0.932, atol=1e-3)

    # the saddle x^2 - y^2, from exactly on the ridge and from a hair beside it
    slope = np.array([2.0, -2.0])
    on, beside = np.array([1.0, 0.0]), np.array([1.0, 1e-6])
    for _ in range(76):
        on, beside = (sgd_step(p, slope * p, {}, 0.1) for p in (on, beside))
    assert np.allclose(on, 0, atol=1e-6)
    assert beside[1] > 1 > beside[1] / 1.2
    print("Hand examples agree with the code.")


# --- the comparison -----------------------------------------------------------------

def make_problem(kind, seed):
    """Rows, targets and the exact answer. `kind` is round, stretched or tilted."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(ROWS, FEATURES))
    y = X @ rng.normal(size=FEATURES) + rng.normal(size=ROWS)
    turn = np.linalg.qr(rng.normal(size=(FEATURES, FEATURES)))[0]
    if kind != "round":
        X = X * np.logspace(-0.5, 0.5, FEATURES)    # curvatures about 0.1 to 10
    if kind == "tilted":
        X = X @ turn                                # the same valley, at an angle
    return X, y, np.linalg.lstsq(X, y)[0]


def extra_loss(X, w, exact):
    return 0.5 * np.mean((X @ (w - exact)) ** 2)


def run(step, problem, lr, seed):
    """log10 of the extra loss at the end, as a share of the extra loss at the start."""
    X, y, exact = problem
    rng = np.random.default_rng([seed, 1])          # same batches for every method
    w, state = np.zeros(FEATURES), {}
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(STEPS):
            rows = rng.integers(ROWS, size=BATCH)
            g = X[rows].T @ (X[rows] @ w - y[rows]) / BATCH
            w = step(w, g, state, lr * (1 - t / STEPS))
        share = extra_loss(X, w, exact) / extra_loss(X, np.zeros(FEATURES), exact)
    return min(np.log10(share), FAILED) if np.isfinite(share) else FAILED


def tune(step, problems):
    """The rate with the lowest median score on the tuning seeds."""
    scores = [np.median([run(step, problems[s], lr, s) for s in TUNE_SEEDS]) for lr in RATES]
    return RATES[int(np.argmin(scores))]


def lab():
    for kind in ("round", "stretched", "tilted"):
        problems = {s: make_problem(kind, s) for s in [*TUNE_SEEDS, *TEST_SEEDS]}
        print(f"\n{kind}")
        plain = None
        for name, step in METHODS.items():
            lr = tune(step, problems)
            scores = np.array([run(step, problems[s], lr, s) for s in TEST_SEEDS])
            edge = "  (edge of the list!)" if lr in (RATES[0], RATES[-1]) else ""
            print(f"  {name:9} rate {lr:.3g}{edge}  median score {np.median(scores):.2f}")
            if plain is None:
                plain = scores
                continue
            diff = scores - plain                   # below zero: better than SGD
            print(f"            against SGD: median {np.median(diff):+.2f}, "
                  f"from {diff.min():+.2f} to {diff.max():+.2f}, "
                  f"better on {np.sum(diff < 0)} of {len(diff)}")


if __name__ == "__main__":
    check()
    if sys.argv[1:] != ["check"]:
        lab()
