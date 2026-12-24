"""Not run yet: the experiment in this file has not been run, so lesson 4.18 states no results from it.

k-means, silhouette and stability from scratch, on data where we know the truth.

uv pip install numpy scikit-learn
python code/clustering_lab.py check          # the hand example, and our functions against scikit-learn
python code/clustering_lab.py                # the experiment
"""
import sys

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

SEED = 0
N = 600                                 # points in each made-up data set
STARTS = 10                             # k-means runs per fit; the lowest inertia is kept
PAIRS = 20                              # pairs of halves for the stability score


# ---------- 1. k-means ----------
def squared_distances(X, centres):
    """One row per point, one column per centre."""
    return ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)


def assign(X, centres):
    return squared_distances(X, centres).argmin(axis=1)


def spread_start(X, k, rng):
    """k-means++: a point far from every chosen centre is more likely to be the next centre."""
    centres = [X[rng.integers(len(X))]]
    while len(centres) < k:
        nearest = squared_distances(X, np.array(centres)).min(axis=1)
        centres.append(X[rng.choice(len(X), p=nearest / nearest.sum())])
    return np.array(centres)


def kmeans(X, centres, max_rounds=300):
    """Repeat 'assign, then move' until no centre moves. Returns centres, labels and inertia."""
    centres = np.array(centres, dtype=float)
    for _ in range(max_rounds):
        labels = assign(X, centres)
        moved = centres.copy()                          # a centre that lost all its points stays where it is
        for j in np.unique(labels):
            moved[j] = X[labels == j].mean(axis=0)
        if np.array_equal(moved, centres):
            break
        centres = moved
    distances = squared_distances(X, centres)
    return centres, distances.argmin(axis=1), float(distances.min(axis=1).sum())


def best_kmeans(X, k, rng, starts=STARTS):
    return min((kmeans(X, spread_start(X, k, rng)) for _ in range(starts)), key=lambda fit: fit[2])


# ---------- 2. Judging the groups ----------
def silhouettes(X, labels):
    """(b - a) / max(a, b) for each point. A point alone in its group gets 0. Needs two groups or more."""
    distance = np.sqrt(squared_distances(X, X))
    groups = np.unique(labels)
    size = np.array([(labels == g).sum() for g in groups])
    total = np.column_stack([distance[:, labels == g].sum(axis=1) for g in groups])
    own = np.searchsorted(groups, labels)
    rows = np.arange(len(X))
    a = total[rows, own] / np.maximum(size[own] - 1, 1)     # the point itself does not count
    others = total / size
    others[rows, own] = np.inf
    b = others.min(axis=1)
    return np.where(size[own] == 1, 0.0, (b - a) / np.maximum(a, b))


def stability(X, k, rng, pairs=PAIRS):
    """Fit on two halves that share no point, label every point with both, and compare the labels."""
    scores = []
    for _ in range(pairs):
        order = rng.permutation(len(X))
        first, second = order[:len(X) // 2], order[len(X) // 2:]
        one, two = best_kmeans(X[first], k, rng)[0], best_kmeans(X[second], k, rng)[0]
        scores.append(adjusted_rand_score(assign(X, one), assign(X, two)))
    return float(np.mean(scores))


def shuffle_columns(X, rng):
    """Each column keeps its own values, but the link between the columns is gone."""
    return np.column_stack([rng.permutation(column) for column in X.T])


# ---------- 3. Data with a known truth ----------
def make_worlds(rng):
    """Name -> (points, true group). In the noise world there are no groups, so the truth is None."""
    half = N // 2
    strip = np.repeat([0, 1], half)
    strips = np.column_stack([rng.uniform(0, 10, N), 2.0 * strip + rng.uniform(-0.25, 0.25, N)])
    turn = np.array([[np.cos(np.pi / 4), -np.sin(np.pi / 4)], [np.sin(np.pi / 4), np.cos(np.pi / 4)]])
    blob = np.repeat([0, 1, 2], N // 3)
    blobs = np.array([[0, 0], [6, 0], [3, 5]])[blob] + rng.normal(size=(N, 2))
    return {"blobs": (blobs, blob),
            "noise": (rng.uniform(0, 1, (N, 2)), None),
            "strips": (strips, strip),
            "tilted strips": (strips @ turn.T, strip)}


def standardise(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)


# ---------- 4. Check, then the experiment ----------
def check():
    line = np.array([1, 2, 3, 10, 11, 12], dtype=float)[:, None]
    centres, labels, inertia = kmeans(line, [[1], [2]])
    assert np.allclose(centres.ravel(), [2, 11]) and np.isclose(inertia, 4)
    assert np.isclose(silhouettes(line, labels)[2], 0.8125)
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(200, 2))
    start = spread_start(X, 3, rng)
    _, labels, inertia = kmeans(X, start)
    library = KMeans(n_clusters=3, init=start, n_init=1, tol=0).fit(X)
    assert np.isclose(inertia, library.inertia_)
    assert np.isclose(silhouettes(X, labels).mean(), silhouette_score(X, labels))
    print("our functions agree with the hand example and with scikit-learn")


def truth_score(truth, labels):
    return "no truth" if truth is None else f"{adjusted_rand_score(truth, labels):.2f}"


def experiment():
    rng = np.random.default_rng(SEED)
    for name, (raw, truth) in make_worlds(rng).items():
        for scale, X in {"raw": raw, "scaled": standardise(raw)}.items():
            print(f"\n{name}, {scale}")
            print("  k  inertia  silhouette  shuffled  stability  match with truth")
            shuffled = shuffle_columns(X, rng)
            for k in range(2, 7):
                _, labels, inertia = best_kmeans(X, k, rng)
                fake = best_kmeans(shuffled, k, rng)[1]
                print(f"  {k}  {inertia:7.1f}  {silhouettes(X, labels).mean():10.2f}"
                      f"  {silhouettes(shuffled, fake).mean():8.2f}  {stability(X, k, rng):9.2f}"
                      f"  {truth_score(truth, labels)}")
            one_column = (X[:, 0] > np.median(X[:, 0])).astype(int)
            print(f"  baseline, first column cut at its median: match {truth_score(truth, one_column)}")
        dense = DBSCAN(eps=0.7, min_samples=5).fit_predict(raw)
        if name != "noise":                             # 0.7 is a distance for the other three worlds
            print(f"  DBSCAN on raw data: {len(set(dense) - {-1})} groups, {np.mean(dense == -1):.0%} left out,"
                  f" match {truth_score(truth, dense)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    else:
        experiment()
