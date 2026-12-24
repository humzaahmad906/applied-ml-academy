"""Lesson 4.19. Four ways to score odd rows, and maps that show groups which may not exist.

What was tried: `check` ran without an error (hand sums, and our EM against scikit-learn 1.8). The two
experiments were only started at a very small size, to see that the code works. They have not been run in
full, so lesson 4.19 states no results from them.

uv pip install numpy scipy scikit-learn matplotlib
python code/anomaly_lab.py check      # the hand sums, and EM against scikit-learn
python code/anomaly_lab.py            # experiment 1: detectors on four kinds of odd rows
python code/anomaly_lab.py maps       # experiment 2: t-SNE on data with and without groups; pictures go to runs/
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import average_precision_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor

SEED = 0


# ---------- 1. Scores from distance. Every score in this file: higher means odder ----------
def largest_z(X):
    """The baseline: how many standard deviations is the most extreme column away from its mean?"""
    return np.abs((X - X.mean(axis=0)) / X.std(axis=0)).max(axis=1)


def neighbours(X, k):
    """Distance to the k-th nearest other row, and the positions of the k nearest."""
    distance = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(distance, np.inf)
    near = np.argsort(distance, axis=1)[:, :k]
    return distance[np.arange(len(X)), near[:, -1]], near


def distance_ratio(X, k):
    """My k-distance divided by the mean k-distance of my neighbours. The idea behind LOF, simplified."""
    own, near = neighbours(X, k)
    return own / own[near].mean(axis=1)


# ---------- 2. Gaussian mixture by EM ----------
def log_gauss(X, mean, cov):
    """Log density of each row, through the Cholesky factor of the covariance matrix."""
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (X - mean).T)
    return -0.5 * (z ** 2).sum(axis=0) - np.log(np.diag(L)).sum() - 0.5 * X.shape[1] * np.log(2 * np.pi)


def e_step(X, weights, means, covs):
    """Shares of each row in each group (rows add up to 1), and the log density of each row."""
    parts = np.column_stack([np.log(w) + log_gauss(X, m, c) for w, m, c in zip(weights, means, covs)])
    top = parts.max(axis=1, keepdims=True)
    log_density = top[:, 0] + np.log(np.exp(parts - top).sum(axis=1))
    return np.exp(parts - log_density[:, None]), log_density


def m_step(X, shares, floor=1e-6):
    """Weighted share, mean and covariance of each group. The floor stops a group from shrinking to a point."""
    size = shares.sum(axis=0)
    means = (shares.T @ X) / size[:, None]
    covs = [((shares[:, j, None] * (X - m)).T @ (X - m)) / size[j] + floor * np.eye(X.shape[1])
            for j, m in enumerate(means)]
    return size / len(X), means, covs


def em(X, weights, means, covs, rounds=100):
    history = []
    for _ in range(rounds):
        shares, log_density = e_step(X, weights, means, covs)
        history.append(log_density.sum())
        weights, means, covs = m_step(X, shares)
    return weights, means, covs, history


# ---------- 3. Isolation ----------
def average_path(n):
    """Mean number of cuts to isolate a row among n, if the cuts fall at random places in the order."""
    return 0.0 if n < 2 else 2 * (1 / np.arange(1, n)).sum() - 2 * (n - 1) / n


def cuts_to_isolate(X, row, rng):
    """Cut a random column at a random place, keep the side with our row, and count until it is alone."""
    cuts = 0
    while len(X) > 1:
        low, high = X.min(axis=0), X.max(axis=0)
        usable = np.flatnonzero(high > low)
        if len(usable) == 0:
            break
        column = rng.choice(usable)
        place = rng.uniform(low[column], high[column])
        X = X[(X[:, column] < place) == (row[column] < place)]
        cuts += 1
    return cuts


def isolation_score(mean_cuts, n):
    return 2 ** (-mean_cuts / average_path(n))


# ---------- 4. Testing with few labels ----------
def recall_range(found, unflagged, sample, hits):
    """Recall from a random sample of the unflagged rows, with the exact 95% range for the missed share."""
    low = 0.0 if hits == 0 else beta.ppf(0.025, hits, sample - hits + 1)
    high = beta.ppf(0.975, hits + 1, sample - hits)
    return tuple(found / (found + unflagged * share) for share in (hits / sample, high, low))


# ---------- 5. Check ----------
def check():
    line = np.array([0, 0.1, 0.2, 0.3, 1.0, 10, 12, 14, 16])[:, None]
    assert np.allclose(neighbours(line, 2)[0], [0.2, 0.1, 0.1, 0.2, 0.8, 4, 2, 2, 4])
    assert np.allclose(distance_ratio(line, 2)[[0, 4, 5, 6]], [2, 16 / 3, 2, 2 / 3])

    X = np.array([0, 2, 3, 5.0])[:, None]
    shares, before = e_step(X, [0.5, 0.5], np.array([[1.0], [4.0]]), [np.eye(1)] * 2)
    assert np.allclose(shares[:, 0], [0.9994, 0.8176, 0.1824, 0.0006], atol=1e-4)
    weights, means, covs = m_step(X, shares, floor=0)
    assert np.allclose(means.ravel(), [1.093, 3.907], atol=1e-3) and np.isclose(covs[0][0, 0], 1.269, atol=1e-3)
    after = e_step(X, weights, means, covs)[1]
    assert np.isclose(before.sum(), -8.04, atol=0.01) and np.isclose(after.sum(), -7.94, atol=0.01)

    rng = np.random.default_rng(SEED)
    X = np.vstack([rng.normal([0, 0], [1, 0.3], (150, 2)), rng.normal([3, 2], [0.5, 1], (100, 2))])
    start = [0.5, 0.5], np.array([[0.0, 1.0], [2.0, 1.0]]), [np.eye(2)] * 2
    weights, means, covs, history = em(X, *start, rounds=500)
    assert (np.diff(history) > -1e-6).all()               # no round makes the fit worse
    library = GaussianMixture(2, weights_init=start[0], means_init=start[1], precisions_init=start[2],
                              tol=1e-12, max_iter=2000).fit(X)
    assert np.allclose(means, library.means_, atol=1e-3)
    assert np.allclose(e_step(X, weights, means, covs)[1], library.score_samples(X), atol=1e-2)

    rows = np.array([1, 2, 3, 4, 20.0])[:, None]
    mean_cuts = np.mean([cuts_to_isolate(rows, rows[4], rng) for _ in range(20_000)])
    assert np.isclose(mean_cuts, 1.167, atol=0.02) and np.isclose(average_path(5), 2.567, atol=1e-3)
    assert np.isclose(isolation_score(1.167, 5), 0.73, atol=0.005)
    assert np.allclose(recall_range(30, 9900, 200, 2), [0.23, 0.08, 0.71], atol=0.005)
    print("the hand sums and EM agree with the lesson and with scikit-learn")


# ---------- 6. Experiment 1: which detector finds which kind? ----------
def normal_rows(n, rng):
    """A wide group whose two columns move together, and a small dense group."""
    wide = rng.multivariate_normal([0, 0], [[4, 3.6], [3.6, 4]], n // 2)
    dense = rng.normal([8, 0], 0.3, (n - n // 2, 2))
    return np.vstack([wide, dense])


def odd_rows(kind, n, rng):
    if kind == "far":                                     # anywhere in a box much larger than the data
        return rng.uniform(-20, 20, (n, 2))
    if kind == "local":                                   # just outside the dense group
        angle = rng.uniform(0, 2 * np.pi, n)
        return np.array([8, 0]) + 1.8 * np.column_stack([np.cos(angle), np.sin(angle)])
    if kind == "broken link":                             # ordinary values, but they do not go together
        side = rng.choice([-1, 1], n)
        return np.column_stack([2.2 * side, -2.2 * side]) + rng.normal(0, 0.3, (n, 2))
    return rng.normal([2, 9], 0.1, (n, 2))                # "clump": many copies of one fault


def mixture_score(X):
    """Number of groups by BIC, then minus the log density."""
    fits = [GaussianMixture(k, n_init=3, random_state=SEED).fit(X) for k in range(1, 6)]
    return -min(fits, key=lambda fit: fit.bic(X)).score_samples(X)


DETECTORS = {
    "largest z": largest_z,
    "k-distance": lambda X: neighbours(X, 10)[0],
    "LOF": lambda X: -LocalOutlierFactor(n_neighbors=20).fit(X).negative_outlier_factor_,
    "mixture": mixture_score,
    "isolation": lambda X: -IsolationForest(n_estimators=200, random_state=SEED).fit(X).score_samples(X),
}


def detector_lab(worlds=20, normal=600, odd=18):
    print(f"average precision, mean over {worlds} worlds; guessing gives about {odd / (normal + odd):.2f}")
    print("in brackets: the share of worlds where the detector beats 'largest z'")
    for useless in (0, 10):
        print(f"\nuseless columns added: {useless}")
        for kind in ("far", "local", "broken link", "clump"):
            scores = {name: [] for name in DETECTORS}
            for world in range(worlds):
                rng = np.random.default_rng(world)
                X = np.vstack([normal_rows(normal, rng), odd_rows(kind, odd, rng)])
                X = np.column_stack([X, rng.normal(0, 2, (len(X), useless))])
                X = (X - np.median(X, axis=0)) / (np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0))
                truth = np.repeat([0, 1], [normal, odd])
                for name, detector in DETECTORS.items():
                    scores[name].append(average_precision_score(truth, detector(X)))
            base = np.array(scores["largest z"])
            print(f"  {kind:12s}" + "  ".join(f"{name} {np.mean(s):.2f} ({np.mean(np.array(s) > base):.0%})"
                                              for name, s in scores.items()))


# ---------- 7. Experiment 2: what does a map add by itself? ----------
def map_lab(rows=600, columns=10, perplexities=(5, 30, 100)):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("The maps need matplotlib: uv pip install matplotlib")
    rng = np.random.default_rng(SEED)
    group = np.repeat([0, 1, 2], rows // 3)
    centres = np.zeros((3, columns))
    centres[1, 0], centres[2, 0] = 30, 130                # gaps of 30 and 100
    spread = np.array([1.0, 1.0, 5.0])[group]             # the third group is five times wider
    data = {"noise": rng.normal(size=(len(group), columns)),
            "three groups": centres[group] + spread[:, None] * rng.normal(size=(len(group), columns))}
    folder = Path("runs")
    folder.mkdir(exist_ok=True)
    for name, X in data.items():
        print(f"\n{name}: silhouette of 3 k-means groups in the data"
              f" {silhouette_score(X, KMeans(3, n_init=10, random_state=SEED).fit_predict(X)):.2f}")
        figure, axes = plt.subplots(1, len(perplexities), figsize=(5 * len(perplexities), 5))
        for axis, perplexity in zip(np.atleast_1d(axes), perplexities):
            Y = TSNE(perplexity=perplexity, random_state=SEED).fit_transform(X)
            inside = silhouette_score(Y, KMeans(3, n_init=10, random_state=SEED).fit_predict(Y))
            line = f"  perplexity {perplexity:3d}  silhouette in the map {inside:.2f}" \
                   f"  trustworthiness {trustworthiness(X, Y, n_neighbors=10):.2f}"
            if name == "three groups":
                middle = np.array([Y[group == g].mean(axis=0) for g in range(3)])
                width = [np.sqrt(((Y[group == g] - middle[g]) ** 2).sum(axis=1).mean()) for g in range(3)]
                line += f"  width of group 3 / group 1: {width[2] / width[0]:.1f} (truth 5)" \
                        f"  gap 2-3 / gap 1-2: " \
                        f"{np.linalg.norm(middle[2] - middle[1]) / np.linalg.norm(middle[1] - middle[0]):.1f} (truth 3.3)"
            print(line)
            axis.scatter(*Y.T, s=6, c="grey" if name == "noise" else group)
            axis.set_title(f"{name}, perplexity {perplexity}")
        figure.savefig(folder / f"map_{name.replace(' ', '_')}.png", dpi=120)
        plt.close(figure)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
    elif sys.argv[1:] == ["maps"]:
        map_lab()
    else:
        detector_lab()
