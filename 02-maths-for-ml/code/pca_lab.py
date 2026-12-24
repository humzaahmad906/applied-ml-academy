"""PCA from scratch, checked and then tested on digits. Run once on a CPU without errors.

Lesson 2.26. Needs numpy and scikit-learn.
Usage: python code/pca_lab.py
"""
import numpy as np

SIZES = (2, 10, 20, 40)


def fit_pca(X, k):
    """X (n, d) -> mean (d,), directions (k, d), variances (k,), largest first."""
    mean = X.mean(axis=0)
    centred = X - mean
    C = centred.T @ centred / (len(X) - 1)
    values, vectors = np.linalg.eigh(C)          # smallest first, one direction per column
    best = np.argsort(values)[::-1][:k]
    return mean, vectors[:, best].T, values[best]


def scores(X, mean, V):
    """(n, d) -> (n, k): how far each centred row lies along each direction."""
    return (X - mean) @ V.T


def reconstruct(Z, mean, V):
    """(n, k) -> (n, d): go back to the original columns."""
    return mean + Z @ V


def keep_most_varied(train, X, k):
    """Baseline: keep k pixels, fill the others with their training mean."""
    chosen = np.argsort(train.var(axis=0))[::-1][:k]
    out = np.tile(train.mean(axis=0), (len(X), 1))
    out[:, chosen] = X[:, chosen]
    return out


def error_per_row(X, copy):
    """Mean squared error per pixel, one number for each image."""
    return np.mean((X - copy) ** 2, axis=1)


def bootstrap_mean(values, rounds=2000, seed=0):
    """95% range for a mean: draw the rows again, with repeats."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = [values[rng.integers(0, n, n)].mean() for _ in range(rounds)]
    return np.percentile(means, [2.5, 97.5])


def same_line(a, b):
    """Two unit vectors describe one line if they agree up to sign."""
    return np.isclose(abs(a @ b), 1.0)


def check_hand_example():
    X = np.array([[7, 4], [6, 5], [4, 1], [3, 2]], dtype=float)
    mean, V, variances = fit_pca(X, 2)
    centred = X - mean
    assert np.allclose(mean, [5, 3])
    assert np.allclose(centred.T @ centred, [[10, 8], [8, 10]])
    assert np.allclose(variances * 3, [18, 2])
    assert same_line(V[0], np.array([1, 1]) / np.sqrt(2))

    one = V[:1]
    assert np.isclose(abs(scores(X, mean, one)[0, 0]), 2.121, atol=1e-3)
    copy = reconstruct(scores(X, mean, one), mean, one)
    assert np.allclose(copy[0], [6.5, 4.5])
    assert np.isclose(np.sum((X - copy) ** 2), 2)

    # The same answer from the SVD of the centred table.
    _, s, Vt = np.linalg.svd(centred, full_matrices=False)
    assert np.allclose(s**2 / 3, variances)
    assert same_line(Vt[0], V[0])

    # Forgetting to centre gives another direction.
    _, _, Vt_raw = np.linalg.svd(X, full_matrices=False)
    assert np.isclose(Vt_raw[0, 1] / Vt_raw[0, 0], 0.635, atol=1e-3)

    # Units: the first column in tenths, so its numbers are ten times larger.
    _, V_units, var_units = fit_pca(X * [10, 1], 2)
    assert np.isclose(V_units[0, 1] / V_units[0, 0], 0.080, atol=1e-3)
    assert np.isclose(var_units[0] / var_units.sum(), 0.996, atol=1e-3)

    # Two stripes: the class sits entirely in the direction with little variance.
    stripes = np.array([[-6, 1], [0, 1], [6, 1], [-6, -1], [0, -1], [6, -1]], dtype=float)
    mean, V, variances = fit_pca(stripes, 2)
    assert np.isclose(variances[0] / variances.sum(), 0.96)
    first = scores(stripes, mean, V[:1])
    assert np.allclose(first[:3], first[3:])


def digits_experiment(seed=0, held_out=500):
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA

    X = load_digits().data
    order = np.random.default_rng(seed).permutation(len(X))
    test, train = X[order[:held_out]], X[order[held_out:]]

    nothing = error_per_row(test, np.tile(train.mean(axis=0), (len(test), 1))).mean()
    print(f"mean digit only: error {nothing:.3f}")

    for k in SIZES:
        mean, V, _ = fit_pca(train, k)
        pca = error_per_row(test, reconstruct(scores(test, mean, V), mean, V))
        pixels = error_per_row(test, keep_most_varied(train, test, k))
        low, high = bootstrap_mean(pixels - pca)

        library = PCA(n_components=k).fit(train)
        copy = library.inverse_transform(library.transform(test))
        assert np.allclose(error_per_row(test, copy), pca), "scikit-learn disagrees"

        seen = error_per_row(train, reconstruct(scores(train, mean, V), mean, V)).mean()
        print(
            f"k={k:2d}  PCA train {seen:.3f}  PCA held out {pca.mean():.3f}  "
            f"pixels held out {pixels.mean():.3f}  "
            f"pixels minus PCA {low:+.3f} to {high:+.3f}  "
            f"kept by PCA {1 - pca.mean() / nothing:.1%}"
        )


if __name__ == "__main__":
    check_hand_example()
    print("hand example agrees")
    digits_experiment()
