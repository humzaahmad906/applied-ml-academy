"""Lesson 2.22: entropy, cross-entropy and KL with correct zeros. Run once on a CPU without errors. The lesson quotes no results."""
import numpy as np
from scipy import stats
from scipy.special import logsumexp


# ---------- 1. The three quantities ----------
def as_distribution(p):
    p = np.asarray(p, dtype=float)
    if np.any(p < 0) or not np.isclose(p.sum(), 1.0):
        raise ValueError("probabilities must be at least 0 and add up to 1")
    return p


def cross_entropy(p, q, base=np.e):
    """Average surprise when outcomes follow p and we believed q."""
    p, q = as_distribution(p), as_distribution(q)
    if p.shape != q.shape:
        raise ValueError("p and q must list the same outcomes")
    happens = p > 0                       # an outcome that never happens costs nothing
    if np.any(q[happens] == 0):           # it happens, and we called it impossible
        return np.inf
    return -np.sum(p[happens] * np.log(q[happens])) / np.log(base)


def entropy(p, base=np.e):
    return cross_entropy(p, p, base)


def kl(p, q, base=np.e):
    return cross_entropy(p, q, base) - entropy(p, base)


def perplexity(chances):
    """chances: the probability the model gave to each token that really came next."""
    return np.exp(-np.mean(np.log(chances)))


# ---------- 2. Check the sums in the lesson ----------
def check_hand_sums():
    p, q = [1/2, 1/4, 1/8, 1/8], [1/8, 1/2, 1/4, 1/8]
    assert np.isclose(entropy(p, 2), 1.75)
    assert np.isclose(cross_entropy(p, q, 2), 2.375)
    assert np.isclose(kl(p, q, 2), 0.625)
    assert np.isclose(kl(q, p, 2), 0.5)

    a, b = [1/2, 1/2, 0], [1/2, 1/4, 1/4]
    assert np.isclose(kl(a, b, 2), 0.5)
    assert np.isinf(kl(b, a, 2))

    lengths = np.array([1, 2, 3, 3])
    text = "AABACDAB"
    assert sum(lengths["ABCD".index(c)] for c in text) == 14

    assert np.isclose(cross_entropy([0.7, 0.3], [0.7, 0.3]), 0.611, atol=5e-4)
    assert np.isclose(kl([0.7, 0.3], [0.5, 0.5]), 0.082, atol=5e-4)
    assert np.isclose(perplexity([1/2, 1/4, 1/8, 1/8]), 4.757, atol=5e-4)

    # SciPy uses natural logs unless told otherwise, and returns KL when given two inputs.
    assert np.isclose(stats.entropy(p, base=2), entropy(p, 2))
    assert np.isclose(stats.entropy(p, q, base=2), kl(p, q, 2))
    print("hand sums and scipy agree")


# ---------- 3. What one confident mistake costs ----------
def show_wrong_labels(wrong=0.02):
    print(f"\naverage loss in nats when {wrong:.0%} of the labels are wrong")
    truth = [1 - wrong, wrong]
    for claimed in (0.90, 0.98, 0.999, 0.999999):
        print(f"model claims {claimed}: {cross_entropy(truth, [claimed, 1 - claimed]):.4f}")
    print(f"floor (entropy):      {entropy(truth):.4f}")


# ---------- 4. Lab: one bell, two humps, two directions ----------
X = np.linspace(-25, 25, 5001)
STEP = X[1] - X[0]


def two_humps(distance, weight=0.6):
    """Log-density: a hump at -distance with the given weight, the rest at +distance."""
    parts = [np.log(weight) + stats.norm.logpdf(X, -distance, 1),
             np.log(1 - weight) + stats.norm.logpdf(X, distance, 1)]
    return logsumexp(parts, axis=0)


def density_kl(log_p, log_q):
    """KL(p || q) in nats, as a sum over thin slices of width STEP."""
    return np.sum(np.exp(log_p) * (log_p - log_q)) * STEP


def fit_bell(log_p, direction):
    """Try every bell on a grid. Return (kl, mean, spread) of the best one."""
    best = (np.inf, None, None)
    for mean in np.linspace(-5, 5, 101):
        for spread in np.linspace(0.5, 4, 71):
            log_q = stats.norm.logpdf(X, mean, spread)
            pair = (log_p, log_q) if direction == "p first" else (log_q, log_p)
            best = min(best, (density_kl(*pair), mean, spread))
    return best


def direction_lab():
    middle = np.abs(X) < 0.5
    print("\none bell fitted to two humps")
    for distance in (3, 2, 1):
        log_p = two_humps(distance)
        print(f"humps at -{distance} and +{distance}; "
              f"true chance of the middle: {np.exp(log_p[middle]).sum() * STEP:.4f}")
        for direction in ("p first", "q first"):
            value, mean, spread = fit_bell(log_p, direction)
            in_middle = np.exp(stats.norm.logpdf(X[middle], mean, spread)).sum() * STEP
            print(f"  {direction}: mean {mean:+.2f}  spread {spread:.2f}  "
                  f"KL {value:.3f}  chance of the middle {in_middle:.4f}")


def main():
    check_hand_sums()
    show_wrong_labels()
    direction_lab()


if __name__ == "__main__":
    main()
