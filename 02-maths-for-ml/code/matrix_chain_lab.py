"""Lesson 2.20, the chain rule with matrices. Run once on a CPU without errors.

Usage: python code/matrix_chain_lab.py
Needs only NumPy and gradients_lab.py from lesson 2.7.
"""
import numpy as np

from gradients_lab import numeric_gradient


def sigmoid(Z):
    return 1 / (1 + np.exp(-Z))


def linear(X, W, b):
    """X (n, d), W (k, d), b (k,). Returns (n, k), one row for each example."""
    return X @ W.T + b


def linear_backward(D, X, W):
    """D (n, k) is the gradient of the loss with respect to the layer's output."""
    return D.T @ X, D.sum(axis=0), D @ W       # for W (k, d), b (k,), X (n, d)


def loss(W, b, X, T):
    """Half the squared error of each row, averaged over the rows."""
    A = sigmoid(linear(X, W, b))
    return 0.5 * np.sum((A - T)**2) / len(X)


def gradients(W, b, X, T):
    A = sigmoid(linear(X, W, b))
    D_A = (A - T) / len(X)                     # squared error, with the 1/n of the mean
    D_Z = D_A * A * (1 - A)                    # through the sigmoid, entry by entry
    return linear_backward(D_Z, X, W)          # through the linear layer


def jacobian_for_weights(x, k):
    """The full table of dy_i / dW_ab for y = Wx, with W read row by row: (k, k * d)."""
    d = len(x)
    J = np.zeros((k, k * d))
    for i in range(k):
        J[i, i * d:(i + 1) * d] = x            # output i sees only row i of W
    return J


def check_hand_examples():
    # section 1: a square W, the right gradient and its transpose
    W, x, t = np.array([[2.0, 1], [0, 3]]), np.array([1.0, 2]), np.array([1.0, 7])
    delta = W @ x - t
    right = np.outer(delta, x)
    half_square = lambda M: 0.5 * np.sum((M @ x - t)**2)
    assert np.allclose(right, [[3, 6], [-1, -2]])
    assert np.isclose(half_square(W), 5)
    assert np.isclose(half_square(W - 0.1 * right), 1.25)
    assert np.isclose(half_square(W - 0.1 * right.T), 4.925)

    # section 5: one example
    W, x, t = np.array([[1.0, 0, 2], [0, 1, -1]]), np.array([1.0, 2, 1]), np.array([1.0, 2])
    delta = W @ x - t
    G = np.outer(delta, x)
    assert np.allclose(delta, [2, -1])
    assert np.allclose(G, [[2, 4, 2], [-1, -2, -1]])
    assert np.allclose(W.T @ delta, [2, -1, 5])
    assert np.allclose(numeric_gradient(lambda M: 0.5 * np.sum((M @ x - t)**2), W), G)
    assert np.allclose(jacobian_for_weights(x, 2).T @ delta, G.ravel())

    # section 6: through a sigmoid
    a = sigmoid(np.array([0, np.log(3)]))
    d_z = (a - np.array([0, 1])) * a * (1 - a)
    assert np.allclose(d_z, [0.125, -0.046875])

    # section 7: two examples at once
    X = np.array([[1.0, 2, 1], [0, 1, 1]])
    D = linear(X, W, np.zeros(2)) - np.array([[1.0, 2], [1, 1]])
    G_W, G_b, G_X = linear_backward(D, X, W)
    assert np.allclose(D, [[2, -1], [1, -1]])
    assert np.allclose(G_W, [[2, 5, 3], [-1, -3, -2]])
    assert np.allclose(G_b, [3, -2])
    assert np.allclose(G_X, [[2, -1, 5], [1, -1, 3]])
    assert np.allclose(np.einsum("nk,nd->kd", D, X), G_W)
    print("The hand examples agree with the code.")


def gap(a, b):
    return np.max(np.abs(a - b))


def check_layer(W, b, X, T):
    G_W, G_b, G_X = gradients(W, b, X, T)
    print("largest gap for W:", gap(G_W, numeric_gradient(lambda v: loss(v, b, X, T), W)))
    print("largest gap for b:", gap(G_b, numeric_gradient(lambda v: loss(W, v, X, T), b)))
    print("largest gap for X:", gap(G_X, numeric_gradient(lambda v: loss(W, b, v, T), X)))
    print("largest entry of the gradient for W:", np.max(np.abs(G_W)))


def wrong_gradients(W, b, X, T):
    """The right gradient for W, and three mistakes that are easy to make."""
    A = sigmoid(linear(X, W, b))
    n = len(X)
    right = gradients(W, b, X, T)[0]
    return {
        "right": right,
        "transposed": right.T,
        "sigmoid forgotten": ((A - T) / n).T @ X,
        "sum, not mean": right * n,
    }


def test_the_tests(d, k, n=50, step=0.01):
    print(f"\nW has shape ({k}, {d})")
    print("gradient            shape test  loss fell  largest gap")
    for seed in range(5):
        rng = np.random.default_rng(seed)
        X, T = rng.normal(size=(n, d)), rng.random(size=(n, k))
        W, b = rng.normal(size=(k, d)), rng.normal(size=k)
        measured = numeric_gradient(lambda v: loss(v, b, X, T), W)
        for name, G in wrong_gradients(W, b, X, T).items():
            if G.shape != W.shape:
                print(f"{name:18s}  {'fails':>10s}")
                continue
            fell = loss(W - step * G, b, X, T) < loss(W, b, X, T)
            print(f"{name:18s}  {'passes':>10s}  {str(fell):>9s}  {gap(G, measured):11.2e}")


def main():
    check_hand_examples()
    rng = np.random.default_rng(0)
    check_layer(rng.normal(size=(3, 5)), rng.normal(size=3),
                rng.normal(size=(8, 5)), rng.random(size=(8, 3)))
    test_the_tests(d=4, k=4)
    test_the_tests(d=5, k=4)


if __name__ == "__main__":
    main()
