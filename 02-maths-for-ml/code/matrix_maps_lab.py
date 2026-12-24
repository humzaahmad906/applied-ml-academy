"""Lab for lesson 2.3, a matrix is a map. Run on 24 December 2026: all checks passed.

    python code/matrix_maps_lab.py

First it checks the sums worked by hand in the lesson. Then it asks whether a
stack of layers can do more than one layer, with and without a ReLU between.
"""
import numpy as np


def apply_by_columns(A, x):
    """A x as a mix of the columns of A."""
    result = np.zeros(A.shape[0])
    for j in range(A.shape[1]):
        result += x[j] * A[:, j]              # x[j] of column j
    return result


def apply_by_rows(A, x):
    """A x as one dot product per row of A."""
    return np.array([sum(A[i, k] * x[k] for k in range(A.shape[1]))
                     for i in range(A.shape[0])])


def matmul(A, B):
    """The matrix that does B first and then A."""
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"inner sizes differ: {A.shape} and {B.shape}")
    C = np.zeros((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            for k in range(A.shape[1]):
                C[i, j] += A[i, k] * B[k, j]
    return C


def det2(A):
    """Signed area of the unit square after a 2x2 map."""
    return A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]


def inverse2(A):
    """The 2x2 map that undoes A."""
    d = det2(A)
    if d == 0:
        raise ValueError("determinant 0: this map cannot be undone")
    return np.array([[A[1, 1], -A[0, 1]], [-A[1, 0], A[0, 0]]]) / d


def collapse(layers):
    """Merge a list of (W, b) layers, first layer first, into one (W, b)."""
    W, b = layers[0]
    for W_next, b_next in layers[1:]:
        W, b = matmul(W_next, W), apply_by_rows(W_next, b) + b_next
    return W, b


def forward(layers, x, relu):
    """Send one vector through the layers, with a ReLU between them if asked."""
    for i, (W, b) in enumerate(layers):
        x = W @ x + b
        if relu and i < len(layers) - 1:
            x = np.maximum(0, x)
    return x


def random_layers(sizes, rng):
    return [(rng.normal(size=(n_out, n_in)) / np.sqrt(n_in), rng.normal(size=n_out))
            for n_in, n_out in zip(sizes[:-1], sizes[1:])]


def midpoint_gaps(f, starts, ends):
    """For each pair: how far is f(middle) from the middle of the outputs?"""
    return np.array([np.abs(f((u + v) / 2) - (f(u) + f(v)) / 2).max()
                     for u, v in zip(starts, ends)])


def check_hand_sums():
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    x = np.array([1.0, 2.0])
    assert np.allclose(apply_by_columns(A, x), [4, 7])
    assert np.allclose(apply_by_rows(A, x), [4, 7])
    assert np.isclose(det2(A), 5)
    assert np.allclose(inverse2(A) @ np.array([4.0, 7.0]), x)

    # Two arrows that are not the axes: M U = V, so M = V U^-1.
    U = np.array([[1.0, 1.0], [1.0, -1.0]])
    V = np.array([[3.0, 1.0], [4.0, -2.0]])
    assert np.allclose(matmul(V, inverse2(U)), A)

    turn = np.array([[0.0, -1.0], [1.0, 0.0]])
    stretch = np.array([[2.0, 0.0], [0.0, 1.0]])
    assert np.allclose(matmul(stretch, turn), [[0, -2], [1, 0]])
    assert np.allclose(matmul(turn, stretch), [[0, -1], [2, 0]])
    assert np.isclose(det2(matmul(stretch, turn)), det2(stretch) * det2(turn))

    N = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert det2(N) == 0
    assert np.allclose(N @ [1, 0], N @ [3, -1])

    layers = [(np.array([[1.0, 1.0], [1.0, -1.0]]), np.array([1.0, 0.0])),
              (np.array([[2.0, 0.0], [1.0, 1.0]]), np.array([0.0, 3.0]))]
    W, b = collapse(layers)
    assert np.allclose(W, [[2, 2], [2, 0]]) and np.allclose(b, [2, 4])
    assert np.allclose(forward(layers, np.array([2.0, 1.0]), relu=False), [8, 8])

    # |x| from two ReLU units: no single layer can do this.
    bent = [(np.array([[1.0], [-1.0]]), np.zeros(2)), (np.array([[1.0, 1.0]]), np.zeros(1))]
    assert np.allclose([forward(bent, np.array([v]), relu=True)[0] for v in (-1.0, 0.0, 1.0)],
                       [1, 0, 1])


def check_against_numpy(rng):
    for m, n, p in [(2, 3, 4), (5, 1, 3), (4, 6, 2)]:
        A, B = rng.normal(size=(m, n)), rng.normal(size=(n, p))
        assert np.allclose(matmul(A, B), A @ B)
        assert np.allclose(apply_by_columns(A, B[:, 0]), A @ B[:, 0])


def depth_lab(rng):
    layers = random_layers([8, 8, 8, 8, 8, 3], rng)
    W, b = collapse(layers)
    X = rng.normal(size=(1000, 8))
    far = rng.normal(size=(1000, 8))
    near = X + 0.001 * rng.normal(size=(1000, 8))

    for relu in (False, True):
        def model(x):
            return forward(layers, x, relu)
        outputs = np.array([model(x) for x in X])
        merged = np.array([W @ x + b for x in X])
        far_gaps, near_gaps = midpoint_gaps(model, X, far), midpoint_gaps(model, X, near)
        print(f"\nReLU between the layers: {relu}")
        print(f"  largest output                      {np.abs(outputs).max():.3g}")
        print(f"  stack against merged layer, largest {np.abs(outputs - merged).max():.3g}")
        print(f"  midpoint gap, far pairs, largest    {far_gaps.max():.3g}")
        print(f"  share of far pairs with a gap       {np.mean(far_gaps > 1e-10):.3f}")
        print(f"  share of close pairs with a gap     {np.mean(near_gaps > 1e-10):.3f}")


if __name__ == "__main__":
    generator = np.random.default_rng(0)
    check_hand_sums()
    check_against_numpy(generator)
    print("All hand sums agree with the code, and the code agrees with NumPy.")
    depth_lab(generator)
