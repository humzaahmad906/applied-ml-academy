# Homework: Course 06, Linear Algebra for ML

One block per lesson. Read the lesson first, then do the task.

## 01. Vectors and Geometry

Lesson: [01-vectors.md](01-vectors.md)

By hand, with `a = [2, 1]` and `b = [-1, 3]`:

1. Compute `a + b` and `a - b`.
2. Compute `3 * a` and `-2 * b`.
3. Compute the linear combination `2 * a + 1 * b`.
4. Sketch `a`, `b`, and `a + b` as arrows on graph paper and confirm the tip-to-tail rule holds visually.
5. Bonus: what single scalar times `a` gives an arrow twice as long pointing the *opposite* direction?

## 02. Matrices and Operations

Lesson: [02-matrices.md](02-matrices.md)

Given `A = [[2, 0, 1], [3, 1, 4]]` (2×3) and `B = [[1, 5, 2], [0, 2, 6]]` (2×3):

1. State the shape of `A` and of `A` transposed.
2. Write out `A^T` fully.
3. Compute `A + B`.
4. Compute `2 * A`.
5. Try to compute `A + A^T`. What goes wrong, and why? What does that tell you about when addition is allowed?

## 03. Matrix Multiplication

Lesson: [03-matrix-multiplication.md](03-matrix-multiplication.md)

With `A = [[1, 2, 0], [0, 1, 3]]` (2×3) and `B = [[2, 1], [0, 1], [4, 0]]` (3×2):

1. Confirm the shapes are compatible for `A × B`, and predict the result's shape before computing.
2. Compute `A × B` by hand, showing each row-column dot product.
3. Is `B × A` a legal operation? If so, what shape would it be?
4. Compute `B × A` and confirm it differs from `A × B` — proof that order matters.
5. Roughly how many multiply-adds did `A × B` take? Use the `m × n × p` rule.

## 04. Norms and Distances

Lesson: [04-norms-and-distances.md](04-norms-and-distances.md)

With `a = [2, 3]` and `b = [5, 7]`, by hand:

1. Compute the L2 norm of `a`.
2. Compute the L1 norm of `a`.
3. Compute the difference `a - b`.
4. Compute both the L2 and L1 distance between `a` and `b`.
5. Confirm all four numbers using `np.linalg.norm`, remembering `ord=1` for L1.
6. Bonus: for what kind of vector do the L1 and L2 norms come out equal?

## 05. Dot Products and Projections

Lesson: [05-dot-products-and-projections.md](05-dot-products-and-projections.md)

With `a = [1, 2]` and `b = [3, 1]`, by hand where you can:

1. Compute `a · b`. Is it positive, zero, or negative — and what does that say about the angle?
2. Compute the L2 lengths of `a` and `b`.
3. Compute the cosine similarity between `a` and `b`.
4. Compute the projection length of `a` onto `b`.
5. Find any nonzero vector that is perpendicular to `a` (hint: aim for a dot product of zero).
6. Verify your answers with `np.dot` and `np.linalg.norm`.

## 06. Eigenvalues and SVD (Intuition)

Lesson: [06-eigen-and-svd.md](06-eigen-and-svd.md)

No heavy computation — this is about intuition:

1. In your own words, explain what makes a vector an *eigenvector* of a transformation.
2. A stretch triples everything horizontally and halves everything vertically. Name the two eigenvector directions and their eigenvalues.
3. Explain the "rotate, stretch, rotate" story of the SVD to a friend in two sentences.
4. If a 1000×1000 image matrix has only its top 20 singular values kept, what have you gained and what have you lost?
5. In code, run `np.linalg.svd` on `[[3, 0], [0, 2]]` and confirm the singular values match your intuition about the stretch.

## 06b. Rank, Orthogonality, and Outer Products

Lesson: [06b-rank-orthogonality-and-outer-products.md](06b-rank-orthogonality-and-outer-products.md)

1. In your own words, why do two arrows pointing the same direction span only a line, not a plane?
2. A 500×500 matrix has just 10 nonzero singular values. What is its rank, and roughly how many numbers do you need to store it as two skinny factors instead of all 250,000 entries?
3. Explain LoRA's bet in one sentence: why learn `B` and `A` instead of a full weight update `ΔW`?
4. Why can multiplying by an orthonormal matrix never make a vector longer or shorter? Connect this to why it helps signals survive many layers.
5. In code, take any nonzero column vector `u` and row vector `v`, form `np.outer(u, v)`, and confirm with `np.linalg.matrix_rank` that the result is rank 1 — then explain why it must be.

## 07. Linear Algebra in NumPy

Lesson: [07-linear-algebra-in-numpy.md](07-linear-algebra-in-numpy.md)

In a Python session:

1. Build `X` with shape `(3, 4)` and confirm `X.shape` and `X.T.shape`.
2. Build a compatible `W` so that `X @ W` is legal, and predict the output shape before running it.
3. Deliberately create a shape mismatch and read the error message NumPy gives you.
4. Take two rows of your output and compute their cosine similarity.
5. Run `np.linalg.svd` on any 3×3 matrix and confirm the singular values come out in descending order.
6. Prove to yourself that `A @ B` and `A * B` differ by printing both for a small pair of matrices.

## 07b. Tensors and Broadcasting

Lesson: [07b-tensors-and-broadcasting.md](07b-tensors-and-broadcasting.md)

In a Python session:

1. Build a `(32, 10)` array of ones and add a `(10,)` bias; confirm the result is `(32, 10)` and every row matches the bias.
2. Add a `(32, 1)` column to a `(1, 5)` row and predict the output shape before running it.
3. Deliberately add a `(4, 3)` array to a `(2,)` array and read the broadcast error message.
4. Make `X` of shape `(16, 2, 3)` and `W` of shape `(3, 4)`; predict the shape of `X @ W`, then verify.
5. Rewrite the batched dot `np.einsum('bi,bi->b', a, b)` as `(a * b).sum(axis=1)` and confirm the two give the same numbers.
6. Compute attention-style scores with `np.einsum('bik,bjk->bij', Q, K)` and check the output shape is `(batch, n_queries, n_keys)`.
