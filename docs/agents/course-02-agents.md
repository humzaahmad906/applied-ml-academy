# Course 2 build plan: Maths for ML

Read `docs/agents/writer-rules.md` first, then `07-llm-applications/04-keyword-search-bm25.md` and `05-embeddings.md` for depth and tone. Write only your lessons.

## 1. Goal and size

At the end the reader can look at a model, name the shape of every array in it, derive its loss and its gradient on paper, train it in NumPy, and say how sure they are that it beats another model. They have built three things from maths alone: an image compressor, a classifier with its own gradient checker, and a report that decides between two models.

The reader has school maths and basic Python.

27 lessons in 6 parts, 3 of them projects. Lessons live in `02-maths-for-ml/`, code in `02-maths-for-ml/code/`, figures in `02-maths-for-ml/images/`.

| Part | Lessons |
|---|---|
| A. Vectors and matrices | 2.1 to 2.6 |
| B. What a matrix really does | 2.7 to 2.10 (2.10 is project 1) |
| C. Slopes and learning | 2.11 to 2.16 |
| D. Chance | 2.17 to 2.20 |
| E. From data to a loss | 2.21 to 2.24 (2.24 is project 2) |
| F. How sure are you? | 2.25 to 2.27 (2.27 is the final project) |

**Dropped:** the NumPy tour (06/07) and broadcasting rules (course 1); backpropagation (07/06, course 5); limits as a lesson; A/B design, power, causality and feature selection (course 4); homework files (exercises go in the lessons).

### Rules special to this course

1. **No outputs.** No output blocks and no comments that state a result, such as `# 5.0`. Hand sums, explanations in words and exercise answers stay. Give `> Run it yourself: python <file>.py` and say how to read what appears.
2. Each script checks the hand example with `np.allclose` or `np.isclose` against the numbers in the text, so the reader sees agreement or an error. Library calls check the code written from scratch.
3. **Notation.** One example is a column vector $x$, and a layer is $y = Wx + b$ with $W$ of shape (outputs, inputs). A batch $X$ keeps one example per **row**, so $Y = XW^T + b$. Say which form you use. $\ln$ is the natural log and $\log_2$ gives bits. A gradient has the same shape as the thing it belongs to.
4. Start with a machine learning problem. Derive one step per line and say why it is allowed.
5. Use `np.random.default_rng(seed)`. Packages: NumPy everywhere; scikit-learn, Matplotlib and SciPy only where named below.
6. Numbers below were checked. Redo them anyway. Decimals are rounded.

## 2. Writers

All start together. Nobody waits.

| Writer | Lessons |
|---|---|
| A | 2.1, 2.2 |
| B | 2.3, 2.4 |
| C | 2.5, 2.6 |
| D | 2.7, 2.8 |
| E | 2.9, 2.10 |
| F | 2.11, 2.12 |
| G | 2.13, 2.14 |
| H | 2.15, 2.16 |
| I | 2.17, 2.18 |
| J | 2.19, 2.20 |
| K | 2.21, 2.22 |
| L | 2.23, 2.24 |
| M | 2.25, 2.26, 2.27 |

An imported file may not exist yet. Code against section 4; never copy or stub it.

## 3. Which lesson owns which idea

| Idea | Owner |
|---|---|
| Vectors, linear combinations, L1 and L2 norms, distance, feature scale | 2.1 |
| Dot product, angle, cosine, projection onto a line | 2.2 |
| Matrix as a map, columns as images of the axes, composition, determinant as area | 2.3 |
| Row and column conventions, batches, einsum, cost of a product | 2.4 |
| Independence, span, rank, null space, condition number of a system | 2.5 |
| Least squares as projection, normal equations | 2.6 |
| Eigenvalues, power iteration, repeated maps | 2.7 |
| Orthogonal matrices, SVD, best low-rank approximation | 2.8 |
| Covariance matrix of a table, PCA, explained variance | 2.9 |
| Limit, derivative, basic rules, finite differences | 2.11 |
| Chain rule for single numbers; exp, ln, sigmoid | 2.12 |
| Partial derivatives, gradient, direction of steepest climb | 2.13 |
| Chain rule with matrix shapes, gradient of a linear layer | 2.14 |
| Gradient descent, learning rate, curvature, convexity | 2.15 |
| Mini-batch noise, momentum, Adam, saddle points | 2.16 |
| Conditional probability, independence, Bayes | 2.17 |
| Random variables, common distributions, density, sampling from them | 2.18 |
| Expectation, variance, covariance and correlation of two variables | 2.19 |
| Standard error, law of large numbers, central limit theorem | 2.20 |
| Likelihood, maximum likelihood, squared error from Gaussian noise | 2.21 |
| Surprise, entropy, cross-entropy, KL | 2.22 |
| Softmax, temperature, stable log-sum-exp, the gradient $p - y$ | 2.23 |
| Intervals, coverage, Wilson derived, bootstrap | 2.25 |
| p-values, permutation and sign-flip tests, many comparisons | 2.26 |

**Owned elsewhere. One line and a pointer:** NumPy basics and broadcasting (course 1). Linear and logistic regression as models, regularisation, splits, metrics, calibration, clustering, A/B tests, power, causality (course 4). Backpropagation, activations, initialisation, training loops, PyTorch losses (course 5). Attention (course 6). Building test sets, kappa, McNemar's test and judges (7.3); LoRA (7.14); embeddings (7.5). Course 7 uses the Wilson range and the bootstrap. This course explains where they come from.

## 4. Shared code

Only these functions are imported by another lesson. Keep names and shapes exactly. Importing must not run anything.

**`code/svd_lab.py`** (D), used by 2.10
- `truncate(A, k) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: `A` is (m, n); returns `U` (m, k), `s` (k,), `Vt` (k, n), largest first. Uses `np.linalg.svd(A, full_matrices=False)`.
- `rebuild(U, s, Vt) -> np.ndarray`: the (m, n) matrix those parts describe.
- `A2 = rebuild(*truncate(A, 20))`

**`code/gradients_lab.py`** (G), used by 2.14 and 2.24
- `numeric_gradient(f, w, h=1e-5) -> np.ndarray`: `f` takes an array shaped like `w` and returns one number. Central differences, one entry at a time. Same shape as `w`, float64, and `w` is left unchanged.
- `g = numeric_gradient(lambda w: np.sum(w**2), w)`

**`code/softmax_lab.py`** (L), used by 2.24
- `softmax(Z) -> np.ndarray`: `Z` (n, K) scores; returns (n, K), each row adds to 1. Subtracts the row maximum first.
- `cross_entropy(Z, y) -> float`: scores and integer labels `y` (n,); mean loss in nats, computed with log-sum-exp.
- `score_gradient(Z, y) -> np.ndarray`: gradient of that **mean** loss with respect to `Z`, shape (n, K), already divided by n.
- `loss = cross_entropy(X @ W.T + b, y)`

**`code/classifier_project.py`** (L), used by 2.27
- `fit(X, y, classes, lr=0.5, steps=500, l2=1e-3) -> tuple[np.ndarray, np.ndarray]`: full-batch gradient descent from zeros. `X` (n, d) already scaled. Returns `W` (classes, d) and `b` (classes,). The penalty is `0.5 * l2 * np.sum(W**2)`, not applied to `b`.
- `predict(X, W, b) -> np.ndarray`: integer labels (n,).
- `W, b = fit(X_train, y_train, 10)`

**`code/intervals_lab.py`** (M), used by 2.27
- `wilson(good, n, z=1.96) -> tuple[float, float]`
- `bootstrap(values, statistic=np.mean, rounds=10_000, seed=0) -> tuple[float, float]`: 95% percentile range; resamples rows of `values`.
- `low, high = bootstrap(correct_b - correct_a)`

**`code/tests_lab.py`** (M), used by 2.27
- `sign_flip_test(diff, rounds=10_000, seed=0) -> float`: two-sided p-value for paired differences. Exact when `len(diff) <= 15`; otherwise random flips with `(count + 1) / (rounds + 1)`.
- `p = sign_flip_test(correct_b - correct_a)`

## 5. The lessons

Every script also codes the hand example and checks it. "Code" lists only what goes beyond that. Each "done when" is what the last exercise should test.

### Part A. Vectors and matrices

**2.1 Turning things into vectors** · `01-vectors.md`, `code/vectors_lab.py` · 06/01, 06/04
- Open: find the flat most like [70 m², 3 rooms]. A=[74,3], B=[71,1]. Raw distance picks B (√5=2.236 against 4), because square metres shout louder than rooms.
- Cover: point and arrow, linear combinations, L2 from Pythagoras, L1, distance, triangle inequality.
- By hand: divide area by 20: A is 0.2 away, B 2.0006. Mix [2,1] and [1,3] to get [4,7]: 1 and 2.
- Code: nearest neighbour with loops, then NumPy. Lab: rescale one column, see which neighbours change.
- Breaks: one odd feature controls L2; ID numbers used as quantities.
- Done when: the reader can say why units change the "nearest" answer.

**2.2 Dot products, angles and projection** · `02-dot-products.md`, `code/dot_products_lab.py` · 06/05
- Open: word counts. Query [2,1,0], long text on the same topic [6,3,0], other topic [2,0,2]. Distance picks the wrong one (4.472 against 2.236).
- Cover: derive $a\cdot b=|a||b|\cos\theta$ from the law of cosines; cosine; derive projection by asking for a perpendicular leftover; on unit vectors $|a-b|^2=2-2\cos\theta$.
- By hand: cosines 1 and 0.632. Project [3,4] on [2,1]: [4,2], leftover [-1,2], dot product 0.
- Code: cosine search with a zero-vector guard.
- Breaks: cosine drops length when length matters (money spent); cosine 0 is not "unrelated in meaning".
- Done when: the reader derives projection without the formula.

**2.3 A matrix is a map** · `03-matrices-as-maps.md`, `code/matrix_maps_lab.py` · 06/02, 06/03, 06/06
- Open: two stacked linear layers turn out to be one layer.
- Cover: linear means it keeps sums and scaling; columns are where the axes land; derive the row-times-column rule from doing one map after another; order; 2×2 determinant as signed area; bias as a shift.
- By hand: A=[[2,1],[1,3]], x=[1,2] gives [4,7] by columns and by rows; determinant 5. Turn R=[[0,-1],[1,0]], stretch S=[[2,0],[0,1]]: SR=[[0,-2],[1,0]], RS=[[0,-1],[2,0]].
- Code: matmul with three loops against `@`. Figure: a grid before and after a map.
- Breaks: determinant 0 cannot be undone. A nonlinear step stops the collapse (course 5).
- Done when: the reader writes a matrix from where two arrows land.

**2.4 Batches, shapes and einsum** · `04-batches-and-einsum.md`, `code/batches_lab.py` · 06/03, 06/07b
- Open: a square W and a forgotten transpose: no error, wrong answer. X=[[1,2],[0,1],[3,1]], W=[[2,1],[0,3]]. Row one should be [4,6]; `X @ W` gives [2,7].
- Cover: derive $Y=XW^T$; batched matmul on the last two axes; einsum as "name the axes, sum the missing ones"; `'nd,kd->nk'`; cost.
- By hand: $XW^T$=[[4,6],[1,3],[7,3]]. For 1000×1000 matrices (AB)x needs 1,001,000,000 multiplications, A(Bx) 2,000,000.
- Code: a two-input `einsum` with loops, checked against `np.einsum`.
- Breaks: square shapes hide bugs; (n,) minus (n,1) gives (n,n).
- Done when: the reader turns a sentence into an einsum string.

**2.5 Rank: how much a matrix really says** · `05-rank.md`, `code/rank_lab.py` · 06/06b
- Open: two models, different weights, same predictions: one feature is the sum of two others.
- Cover: independence, span, elimination, rank, null space, A=CR and why row rank equals column rank, none/one/many solutions, storage r(m+n), condition number.
- By hand: [[1,2,3],[2,4,6],[1,0,1]] = [[1,2],[2,4],[1,0]] [[1,0,1],[0,1,1]], rank 2, null direction [1,1,-1]. Nearly dependent: [[1,1],[1,1.001]] with b=[2,2.001] gives [1,1], b=[2,2.002] gives [0,2]; condition number about 4002.
- Code: elimination with row swaps and a tolerance, against `matrix_rank`.
- Breaks: rank on a computer needs a tolerance; [1,0], [0,1], [1,1] point three ways and are still dependent.
- Done when: the reader finds weight changes no data can detect.

**2.6 Least squares: the best wrong answer** · `06-least-squares.md`, `code/least_squares_lab.py` · 06/05, new
- Open: no line passes through (0,1), (1,2), (2,4). Dropping a point gives a different line each time.
- Cover: predictions live in the span of the columns; the leftover is perpendicular to each; so $X^TXw=X^Ty$; unique if columns are independent.
- By hand: $X^TX$=[[3,3],[3,5]], $X^Ty$=[7,10], w=[5/6,3/2], leftover [1/6,-1/3,1/6], sum of squares 1/6.
- Lab: polynomials of rising power; normal equations against `lstsq`. The condition number of $X^TX$ is the square of X's. Explain why libraries use QR or SVD.
- Breaks: an outlier; dependent columns; a good fit on seen points (course 4).
- Done when: the reader gets the equations from "perpendicular".

### Part B. What a matrix really does

**2.7 Eigenvalues: what happens if you repeat it** · `07-eigenvalues.md`, `code/eigen_lab.py` · 06/06
- Open: a signal passes the same map 50 times. 0.9⁵⁰=0.00515, 1.1⁵⁰=117.39. What are those factors for a matrix?
- Cover: $Av=\lambda v$; why $\det(A-\lambda I)=0$; perpendicular eigenvectors for symmetric matrices, proved for different eigenvalues; power iteration.
- By hand: [[2,1],[1,2]] has 3 along [1,1], 1 along [1,-1]. From [1,0]: [2,1], [5,4], [14,13]. Exercise: columns [0.9,0.1], [0.5,0.5] have eigenvalues 1 and 0.4 and settle at [5/6,1/6].
- Code: power iteration with a stop rule; remove the first direction to get the second; check with `eigh`.
- Breaks: ties; a start perpendicular to the answer; rotations have no real eigenvector; [[1,1],[0,1]] has one direction.
- Done when: the reader predicts growth or decay.

**2.8 SVD from scratch** · `08-svd.md`, `code/svd_lab.py` · 06/06, 06/06b
- Open: make the best small copy of a ratings table. Keeping a few columns loses the rest, and a table that is not square has no eigenvectors.
- Cover: orthogonal matrices keep length (proof); V from $A^TA$, $u_i=Av_i/\sigma_i$; sum of rank-1 pieces; Eckart-Young stated with a source; error is the sum of dropped σ².
- By hand: A=[[3,0],[4,5]], $A^TA$=[[25,20],[20,25]], eigenvalues 45 and 5, $v_1$=[1,1]/√2, $u_1$=[1,3]/√10, rank-1 copy [[1.5,1.5],[4.5,4.5]], squared error 5, 90% of squared size kept.
- Code: `svd_from_eigh(A)`, then section 4. Lab: planted rank 2 plus noise.
- Breaks: signs are not unique; missing ratings are not zeros; $A^TA$ loses small values.
- Done when: the reader rebuilds A from its pieces on paper.

**2.9 PCA: directions that matter** · `09-pca.md`, `code/pca_lab.py` · 06/06, new
- Open: 64 pixel columns, a flat screen. Two pixels say almost nothing.
- Cover: centring; covariance matrix; maximise $v^TCv$ for unit v using the eigenvector basis; λ=σ²/(n-1); explained variance; reconstruction.
- By hand: (7,4), (6,5), (4,1), (3,2), mean (5,3). Centred $X^TX$=[[10,8],[8,10]], values 18 and 2, 90% along [1,1]/√2; (2,1) scores 2.121. Without centring the first direction is about [1,0.635], near the mean, not the spread.
- Lab: digits, fitted on training rows only. Held-out reconstruction for k=2, 10, 20, 40 against keeping the k most varied pixels. Real tool: scikit-learn `PCA`.
- Breaks: units; most variance is not most useful (two long parallel stripes).
- Done when: the reader explains what centring and scaling each change.

**2.10 Project 1: an image compressor** · `10-project-image-compression.md`, `code/image_compression_project.py` · 06/06, new
- Task: compress scikit-learn's `china.jpg` (427×640×3, bytes) with one SVD per colour, choosing k from a target quality (PSNR, defined here).
- By hand: a channel is 273,280 numbers; rank k needs 1068k. k=20 is 7.8% by count, but 31.3% by bytes, since float32 takes 4. Break-even k is 255 by count, 63 by bytes. Squared error 100 gives 28.13 dB.
- Milestones: grey, colour, choose k from dropped σ², clip, save, report.
- Baselines at **equal bytes**: shrink and enlarge, and JPEG with Pillow. Say why people use JPEG: SVD misses local blocks.
- Test on `flower.jpg`, unused until then. Extension: SVD on 8×8 blocks.
- Breaks: a diagonal line has full rank; noise does not compress. Include a blank report form and marking list. Imports 2.8.

### Part C. Slopes and learning

**2.11 Derivatives** · `11-derivatives.md`, `code/derivatives_lab.py` · 07/01, 07/02
- Open: one weight, one example (x=2, y=6), prediction wx. Random guesses do not say which way to go.
- Cover: slope of a chord, limit, x² and x³ derived, sum and product rules, zero slope as bottom, top or neither.
- By hand: L=(2w-6)²=4w²-24w+36, slope 8w-24: -16 at w=1, 0 at w=3. x³ at 2 with h=0.1: forward 12.61, central 12.01, true 12, errors 6h+h² and h².
- Lab: h from 1e-1 to 1e-15. Read the error falling, then rising, and explain rounding.
- Breaks: |x| at 0; h too small.
- Done when: the reader can choose h and defend it.

**2.12 The chain rule, exp, log and sigmoid** · `12-chain-rule-exp-log.md`, `code/exp_log_lab.py` · 07/03, 07/06b
- Open: a yes/no model that is very wrong and hardly learns. Label 1, score -8: with sigmoid and squared error the slope is -0.00067; with $-\ln\sigma(z)$ it is -0.99966.
- Cover: chain rule from small changes; e from $(a^h-1)/h$ (h=0.001: 0.6934 for 2, 1.0992 for 3, 1.0005 for e); ln as the inverse; sigmoid slope derived; $\frac{d}{dz}[-\ln\sigma]=\sigma-1$.
- By hand: z=-2: σ=0.1192, log loss 2.1269, slope -0.8808 against -0.1850. Ten sigmoid slopes at best: 0.25¹⁰, under one in a million.
- Code: a stable `log_sigmoid`; difference checks written in this file.
- Breaks: `log(0)`, `exp(1000)`. Simplify before coding.
- Done when: the reader derives the sigmoid slope without notes.

**2.13 Gradients: slopes in many directions** · `13-gradients.md`, `code/gradients_lab.py` · 07/04
- Open: tuning weights one at a time zigzags with two and is hopeless with a million.
- Cover: partials, gradient, slope along unit u is $\nabla f\cdot u$, steepest by the cosine rule, contours; derive $\frac{2}{n}X^T(Xw-y)$ entry by entry.
- By hand: 3x²+xy at (1,2): [8,1], length 8.062; along [0.6,0.8] 5.6. X=[[1,2],[3,1]], y=[5,5], w=[1,1]: loss 2.5, gradient [-5,-5]; a step of 0.1 gives w=[1.5,1.5], loss 0.625. Exact answer [1,2].
- Breaks: steepest is only local; numeric gradients cost two loss calls per weight.
- Done when: the reader says what each entry means in words.

**2.14 The chain rule with matrices** · `14-matrix-chain-rule.md`, `code/matrix_chain_lab.py` · 07/06b
- Open: a gradient of the right shape and the wrong values.
- Cover: the Jacobian and why nobody builds it for a layer; derive $\partial L/\partial W=\delta x^T$, $\partial L/\partial x=W^T\delta$; elementwise functions; batches with Δ (n,k): $G_W=\Delta^TX$, $G_b$ the column sum, $G_X=\Delta W$.
- By hand: W=[[1,0,2],[0,1,-1]], x=[1,2,1], target [1,2], L=½|y-t|²: y=[3,1], δ=[2,-1], $G_W$=[[2,4,2],[-1,-2,-1]], $G_x$=[2,-1,5].
- Code: linear, sigmoid and squared error, forward and backward, checked with `numeric_gradient`.
- Breaks: matching shapes prove nothing for square W; sum against mean.
- Done when: the reader derives a layer's gradients. Stop there: course 5 owns backpropagation.

**2.15 Gradient descent and the learning rate** · `15-gradient-descent.md`, `code/gradient_descent_lab.py` · 07/05
- Open: one rate works for one weight and explodes for another.
- Cover: on ½λx² a step multiplies x by (1-ηλ), so 0<η<2/λ; curvature, Hessian for two weights, best rate 2/(λmin+λmax), factor (κ-1)/(κ+1); convexity; feature scaling as the cure.
- By hand: (x-4)² from 0, η=0.1: 0.8, 1.44, 1.952, and 3.995 after 30 steps. η=1.1 multiplies the error by -1.2. Curvatures 1 and 10: η=2/11, factor 9/11, 35 steps to cut the error 1000 times; 1 and 100: 346.
- Lab: rates under, at and over 2/λmax; scaled and unscaled data; compare with the exact answer.
- Breaks: local bottoms; networks have no single fixed curvature.
- Done when: the reader predicts divergence before running.

**2.16 Better steps: noise, momentum and Adam** · `16-momentum-and-adam.md`, `code/optimisers_lab.py` · 07/05, new
- Open: the narrow valley, with data too large to read every step.
- Cover: mini-batch gradients are right on average, noise falls as 1/√batch; momentum; Adam with bias correction derived; decay; saddles.
- By hand: Adam (0.9, 0.999, no epsilon), gradients 4 then 2: step one is η; then m=0.56, v=0.019984, corrected 2.9474 and 9.9970, step 0.932η. x²-y² from (1,0) stops at the saddle.
- Lab: each method gets the same grid of rates and the same number of gradient calls; tune on some seeds, compare on others. Say how to read "plain SGD is as good".
- Breaks: Adam hides badly scaled gradients; uneven tuning.
- Done when: the reader explains each term of Adam.

### Part D. Chance

**2.17 Conditional probability and Bayes** · `17-probability-and-bayes.md`, `code/bayes_lab.py` · 08/01, 08/04
- Open: an alarm catches 90% of fraud and flags 5% of good payments; 1% are fraud. It rings. A tempting guess is 90%.
- Cover: conditioning as throwing rows away, independence, total probability, Bayes from counting, odds form.
- By hand: of 10,000, 90 frauds and 495 good ones ring: 15.4%. Odds 1/99×18. A second independent alarm: 324/99, 76.6%.
- Code: simulation; a small naive Bayes spam scorer in log odds.
- Breaks: the same alarm twice is not new evidence, which is naive Bayes with repeated words; a changed base rate.
- Done when: the reader solves it by table and by odds.

**2.18 Random variables and distributions** · `18-distributions.md`, `code/distributions_lab.py` · 08/02
- Open: a service built for its average of 2 requests a second is overloaded 32.3% of the time under a Poisson model.
- Cover: mass, density, cumulative curve; Bernoulli, categorical, binomial derived, Poisson, uniform, normal; choosing by how data arise; sampling by inverting the cumulative curve.
- By hand: Binomial(10,0.3) P(3)=0.2668. Poisson(2): P(0)=0.1353, P(>5)=0.0166. Uniform on [0,0.5] has density 2.
- Code: formulas against `scipy.stats`; a categorical sampler, the step that picks a model's next token.
- Breaks: bursts; a normal model for data that cannot be negative.
- Done when: the reader picks a distribution and defends it.

**2.19 Expectation, variance and covariance** · `19-expectation-and-variance.md`, `code/variance_lab.py` · 08/03, 08/03b
- Open: averaging two models sometimes helps a lot, sometimes not at all.
- Cover: expectation adds up even for dependent variables; E[X²]-E[X]²; variance of a sum derived; correlation as a cosine; squared error = variance + bias²; n-1.
- By hand: two errors of variance 4: the average has 2, 3 or 4 at correlation 0, 0.5, 1. x=1,2,3,4, y=2,4,5,9: covariance 2.75 (over n), correlation 0.965. All pairs from {0,2}: dividing by n averages 0.5, by n-1 gives 1, the truth.
- Breaks: y=x² has zero correlation on symmetric x; standard deviation is not average distance (die: 1.708 against 1.5).
- Done when: the reader predicts when averaging helps.

**2.20 Samples and the central limit theorem** · `20-sampling-and-clt.md`, `code/sampling_lab.py` · 08/05
- Open: 80% on 100 examples. What would another 100 say?
- Cover: σ/√n derived; law of large numbers through Chebyshev; the theorem with its conditions (independent, same distribution, finite variance).
- By hand: at 80%, 4 points for n=100, 2 for 400, 0.4 for 10,000. p=0.01, n=30: no event 74.0% of the time, so "30 is enough" fails. Groups of 10 with correlation 0.5: variance times 5.5, so 1000 rows act like about 182.
- Lab: sample means from flat, skewed, rare and Cauchy populations.
- Breaks: Cauchy means never settle; ten photos of one person are not ten people.
- Done when: the reader finds the real sample size.

### Part E. From data to a loss

**2.21 Maximum likelihood** · `21-maximum-likelihood.md`, `code/likelihood_lab.py` · 08/06
- Open: for 1, 2, 9 squared error answers 4 and absolute error 2. Who is right?
- Cover: likelihood as a function of the parameter; logs (0.5¹¹⁰⁰ is 0 in float64); Gaussian, Laplace and Bernoulli noise give squared, absolute and log loss; a prior as extra counts.
- By hand: 7 of 10: derive 0.7; log-likelihood -6.109 there, -6.931 at 0.5.
- Code: grid, exact answer, then gradient ascent on the score.
- Breaks: 3 of 3 gives p=1, one extra pass and fail gives 4/5; the variance estimate divides by n and is low on average.
- Done when: the reader goes from a noise story to a loss.

**2.22 Entropy, cross-entropy and KL** · `22-entropy-and-cross-entropy.md`, `code/entropy_lab.py` · 08/06b
- Open: two classifiers with equal accuracy give the right class 0.51 and 0.99.
- Cover: surprise from "independent surprises add"; entropy; code lengths; cross-entropy; KL≥0 from ln x≤x-1; one-hot labels; link to likelihood; perplexity.
- By hand (bits): p=[1/2,1/4,1/8,1/8], q=[1/8,1/2,1/4,1/8]: H(p)=1.75, H(p,q)=2.375, KL 0.625, reversed 0.5. p=[1/2,1/2,0], q=[1/2,1/4,1/4]: 0.5 one way, infinite the other.
- Code: correct zeros. Lab: fit one bell curve to two humps with each direction of KL.
- Breaks: one confident zero; wrong labels; bits against nats.
- Done when: the reader says what the 0.625 bits pay for.

**2.23 Softmax and its gradient** · `23-softmax.md`, `code/softmax_lab.py` · 08/06b, 07/06b
- Open: dividing scores by their sum fails for negatives, and plain softmax breaks at 1000.
- Cover: why exp; two classes give the sigmoid; adding a constant changes nothing; Jacobian $p_i(\delta_{ij}-p_j)$; derive $p-y$; log-sum-exp; temperature.
- By hand: [2,1,0] gives [0.665,0.245,0.090]. Middle class right: loss 1.408, gradient [0.665,-0.755,0.090]. Temperature 2: [0.506,0.307,0.186].
- Code: section 4, checked against `scipy.special.log_softmax`.
- Breaks: softmax twice; a bounded gradient here does not stop it vanishing deeper; probabilities may be badly calibrated (course 4).
- Done when: the reader gets $p-y$ on a blank page.

**2.24 Project 2: a classifier and its gradient checker** · `24-project-classifier.md`, `code/classifier_project.py` · 07/04, 07/06b, new
- Task: digits with softmax regression in NumPy, after building a tool that catches wrong gradients.
- By hand: no bias, x=[1,2] label 1, [2,-1] label 0, w=0: loss 0.693, gradient [0.25,-0.75]; η=1 gives w=[-0.25,0.75], loss 0.252. Digits: 650 parameters, starting loss ln 10=2.303, a free check.
- Checker: `check(f, grad, w)`, error |a-b|/max(1,|a|,|b|). Plant four bugs: missing 1/n, wrong sign, forgotten penalty, transposed gradient on square W. Which would a shape test catch?
- Train: divide by 16; 60/20/20 stratified; choose rate and penalty on validation; test once.
- Baselines: most common class, nearest class average, scikit-learn `LogisticRegression` with the same penalty.
- Breaks: separable data without a penalty; writers on both sides (section 7). Course 4 owns the model.

### Part F. How sure are you?

**2.25 Confidence intervals and the bootstrap** · `25-confidence-intervals.md`, `code/intervals_lab.py` · 08/03b
- Open: 50 of 50 correct, and the usual formula says 100% plus or minus 0.
- Cover: what 95% promises; normal range; Wilson derived by solving $(\hat p-p)^2=z^2p(1-p)/n$; t for small samples; bootstrap and its independence assumption; paired differences.
- By hand: 45 of 50: 81.7% to 98.3%, Wilson 78.6% to 95.7%. 50 of 50: 92.9% to 100%. True rate 0.95, n=20: 35.8% of the time all pass (0.95²⁰) and the simple range misses. 2, 4, 4, 5, 10: 5±3.72 (t=2.776).
- Code: exact coverage of both formulas by adding binomial probabilities.
- Breaks: 5 points; repeated rows of one person; the maximum.
- Done when: the reader says what the range does not mean.

**2.26 Is it luck? Permutation tests** · `26-permutation-tests.md`, `code/tests_lab.py` · 08/07
- Open: a new model wins on 4 of 5 groups of test data.
- Cover: the null as "labels could be swapped"; p-value by listing swaps; independent against paired; what p is not; error types; Bonferroni; always give size and range.
- By hand: 1,2,3 against 4,5,6: 2 of 20 splits, p=0.1. Gains 2, 1, 3, -1, 2: 6 of 32 patterns, p=0.1875. Five pairs never go below 0.0625. Twenty independent useless ideas give a p<0.05 with chance 64.2%.
- Code: section 4 and a two-group test, against `scipy.stats.permutation_test`.
- Breaks: rows that cannot be swapped; peeking; "not significant" read as "the same". Power: course 4. McNemar: 7.3.
- Done when: the reader runs a test with a pencil.

**2.27 Final project: which model do we ship?** · `27-final-project.md`, `code/final_project.py` · whole course
- Task: on digits, compare A, softmax regression on 64 pixels, with B, the same on 20 PCA scores. B trains only 210 numbers. Is it really smaller? No: by 2.3, PCA then a linear layer is one linear layer of 650 numbers. So the question is accuracy, and PCA acts as a limit on the model.
- Steps: write the decision rule and margin first; split; PCA by SVD on training rows only; equal tuning budgets on validation; one test run; Wilson for each, bootstrap and sign-flip for the difference.
- By hand, invented and labelled so: 450 images, B alone right on 14, A alone on 6. Difference 1.78 points, normal range -0.16 to 3.72, exact p=0.115: cannot call B better, but it passes "no worse than 1 point".
- Also required: derive the penalised gradient, check it, and show the images both miss.
- Outcomes to explain: better, worse, range over 0 but inside the margin, too wide.
- Limits: writers, one split, one dataset; repeated splits are not independent. Blank report form and marking list. Imports 2.24 to 2.26.

## 6. Mistakes in the old material

- 08/06b: the softmax comment is wrong. [2,0.5,1,3] gives [0.232,0.052,0.085,0.631] and loss 0.461, not 0.483. `entropy_bits` gives nan for a zero.
- 08/04: second test is 0.798, not 0.799, and needs independent errors.
- 08/05: gradient noise shrinks like 1/√batch, not √batch. The CLT needs finite variance and independence.
- 08/06: MSE is a loss, not an estimator. The variance MLE divides by n, unlike the "sample variance" of 08/03.
- 08/03: MSE is variance plus bias², not "variance in disguise". "Above 130" is 2.3%, not 2.5%.
- 08/02: standardising does not change a shape. Fitting linear regression does not need normal noise.
- 08/07: many tests make false positives likely, not guaranteed.
- 07/02: zero slope is not always the bottom.
- 07/06: promises weight gradients, finds only the input's.
- 07/06b: a matching shape does not verify a gradient.
- 06/03: explains composition with columns, then uses xW without warning.
- 06/05: calls zero dot product "unrelated" and cosine "pure meaning".
- 06/06: forgets reflections and matrices without real eigenvectors; only diagonal examples.
- 06/06b: "different directions" does not mean full rank. Outer products need nonzero vectors for rank 1. Attention scores are dot products, not outer products.
- 06/07b: "tensor" is not NumPy's word; it is `ndarray`.

Do not copy the output comments.

## 7. Facts to check

Items marked with a link were opened on 23 December 2026. Open them again when you write.

- **Digits data:** 1,797 images, 64 values from 0 to 16, a copy of the UCI **test** set, which 13 people wrote. The page lists no writer column, so a random split puts one person's digits on both sides. State this limit in 2.9, 2.24 and 2.27. [scikit-learn toy datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html)
- **`LogisticRegression` is changing.** The stable page describes `alpha` (= 1/C, default 1.0), `C` deprecated in 1.10 and removed in 1.14. Older installs only have `C`. State the version you write for, and check whether the objective sums or averages the loss before matching `l2`. [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- **Sample images:** `china.jpg` and `flower.jpg`, (427, 640, 3), `uint8`. The page does not say if Pillow is needed. Check the user guide, and check the image licence before showing the picture. [Reference](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_sample_image.html)
- Not opened, so check: `np.linalg.svd`, `eigh` (ascending order), `lstsq`, `matrix_rank` tolerance; `scipy.stats.entropy` (`base`, `qk`), `scipy.stats.permutation_test`, `scipy.special.log_softmax`; PyTorch's Adam page for the formula and where epsilon sits; sign convention of scikit-learn `PCA`.
- Sources to open: Eckart-Young 1936, Adam 2014, Wilson 1927.
