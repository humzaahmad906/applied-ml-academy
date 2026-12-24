# 4.19 Odd Ones Out, and Maps of Data

Clustering looks for rows that belong together. This lesson looks for the opposite: rows that belong nowhere. A machine about to fail, a stolen card, a typing error. Usually nobody has labelled them.

The second part is about pictures. t-SNE and UMAP turn a table with 100 columns into a map on a page. Such maps are useful and easy to misread.

By the end you will be able to:

- score odd rows by distance, by density and by isolation, each by hand
- carry out one round of EM for a Gaussian mixture
- test a detector when you can afford only a few hundred labels
- say what t-SNE and UMAP optimise, and list what their maps must not be used for

**You need:** [clustering](18-clustering.md), [precision, recall and average precision](../beginner/11-scores-thresholds-rare-classes.md), [covariance](../../02-maths-for-ml/beginner/11-expectation-and-variance.md), and [entropy and KL](../../02-maths-for-ml/intermediate/22-entropy-and-cross-entropy.md). **Time:** about 3 hours with the lab.

The code is in [`code/anomaly_lab.py`](../code/anomaly_lab.py). Its `check` was run. The experiments were not, so this lesson states no results from them.

## 1. The problem: the simple alarm is silent

The usual first alarm is "more than 3 standard deviations from the mean". It fails in two ways.

**The odd row hides itself.** Take 1, 2, 3, 4, 100. Lesson 4.6 computed a mean of 22 and a standard deviation of 39. So 100 lies $78/39 = 2.0$ standard deviations from the mean. No alarm. The strange value has pulled the mean towards itself and stretched the ruler. With $n$ rows, no value can be further than $\sqrt{n-1}$ standard deviations away. With five rows that is 2, so the alarm can never ring. This is called **masking**. The median and the quarter points resist it (`RobustScaler`, lesson 4.6).

**The odd thing is a pair.** A machine with a high load runs hot, and one with a low load stays cool. One machine is hot at a low load. Each value is ordinary. Only the two together are strange.

![A tilted cloud of machines and one machine beside it, inside the ordinary range of each column but outside the cloud](../images/ordinary-values-odd-pair.svg)

So we need scores that look at all columns together. First, two questions about your data:

- **Is the training data clean?** If you have only normal rows and want to judge *new* ones, the task is called **novelty detection**. If the odd rows are already mixed in, it is **outlier detection**, and the method must resist them.
- **What kind of odd do you expect?** Far from everything, just outside a dense group, a broken link between columns, or a clump of many similar faults. Each method below is blind to at least one of these.

## 2. Distance: how far are my neighbours?

A row is odd if its neighbours are far away. Take the distance to the $k$-th nearest other row, the **k-distance**. Here are nine rows on a line, with $k = 2$:

| Row | 0 | 0.1 | 0.2 | 0.3 | 1.0 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| k-distance | 0.2 | 0.1 | 0.1 | 0.2 | 0.8 | 4 | 2 | 2 | 4 |

You would probably pick 1.0 as the odd one, just outside a very tight group. But every member of the loose group on the right has a larger k-distance. One ruler does not fit two densities, as with DBSCAN in lesson 4.18.

**Compare with the neighbours instead.** Divide a row's k-distance by the mean k-distance of its $k$ neighbours.

- Row 1.0 has the neighbours 0.3 and 0.2, with k-distances 0.2 and 0.1. The ratio is $0.8/0.15 = 5.3$.
- Row 12 has the neighbours 10 and 14, with 4 and 2. The ratio is $2/3 = 0.67$.

Now 1.0 stands out. This is the idea of the **local outlier factor** (LOF). The real LOF adds a step that makes very small distances less nervous. Near 1 is normal, and much larger is odd.

Its weak point is $k$. If 30 copies of the same fault form a clump and $k = 20$, each has 20 close neighbours and looks normal. So $k$ must be larger than any clump you want to find. And distance needs scaling and few useless columns, as always.

## 3. Density: a mixture of Gaussians

Build a model of where rows usually are, and call a row odd if its density is low. One Gaussian is an ellipse. A **Gaussian mixture** adds several of them, each with a weight $\pi_j$, a mean and a covariance:

$$
p(x) = \sum_j \pi_j\, \mathcal N(x;\, \mu_j, \Sigma_j)
$$

The covariance is what sees the broken link. For two standardised columns with correlation $\rho$, the squared distance from the centre, measured in the ellipse's own units, is

$$
\frac{a^2 - 2\rho\,ab + b^2}{1 - \rho^2}
$$

With $\rho = 0.9$, the hot machine under high load, $(1.5, 1.5)$, gets $(4.5 - 4.05)/0.19 = 2.4$. The hot machine under low load, $(-1.5, 1.5)$, gets $(4.5 + 4.05)/0.19 = 45$.

### EM: k-means with shares

If we knew each row's group, we could compute the means. If we knew the means, we could find each row's group. We know neither. **EM** (expectation, maximisation) goes back and forth, like k-means. But now a row can belong 80% to one group and 20% to another.

**By hand.** Four rows: 0, 2, 3, 5. Start with two groups of equal weight, means 1 and 4, and variance 1.

**E step: the shares.** For one row, compare the two densities. The log of their ratio is

$$
\frac{(x-4)^2 - (x-1)^2}{2} = 7.5 - 3x
$$

The sigmoid turns it into the share of group 1:

| $x$ | 0 | 2 | 3 | 5 |
|---|---|---|---|---|
| $7.5 - 3x$ | 7.5 | 1.5 | $-1.5$ | $-7.5$ |
| share of group 1 | 0.999 | 0.818 | 0.182 | 0.001 |

**M step: weighted means.** The shares add up to 2.0, so group 1 owns two rows' worth, and its weight stays $2/4 = 0.5$. Its mean is

$$
\mu_1 = \frac{0 \times 0.999 + 2 \times 0.818 + 3 \times 0.182 + 5 \times 0.001}{2.0} = 1.09
$$

The variance is the weighted mean of the squared distances from 1.09, which is 1.27. By symmetry, group 2 gets the mean 3.91 and the same variance. The log-likelihood of the four rows rises from $-8.04$ to $-7.94$. Then repeat.

**Why no round makes it worse.** For any choice of shares, the log-likelihood can be split into two parts: a bound that is easy to raise, plus the KL divergence between the shares and the true shares under the current model. KL is never negative. The E step makes it zero, so the bound touches the log-likelihood. The M step then raises the bound, and the log-likelihood must rise with it. As with k-means, this can end at a poor place, so use several starts.

### Two things to watch

**A group can fall into a hole.** Let one group sit on a single row and shrink. With a standard deviation of 0.001, its density there is $0.399/0.001 = 399$. With 0.000001 it is 399,000. The likelihood grows without limit, and the model is useless. Libraries add a small floor (`reg_covar` in scikit-learn).

**How many groups?** Unlike k-means, a mixture gives a likelihood, so we can charge for parameters. The **BIC** is $-2 \log L + p \ln n$, where $p$ counts the parameters. Lower is better. In two columns, each group has 2 means, 3 covariance numbers and a weight, and the weights add up to 1. So three groups have $3 \times 6 - 1 = 17$.

The mixture's blind spot is the clump. Give it enough groups, and it spends one of them on your 30 identical faults. They then look normal.

## 4. Isolation: how quickly can I be alone?

The third idea needs no distances. Cut the data at random, again and again, and count the cuts until a row is alone. An odd row is alone soon.

**By hand.** Five rows: 1, 2, 3, 4, 20. The first cut falls anywhere between 1 and 20 with equal chance. It isolates row 20 if it falls between 4 and 20:

$$
P = \frac{20 - 4}{20 - 1} = \frac{16}{19} = 84\%
$$

For row 1 the cut must fall between 1 and 2, with a chance of $1/19 = 5\%$. If you follow all branches, row 20 needs 1.17 cuts on average, and row 3 needs 3.44.

An **isolation forest** builds many such trees. Each tree uses a small random sample of the rows, and each cut a random column. The mean number of cuts, $E(h)$, becomes a score:

$$
s = 2^{-E(h)/c(n)}, \qquad c(n) = 2\left(1 + \tfrac12 + \dots + \tfrac1{n-1}\right) - \frac{2(n-1)}{n}
$$

$c(n)$ is the number of cuts you would expect for $n$ rows if the cuts fell without regard to the gaps. For five rows it is $2 \times 2.083 - 1.6 = 2.57$. So row 20 gets $2^{-1.17/2.57} = 0.73$ and row 3 gets $2^{-3.44/2.57} = 0.39$. A score of 0.5 means "as expected", and near 1 means odd.

The [original paper](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf) uses samples of 256 rows. Small samples thin out a clump of faults, so its members no longer hide each other.

Two blind spots. Each cut uses one column, so an odd *pair* takes many cuts to separate. And with 2 useful columns among 100, only one cut in 50 is about something that matters.

## 5. How to test a detector with few labels

A detector gives a ranking, not a verdict. In scikit-learn, `contamination` sets the share of rows to flag. **It is your guess, not a finding.** Write 0.01, and 1% of the training rows are flagged, even in perfect data. So choose the cut from what your team can check in a week, as in lesson 4.11.

Say a detector ranks 10,000 rows. You check the top 100 by hand, and 30 are real faults.

**Precision at 100 is 0.30.** That was easy.

**Recall needs rows that the detector did not flag.** Draw 200 at random from the other 9,900 and check them. Say 2 are real faults. That is 1%, or about 99 missed faults among the 9,900:

$$
\text{recall} \approx \frac{30}{30 + 99} = 23\%
$$

But 2 out of 200 is thin evidence. The exact 95% range for that share runs from 0.12% to 3.6%, which means 12 to 353 missed faults. So recall lies between 8% and 71%. Report the range.

**Comparing two detectors.** If you label only the top of detector A, then B's own finds count as unknown, and A wins unfairly. Label the top 100 of *each*, plus one shared random sample.

**Invented faults.** You can add fake odd rows, for example by swapping a column between rows. This tests the faults you thought of, and says nothing about the others.

**Keep time in order.** Fit on the past, score the future.

### Once you have labels, use them

[ADBench](https://arxiv.org/abs/2206.09426) compared 30 methods on 57 data sets. None of its 14 unsupervised methods was statistically better than the others. With only 1% of the odd rows labelled, most of the methods that use some labels beat the best one without. So do not search long for the best detector. Take two that fail in different ways, let people check what they flag, and train an ordinary classifier when you have enough positives. It learns which *kind* of odd you care about, and **odd is not the same as bad**. Your best customer is an outlier too.

## 6. Build it

The two steps of EM, for any number of columns:

```python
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
```

- Far from all groups, every density is so small that the computer rounds it to zero. So we work with logs and take out the largest part first, as with softmax in course 2.
- `log_density` does two jobs. Its sum tells you whether EM still improves, and a single low value marks an odd row.

> Run it yourself: `python anomaly_lab.py check` from the `code/` folder. It compares the hand sums with the code, and our EM with scikit-learn from the same start.

At work ([outlier guide](https://scikit-learn.org/stable/modules/outlier_detection.html), version 1.10, read on 23 December 2026):

```python
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor

odd_1 = -IsolationForest(n_estimators=200, random_state=0).fit(X_past).score_samples(X_new)
odd_2 = -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_past).score_samples(X_new)
odd_3 = -GaussianMixture(3, n_init=5, random_state=0).fit(X_past).score_samples(X_new)
```

**Mind the sign.** In scikit-learn, *lower* means odder, so we put a minus in front. And with `novelty=True`, LOF must only score new rows. For the training rows, use `negative_outlier_factor_`. Scale the columns first for LOF.

## 7. Maps: t-SNE and UMAP

PCA (lesson 2.26) gives the flat view of a table with the most spread, but groups can lie on top of each other in it. **t-SNE** and **UMAP** ask for something else: a map where each row has the same neighbours as in the table.

### What t-SNE optimises

1. In the table, turn distances into neighbour chances. For row $i$, a row at distance $d$ gets a weight $e^{-d^2/2\sigma_i^2}$, scaled so that the weights add up to 1. After averaging both directions, this gives $p_{ij}$ for each pair.
2. On the map, do the same with another curve, $1/(1 + d^2)$. This gives $q_{ij}$.
3. Move the points by gradient descent until the KL divergence $\sum p_{ij} \ln (p_{ij}/q_{ij})$ is small.

**Near pairs count, far pairs hardly do.** A pair with $p = 0.4$ drawn far apart, with $q = 0.1$, adds $0.4 \ln 4 = 0.55$. A pair with $p = 0.1$ drawn too close, with $q = 0.4$, adds $0.1 \ln 0.25 = -0.14$. (Single terms can be negative, the sum cannot.) So the map works to keep neighbours together. It has little reason to get large distances right.

**The gaps are partly made by the method.** In ten dimensions, 11 points can all be equally far from each other. On paper, only 3 can. To make room, the map uses a curve with a long tail. Leave out the scaling, and ask at which distance the similarity is 0.1 and 0.01:

| Similarity | In the table ($\sigma = 1$) | On the map |
|---|---|---|
| 0.1 | 2.15 | 3 |
| 0.01 | 3.03 | 9.95 |

A pair only 1.4 times as far apart in the table is drawn 3.3 times as far apart. White space on the map is not distance in the data.

**Density is removed on purpose.** Each row gets its own $\sigma_i$, chosen so that it has about the same number of effective neighbours. That number is the **perplexity**, $2^H$, where $H$ is the entropy in bits. Three neighbours with chances 0.5, 0.25 and 0.25 have $H = 1.5$ and a perplexity of $2^{1.5} = 2.8$. Now take a tight group with neighbours at distance 1 and a loose one at distance 10. With $\sigma = 1$ and $\sigma = 10$, both get $e^{-0.5}$. The map cannot tell them apart, and tends to draw them equally wide.

### What UMAP changes

[UMAP](https://arxiv.org/abs/1802.03426) also starts from nearest neighbours, each row with its own ruler. It uses a cross-entropy over pairs instead of KL. A pair with no link in the table but a similarity of 0.9 on the map costs $-\ln(1 - 0.9) = 2.3$, so pushing apart is part of the loss. It can also place new rows on an existing map, which scikit-learn's t-SNE cannot. Two dials matter: [`n_neighbors`](https://umap-learn.readthedocs.io/en/latest/parameters.html) (default 15) works like perplexity, and `min_dist` (default 0.1) sets how tightly points may be packed.

```python
import umap                                        # pip install umap-learn

mapper = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit(X_scaled)
points, new_points = mapper.embedding_, mapper.transform(X_new_scaled)
```

(Written from the [UMAP guide](https://umap-learn.readthedocs.io/en/latest/transform.html). We have not run it.)

Does UMAP keep the large structure better? A [2021 comparison](https://dkobak.github.io/pdfs/kobak2021initialization.pdf) traced that claim to the starting positions. From random starts both did poorly, and from informed starts both did about equally well. The UMAP authors answer that their loss also helps. So avoid random starts (scikit-learn's t-SNE starts from PCA by default), and trust the large layout of neither.

### What a map must not be used for

| Do not read | Because |
|---|---|
| the size of a clump as spread | density was removed |
| the gap between clumps as distance | far pairs hardly count, and the tail stretches |
| the axes | they have no meaning |
| clumps as proof of groups | noise can form clumps, above all at low perplexity |
| a lonely dot as an outlier | score odd rows in the original columns |

The UMAP authors [warn](https://arxiv.org/pdf/1802.03426) that it can find structure in the noise of a data set, and suggest PCA when you must explain the axes. The article [*How to Use t-SNE Effectively*](https://distill.pub/2016/misread-tsne/) lets you try this in the browser. A [2023 paper](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011288) on cell data argues that such maps distort too much to be used even for exploring.

**What is it good for, then?** Asking questions. Colour the map by label, date or source. A row with label A in the middle of the Bs may be a wrong label. A clump that is all from one day may be a broken sensor. Then check in the original columns.

## 8. The lab

> Run it yourself: `python anomaly_lab.py`, then `python anomaly_lab.py maps`

**Experiment 1: detectors.** Normal rows come from a wide tilted group and a dense one. We add 3% odd rows of one kind: far, local, broken link or clump. Five scores compete: the largest z-value (the baseline), k-distance, LOF, a mixture and an isolation forest. We repeat this in 20 made worlds, with and without 10 useless columns. The score is average precision, and guessing gives about 0.03. The settings stay fixed.

How to read it:

- *Go along each row.* Sections 2 to 4 predict who should fail where. Write down your guess first.
- *The baseline is as good as the rest on "far":* if your faults look like that, keep the simple alarm.
- *One detector wins everywhere:* these are four small made-up worlds. Do not carry the winner to your own data without labels.

**Experiment 2: maps.** Two tables with 10 columns: pure noise, and three groups. The third group is five times as wide as the others, and one gap is 3.3 times as large as the other. We draw t-SNE at perplexity 5, 30 and 100, and save pictures in `runs/`.

- *Noise:* compare the silhouette on the map with the one in the data. If the map's is clearly higher, the map has invented groups.
- *Three groups:* compare the printed widths and gaps with the truth. If they change with the perplexity, they are a property of the setting.
- *Trustworthiness* is near 1 when neighbours on the map are also neighbours in the table. A high value next to wrong gaps is no contradiction.

## 9. Where it breaks

- **Normal changes.** A new product or a holiday makes everything odd. Watch the share of alarms, and refit on purpose, not after every alarm.
- **Deleting outliers to improve a score.** An odd row may be your most important one. Delete only proven errors.
- **Clustering the map.** The groups you find may be made by the map. The [UMAP guide](https://umap-learn.readthedocs.io/en/latest/clustering.html) says it can tear a cluster into pieces. Cluster the original columns, and use the map to look at the result.

## Exercises

**1. By hand.** Rows 0, 1, 2, 9, with $k = 1$. Give each row's k-distance and its ratio to that of its neighbour. (Answer: the k-distances are 1, 1, 1 and 7. The ratios are 1, 1, 1 and 7.)

**2. One EM share.** Two groups with equal weight and variance 1 have the means 0 and 2. What share of group 1 does a row at 0.5 get? (Answer: the log ratio is $((0.5-2)^2 - 0.5^2)/2 = (2.25 - 0.25)/2 = 1$. The sigmoid of 1 is 0.73.)

**3. Recall.** You check the top 50 of 5,000 rows and find 20 faults. In a random 100 of the rest, you find 0. A colleague writes "recall 100%". What do you write? (Answer: with 0 of 100, the 95% range for the missed share goes up to 3.6%, or about 180 of 4,950 rows. So recall is somewhere between $20/200 = 10\%$ and 100%.)

**4. The convincing map.** A report shows a UMAP of customers with five clumps, one far away, and says: "Five segments, and segment E is very different." List three checks. (Answer: draw the map again with other seeds and other values of `n_neighbors`. Draw it for the same table with each column shuffled. Compare E with the others in the original columns.)

## Check yourself

<details>
<summary>Why can t-SNE show a group with a large spread and one with a small spread as equally wide?</summary>

Each row gets its own ruler, chosen so that it has the same number of effective neighbours. That removes the difference in density before the map is drawn.
</details>

## Summary

- An alarm on single columns can be masked by the odd row itself, and it cannot see a strange pair of ordinary values.
- LOF compares a row's density with its neighbours', a Gaussian mixture gives a density with tilted ellipses, and an isolation forest counts random cuts. Each has a blind spot.
- EM repeats two steps: shares, then weighted means and covariances. No round makes the likelihood worse.
- Check the top of the list for precision and a random sample of the rest for recall, and report the range. When you have labels, train a classifier.
- t-SNE and UMAP keep near neighbours. Sizes, gaps and axes of the map mean little. Use a map to find questions.

**Next: [4.20 Trend, Season and the Naive Forecast](20-time-series-basics.md).** So far time was something to split by. Now it becomes the thing we predict.

## Further reading

- Breunig, Kriegel, Ng and Sander, [*LOF: Identifying Density-Based Local Outliers*](https://doi.org/10.1145/342009.335388) (2000). The full definition with its extra step.
- van der Maaten and Hinton, [*Visualizing Data using t-SNE*](https://www.jmlr.org/papers/v9/vandermaaten08a.html) (2008).
- scikit-learn, [*Gaussian mixture models*](https://scikit-learn.org/stable/modules/mixture.html). Covariance types, and a version that needs no fixed number of groups.
- [PyOD](https://pyod.readthedocs.io/en/latest/), a library with many more detectors behind one interface.
