# 4.18 Clustering

Somebody asks for "customer segments". You take the customer table, ask an algorithm for four groups, and get four groups. A colleague names them: the loyal, the careful, the young, the big spenders. The slide looks convincing.

Now take 600 points spread evenly over a square, with no groups at all, and ask for four groups. You get four again. You could name them too.

**A clustering algorithm always answers.** It never says "there is nothing here". That question is yours.

By the end you will be able to:

- write k-means, and explain why every round makes its score better or leaves it equal
- say what scaling does to the groups, and why it is your decision
- compute a silhouette and a stability score, and say what each one misses
- decide whether a segment deserves to exist

**You need:** lessons [4.6](../beginner/06-preparing-features.md) and [4.8](../beginner/08-cross-validation.md), and basic NumPy. **Time:** about 2 hours with the lab.

The code is in [`code/clustering_lab.py`](../code/clustering_lab.py).

## 1. What is different without labels

So far we always had a label, so we could hide some rows, predict them and count the mistakes. **Clustering** means putting similar rows into groups when no label exists. There is no right answer in the data, so there is no accuracy. This is called **unsupervised learning**.

A useless prediction model gets a bad score. A useless clustering gets a nice picture. So ask other questions:

1. Are the groups in the data, or did the method put them there?
2. Would we get the same groups from other customers of the same shop?
3. Would we do anything different because of them?

## 2. k-means

You choose the number of groups, $k$. Each group has a **centre**. The method repeats two steps:

1. **Assign.** Give each point to its nearest centre.
2. **Move.** Put each centre at the mean of its points.

It stops when nothing changes any more. The score it tries to make small is called **inertia**: for every point, take the squared distance to its own centre, and add them all up.

$$
\text{inertia} = \sum_{i} \lVert x_i - c_{(i)} \rVert^2
$$

Here $x_i$ is a point and $c_{(i)}$ is the centre of its group.

### Work one out by hand

Six points on a line: 1, 2, 3, 10, 11, 12. We want two groups, and we start with a bad pair of centres: 1 and 2.

**Round 1, assign.** Point 1 goes to centre 1. All the others are closer to 2. The inertia is $0 + 0 + 1 + 64 + 81 + 100 = 246$.

**Round 1, move.** The first centre stays at 1. The second goes to $(2 + 3 + 10 + 11 + 12)/5 = 7.6$. With the same groups, the inertia is now $31.36 + 21.16 + 5.76 + 11.56 + 19.36 = 89.2$.

**Round 2, assign.** The border between two centres is halfway: $(1 + 7.6)/2 = 4.3$. So 1, 2 and 3 go left and 10, 11 and 12 go right. The inertia is $0 + 1 + 4 + 5.76 + 11.56 + 19.36 = 41.68$.

**Round 2, move.** The centres go to 2 and 11. The inertia is $(1 + 0 + 1) + (1 + 0 + 1) = 4$.

**Round 3, assign.** The border is 6.5. No point changes its group, so we stop.

The inertia went 246, 89.2, 41.68, 4. It fell in every step, and that was not luck.

### Why it can never get worse

**The assign step** gives each point its nearest centre. For a single point, the new distance is at most the old one. So the sum cannot grow.

**The move step** needs one short piece of algebra. Take one group of $n$ points with mean $m$, and any other place $c$ for its centre. Write $x_i - c = (x_i - m) + (m - c)$ and square it:

$$
\sum_i \lVert x_i - c \rVert^2 = \sum_i \lVert x_i - m \rVert^2 + 2\,(m - c)\cdot\underbrace{\sum_i (x_i - m)}_{=\,0} + n \lVert m - c \rVert^2
$$

The middle part is zero, because differences from the mean add up to zero. The last part is never negative, and it is zero only when $c = m$. So the mean is the best place for the centre. You met this in [lesson 4.2](../beginner/02-what-a-model-has-to-beat.md): the mean minimises squared error.

Check round 1. Five points had their centre at 2 and their mean at 7.6. Moving saves $5 \times 5.6^2 = 156.8$, and indeed $246 - 156.8 = 89.2$.

The number of ways to split the points is limited, so the loop must end.

### It stops, but not always at the best place

"Cannot get worse" does not mean "finds the best". Put four points at the corners of a flat rectangle: (0, 0), (0, 1), (4, 0) and (4, 1). The good answer is a left pair and a right pair. Each point is then 0.5 away from its centre, so the inertia is $4 \times 0.25 = 1$.

Now start with centres at (2, 0) and (2, 1). The bottom points go to the first and the top points to the second. The means are again (2, 0) and (2, 1), so nothing moves, and the method stops with an inertia of $4 \times 4 = 16$.

Two habits help:

**Start with spread centres.** This is **k-means++**. Pick the first centre at random from the points. Pick each next one at random too, but give every point a chance in proportion to its squared distance from the nearest centre so far. In our six points, suppose the first centre is 1. The squared distances are 0, 1, 4, 81, 100 and 121, which add up to 307. The chance that the second centre falls in the far group is $302/307 = 98\%$.

**Start several times** and keep the run with the lowest inertia.

## 3. Scaling is a decision

k-means only knows distance. Customer B visits as often as A and earns 1,000 more. Customer C earns the same as A, but makes 19 more visits a month. Most people would say that A and B are more alike.

In raw numbers, the squared distance from A to B is $1{,}000^2 = 1{,}000{,}000$, and from A to C it is $19^2 = 361$. For k-means, A and C are almost the same person, only because income is written in a small unit.

Say that income has a standard deviation of 10,000 and visits one of 5. After dividing by these, the squared distances are $0.1^2 = 0.01$ and $3.8^2 = 14.44$.

So scale first, as a normal start. But notice what this says: one standard deviation of income matters **as much as** one of visits. That is an opinion. The data did not tell you so.

In a prediction model, the label shows that a useless column does not help. In clustering every column gets a vote. Put in ten columns on web clicks and one on spending, and you get click segments. Choose each column for a reason, and leave the rest out.

## 4. How many groups?

### Inertia cannot tell you

More centres always allow a lower inertia, down to zero with one centre per point. The usual advice is to draw inertia against $k$ and look for the **elbow**, the point where the curve stops falling fast. But pure noise has a nice curve too. Spread points evenly on a line of length 1 and cut it in $k$ equal parts. Such points over a length $L$ have variance $L^2/12$, so the mean squared distance is $1/(12k^2)$. Compared with one group, the inertia is $1/k^2$:

| $k$ | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| inertia, as a share of $k = 1$ | 1 | 0.25 | 0.11 | 0.06 | 0.04 |

Many people would see an elbow at 2 or 3, in data with no groups at all.

### Silhouette

The **silhouette** compares two distances for each point:

- $a$: the mean distance to the other points in its own group
- $b$: the mean distance to the points of the nearest other group

$$
s = \frac{b - a}{\max(a, b)}
$$

Near 1, the point sits well inside its group. Near 0, it lies on a border. Below 0, it is closer to another group. The score is the mean over all points.

**By hand.** Take point 3 in our six points, with groups {1, 2, 3} and {10, 11, 12}. Its own neighbours are 1 and 2 away, so $a = 1.5$. The others are 7, 8 and 9 away, so $b = 8$. The silhouette is $(8 - 1.5)/8 = 0.8125$.

You can take the $k$ with the highest value. That is better than guessing an elbow, but it has a hole. Go back to the points spread evenly on a line of length 1, and cut the line in the middle. Take a point in the left half, at position $x$. Its mean distance to its own half is $a = x^2 + (0.5 - x)^2$. Its mean distance to the right half is $b = 0.75 - x$. Three places:

| $x$ | $a$ | $b$ | silhouette |
|---|---|---|---|
| 0 | 0.25 | 0.75 | 0.67 |
| 0.25 | 0.125 | 0.5 | 0.75 |
| 0.5 | 0.25 | 0.25 | 0 |

Average over the whole line and you get about 0.63. **That is the silhouette of nothing.** So a rule such as "above 0.5 is good" is not safe. You need something to compare with.

### Compare with data that has no groups

Shuffle each column on its own. Every column keeps exactly the same values, but the values no longer belong to the same customer. If the groups come from how the columns go together, the shuffled data should give a clearly lower silhouette.

If the shuffled data scores the same, there are two explanations. Either there are no groups, or a **single column** already holds them, for example "has a mortgage: yes or no". Then split on that column, and everybody will understand the segment.

## 5. Would we get the same groups again?

Cut the customers at random into two halves. Fit k-means on each half. Then label **all** customers twice, once with each set of centres, and compare the two lists of labels.

We cannot simply count equal labels, because the names are arbitrary. Group 0 in one run may be group 2 in the other. So we look at **pairs** of customers: do both lists agree that these two belong together, or apart?

The **adjusted Rand index** does this, and corrects for agreement by luck. It is 1 when the two groupings are the same, and near 0 when they agree no more than random ones would.

**By hand,** with six customers:

| Customer | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| first list | A | A | A | B | B | B |
| second list | X | X | Y | Y | Y | Y |

- **Together in the first list:** 3 customers make 3 pairs, twice, so 6.
- **Together in the second list:** 2 customers make 1 pair and 4 make 6, so 7.
- **Together in both:** customers 1 and 2 (1 pair), and 4, 5 and 6 (3 pairs), so 4.
- **All pairs:** 6 customers make 15.
- **Expected by luck:** $6 \times 7 / 15 = 2.8$.
- **The most possible,** defined as the mean of the two counts: $(6 + 7)/2 = 6.5$.

Now take off the luck from both sides: $\text{ARI} = (4 - 2.8)/(6.5 - 2.8) = 0.32$. Only one customer changed sides, but one in six is a lot.

The mean ARI over many random halves is our **stability** score.

### Stable is not the same as real

With low stability, do not use the groups. High stability is weaker news. Cut the even line in two, and every half of the data will put the border near the middle. Those groups are stable, and they do not exist.

## 6. Shapes that k-means cannot see

k-means likes round groups of similar width. Look at two long strips, side by side:

![Two long strips. k-means cuts both in the middle, while the real groups are the upper and the lower strip](../images/two-ways-to-cut.svg)

Why does it cut the wrong way? Let each strip have length $L$, and let $d$ be the distance between their middle lines. We ignore how thick the strips are, because it adds the same to both answers. The mean squared distance to the centre is

- **one group per strip:** only the length counts, so $L^2/12$
- **cut both strips in the middle:** half the length gives $(L/2)^2/12 = L^2/48$, plus $(d/2)^2$, because each centre lies in the empty space between the strips

The wrong cut wins when

$$
\frac{L^2}{48} + \frac{d^2}{4} < \frac{L^2}{12}
\quad\Longleftrightarrow\quad
\frac{d^2}{4} < \frac{L^2}{16}
\quad\Longleftrightarrow\quad
L > 2d
$$

With $L = 10$ and $d = 2$, the wrong cut costs $2.08 + 1 = 3.08$ for each point and the right one $8.33$. More starts will not help, because the wrong cut really has the lower inertia.

Now scale the columns. The length has standard deviation $10/\sqrt{12} = 2.89$, so it becomes $10/2.89 = 3.46$. The other column takes values near 0 and 2, so its standard deviation is about 1 and the distance stays about 2. Now $3.46 < 2 \times 2$, and the right cut wins.

But scaling does not fix shapes. Turn the same strips by 45 degrees. Both columns now have the same spread, so scaling changes nothing that matters, and the wrong cut is back.

### DBSCAN: follow the crowd

**DBSCAN** has another idea of a group: a place where points lie close together. It has two settings: a distance `eps` and a number `min_samples`.

- A point is a **core point** if at least `min_samples` points lie within `eps` of it, counting itself.
- Core points within `eps` of each other belong to the same group.
- A point near a core point, but not one itself, joins that group as a border point.
- Every other point is **noise**, with no group.

**By hand.** Take 1, 2, 3, 10, 11, 12 and 20, with `eps` 1.5 and `min_samples` 3. Point 2 has 1, 2 and 3 within reach, so it is a core point. Points 1 and 3 have only two each, so they are border points of the same group. The same happens around 11. Point 20 is alone, so it is noise. Nobody had to say "two groups".

Because groups grow from neighbour to neighbour, they can be long, bent or ring-shaped. The price is `eps`. Too small, and everything is noise. Too large, and all groups melt into one. And one `eps` cannot fit a dense and a thin group at the same time.

## 7. Build it

The heart of k-means is short:

```python
def assign(X, centres):
    return squared_distances(X, centres).argmin(axis=1)

def kmeans(X, centres, max_rounds=300):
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
```

The comment marks a real trap. The mean of no points is not a number, and it would spoil the whole run.

For stability, the two halves share no customer, because shared rows would raise the agreement.

At work, use the library:

```python
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

segments = make_pipeline(StandardScaler(), KMeans(n_clusters=4, n_init=10, random_state=0))
labels = segments.fit_predict(X)
```

Set `n_init` yourself. The [scikit-learn page](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) (checked 2026-12-23) says that the default does only one run when the start is k-means++. The pipeline makes sure that a new customer is scaled with the old means.

> Run it yourself: `python code/clustering_lab.py check` (compares our functions with the hand example and with scikit-learn)

## 8. The lab

The script makes four data sets with a known truth: **blobs** (three round groups), **noise** (points spread evenly over a square), **strips** (as in the figure) and **tilted strips** (turned by 45 degrees).

For each world, raw and scaled, and for $k$ from 2 to 6, it prints the inertia, the silhouette, the silhouette of the shuffled data, the stability and the match with the truth (ARI). Two rivals run too: a cut of the first column at its median, and DBSCAN.

Real data has no truth column, so cover it first, and decide which groups you believe.

> Run it yourself: `python code/clustering_lab.py`

How to read it:

- **Blobs.** Look for one $k$ where the silhouette is highest, well above the shuffled one, with high stability. If that $k$ also matches the truth, the checks work in an easy case.
- **Noise.** Compare the silhouette with the shuffled one. If they are about equal, the groups come from the method.
- **Strips, raw against scaled.** Compare the match with the truth. Section 6 predicts that scaling changes it at $k = 2$.
- **Tilted strips.** Scaling should not save k-means here. Check whether silhouette and stability warn you. If both look fine and the match is poor, you have seen the limit of these checks: **they ask whether k-means is happy, not whether it is right.**
- **One-column cut.** Where it matches the truth as well as k-means does, k-means has earned nothing.
- **DBSCAN.** We chose `eps` knowing how the data was made. Try 0.2 and 2, and see how much of any success was ours.

## 9. A segment has to change a decision

Now the third question, which matters most at work. Say that a call costs 5 and a sale brings in 100. A call pays when more than 5% of the people buy. Two shops test their segments on new customers (example numbers):

| Segment | Shop 1 buys | Shop 2 buys |
|---|---|---|
| A | 8% | 2% |
| B | 9% | 9% |
| C | 12% | 12% |

In shop 1, the answer is "call everybody", with or without segments. They may be real and stable, and they are useless. In shop 2, segment A should not be called. At 2%, a call brings in $0.02 \times 100 = 2$ and costs 5, so each call to A loses 3.

In real life each rate needs a range, because a small segment can show 2% by luck.

Two rules keep this test honest:

- **Measure the decision on customers who were not used for the clustering.**
- **Never put the outcome into the clustering.** If "bought last month" is one of the columns, the segments will of course differ in buying.

If you have a label, such as "bought", ask why you are clustering at all. A model trained on that label looks for the differences that matter to you. Clustering looks for large differences, whether they matter or not.

Clustering is a good choice when you want to look around, when you can make only a few versions of something (four letters, not 40,000), or when you want to sort support messages before people name the topics.

**Keep a segment only if it is stable and changes a decision.**

## 10. Where it breaks

- **Many columns.** With many unrelated columns, all distances become similar, and "nearest" says little. Choose few columns, or shrink them first with PCA, from lesson 2.26 (PCA: directions that matter).
- **Categories.** The mean of "red" and "blue" does not exist. One-hot columns run, but the distance between two jobs is then a number you picked by scaling.
- **Extreme values.** Distances are squared, so one very big customer can take a whole group.
- **Time.** Fit again next month, and customers change groups although they did nothing. Save the scaler and the centres, and change them on purpose, not every night.

Other methods answer other needs. A **Gaussian mixture** gives each customer a chance for each group, and allows stretched ellipses. **Hierarchical** clustering shows groups inside groups, but gets slow and hungry for memory on many rows. **HDBSCAN** is like DBSCAN, but copes with groups of different density. The three questions from section 1 stay the same for all of them.

## Exercises

**1. By hand.** Run k-means on 0, 1, 5, 6 with start centres 0 and 1. Write down the groups, centres and inertia at the end.

**2. The strips.** Two strips have length 6 and lie 4 apart. Does k-means with $k = 2$ separate them, on the raw data? Use the rule from section 6, then compute both costs.

**3. The suspicious segments.** A team clusters customers on age, income and "answered our last offer". It reports: "Segment 3 answers offers far more often, so our segments work." What is wrong, and how would you test it?

<details>
<summary>Answers</summary>

**1.** Round 1: {0} and {1, 5, 6}, with centres 0 and 4. The border is 2, so round 2 gives {0, 1} and {5, 6}, with centres 0.5 and 5.5. The inertia is $4 \times 0.25 = 1$.

**2.** $L = 6$ and $2d = 8$, so $L < 2d$ and it separates them. One group per strip costs $36/12 = 3$ for each point. Cutting in the middle costs $36/48 + 16/4 = 0.75 + 4 = 4.75$.

**3.** The answer to the last offer was one of the columns, so the groups were built to differ in it. Cluster without that column. Then send a new offer to customers who were not used for the clustering, and compare the answer rates, with ranges. Also compare with a plain split on "answered last time".
</details>

## Check yourself

<details>
<summary>Your silhouette is 0.6. Is that good?</summary>

You cannot tell yet. Points spread evenly on a line get about 0.63 when you cut the line in two. Compare with shuffled columns, and with a split on one column.
</details>

## Summary

- k-means repeats two steps, assign and move. Neither can raise the inertia, but the end result depends on the start.
- The method always gives groups, even in noise. An elbow or a silhouette alone proves nothing.
- Compare with shuffled columns and with a one-column split, and check stability on separate halves.
- k-means likes round groups. For two strips with $L > 2d$, it prefers the wrong cut.
- Keep a segment only if it is stable and changes a decision.

**Next: [4.19 Odd Ones Out, and Maps of Data](19-odd-ones-and-maps.md).** Groups are one thing to look for without labels. We also look for the points that fit no group, and draw maps that are easy to misread.

## Further reading

- Arthur and Vassilvitskii, [*k-means++: The Advantages of Careful Seeding*](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf) (2007).
- [Clustering in the scikit-learn user guide](https://scikit-learn.org/stable/modules/clustering.html). Many methods on the same shapes.
- [HDBSCAN in scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html).
