# 11.10 Two-Stage Ranking

A video app has ten million videos and a page with ten places. Somebody on the team has trained a very good model. Give it one user and one video, and it says how likely the user is to enjoy it. In our example it needs 20 microseconds for each pair.

Then a user opens the app. The model has to score every video:

$$
10{,}000{,}000 \times 20\ \mu s = 200\ \text{seconds}
$$

The user left after three. The design is missing.

This lesson builds the design that feeds, shops, music apps and search all use.

By the end you will be able to:

- choose the number of candidates from a time budget
- say what a first stage can never know, and why
- work out the training loss of a first stage by hand
- find out which stage is holding the page back

**You need:** [lesson 11.4](../beginner/04-sums-on-paper.md) for sums on paper and [lesson 7.12](../../07-llm-applications/intermediate/12-vector-search.md) for vector search. **Time:** about 3 hours with the lab.

The code is [`code/ranking_lab.py`](../code/ranking_lab.py). This lesson reports no results from it: run it and read your own.

## 1. Two easy answers that fail

**Score everything in advance.** Work out each user's list at night and store it. With 2 million users and 10 million videos there are $2 \times 10^{13}$ pairs. At 20 microseconds each, that is 400 million seconds, or almost 13 years on one processor core.

**Score only the popular ones.** Take the 500 most clicked videos and let the good model sort those. That takes $500 \times 20\ \mu s = 10$ ms, so it is fast enough. But a user who loves restoring old radios will never see a video about it.

The second answer has the right shape. A cheap step cuts ten million down to a few hundred, and an expensive step sorts those. But the cheap step must pick a different few hundred for each user.

![Ten million items go through a cheap stage, then a costly one, then onto a page of ten](../images/two-stage-funnel.svg)

You have met this pattern in [lesson 7.13](../../07-llm-applications/intermediate/13-hybrid-and-reranking.md), where a reranker sorted the best search results. YouTube described the same design [in 2016](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/): one network picks hundreds of videos out of millions, and a second one ranks them.

## 2. The ceiling

The two stages have different jobs.

- **The first stage must not lose good items.** We measure **recall**: of the items this user would want, how many are among the candidates?
- **The second stage must sort well.** We measure the page.

Suppose there are 10 videos a certain user would really want today. The first stage hands over 500 candidates, and 7 of the 10 are among them. Even a perfect second stage can bring only 7 to the page, because the other three were never scored. The first stage sets a ceiling.

With a second stage that is good but not perfect, the losses multiply. If it brings 8 out of every 10 wanted candidates to the page, $0.7 \times 0.8 = 0.56$, so about 5.6 of the 10 arrive. Where should the team work next?

| Change | Sum | Reaches the page |
|---|---|---|
| Today | 0.7 × 0.8 | 5.6 |
| Make the second stage perfect | 0.7 × 1.0 | 7.0 |
| First stage finds 9 of 10 | 0.9 × 0.8 | 7.2 |

A perfect second stage, which nobody can build, gains less than a better first stage. With other numbers the answer turns around. So measure both first.

One caution: the extra items that a better first stage finds are often harder to sort, so 7.2 is a guess, not a promise.

## 3. How many candidates?

Start from time. Say that the page must be ready in 100 ms. In our example the network takes 20 ms, facts about the user 15, the first stage 10, facts about the candidates 20, and rules and building the page 5. That leaves 30 ms for the second stage.

At 20 microseconds each, 30 ms allows 1,500 candidates. That is the most we can take. Now add the gain. These recall values are examples. Yours come from a test:

| Candidates | Wanted items found | On the page (× 0.8) | Time |
|---|---|---|---|
| 200 | 6.0 | 4.8 | 4 ms |
| 500 | 7.0 | 5.6 | 10 ms |
| 1,500 | 7.6 | 6.1 | 30 ms |

From 200 to 500 we gain 0.8 items for 6 ms. From 500 to 1,500 we gain 0.5 items for 20 ms. At 1,000 requests a second, the second stage keeps 10 cores fully busy with 500 candidates and 30 cores with 1,500, before any headroom. Is half an item on each page worth 20 more busy cores?

## 4. The first stage: one vector each

The trick is to do most of the work before the request arrives. Give every user a short list of numbers, and every item a list of the same length. The score is their dot product:

$$
s(u, i) = \mathbf{u} \cdot \mathbf{v}_i
$$

Suppose the first number means "chess" and the second means "cooking". Ana has the vector (0.9, 0.1). A video on chess openings has (0.8, 0.0), and one on pasta has (0.0, 0.9). Ana's scores are 0.72 for the openings and 0.09 for the pasta. Real numbers are learned and have no names.

The item vectors do not depend on who is asking, so we compute them once and put them in a search index. With 128 numbers of 4 bytes each, ten million items take 5.12 GB. When Ana arrives, we compute *one* vector for her and ask the index for the nearest items.

There are two common ways to get the vectors.

**Factorize the clicks.** Make a table with a row for each user, a column for each item, and a 1 for each click. Look for two thin tables whose product is close to it. One thin table holds the user vectors, the other one the item vectors. The SVD from lesson 2.25 (SVD from scratch) does this, and it is what our lab uses. An item with no clicks gets no useful vector.

**Two towers.** Train two networks. One turns facts about the user (history, language, device) into a vector. The other one turns facts about the item (title, length, author) into a vector. A new item with a title gets a vector on its first day.

![Two towers: a user network and an item network that meet only in a dot product](../images/two-towers.svg)

The towers meet only at the top: that makes them fast, and blind to facts about a pair.

### What a tower cannot see

Each tower sees one side. The item tower does not know who will ask. That is exactly what lets us prepare ten million vectors in advance.

The price is every fact about a *pair*: "Ana has read eleven articles by this writer." It has a different value for each user and item together, so it belongs to neither side.

Could the vectors carry it anyway? In principle, yes. Give the user vector one place for each writer, and the item vector a 1 in the place of its own writer. The dot product then returns exactly the fact we want. But a site with 100,000 writers would need 100,000 numbers for each item. With 128 numbers, the vectors keep the broad pattern and lose the detail.

So exact facts about pairs wait for the second stage. The YouTube paper reports that in ranking, the strongest signals were of this kind: the user's earlier contact with the item itself and with similar ones, for example how many videos from this channel the user has watched.

## 5. Training the first stage: a loss by hand

A two-tower model learns from clicks. For a user who clicked item A, the score of A should beat all other items. Ten million others are too many, so we use the items that happen to be in the same training batch.

Take a batch of two clicks. User 1 clicked A, and user 2 clicked B. The current scores:

| | A | B |
|---|---|---|
| User 1 (clicked A) | **2.0** | 1.0 |
| User 2 (clicked B) | 1.5 | **1.0** |

The softmax turns each row into chances that add up to 1. For user 1, the chance of A is $e^{2.0} / (e^{2.0} + e^{1.0}) = 0.731$. For user 2, the chance of B is $e^{1.0} / (e^{1.5} + e^{1.0}) = 0.378$.

The loss is minus the logarithm of the chance of the right item: 0.313 for user 1 and 0.974 for user 2. The average is 0.644.

How does training move the score of A? The gradient of this loss is "chance minus truth", as shown in lesson 2.23 (Softmax and its gradient):

- in row 1, A is right: $0.731 - 1 = -0.269$, a push up
- in row 2, A is wrong: $0.622 - 0 = +0.622$, a push down

Together that is $+0.354$. Training lowers the scores of A.

### The popular item is punished

Now suppose A is a hit with 40% of all clicks, and B gets 10%. Batches are filled with clicks, so A turns up four times as often as B. In every row but its own it is a wrong answer. It gets pushed down simply because it is popular.

To see the fix, look at what we wanted. The bottom of the softmax should be a sum over *all* items:

$$
Z = \sum_{j} e^{s_j}
$$

We only have a batch of $B$ clicks. Item $j$ with click share $q_j$ is expected to appear in it $B q_j$ times. So the plain batch sum has the expected value $\sum_j B q_j e^{s_j}$, in which popular items count too often. Divide every term by $B q_j$, and the expected value is $Z$ again:

$$
\frac{e^{s_j}}{B q_j} = \frac{1}{B}\, e^{\,s_j - \ln q_j}
$$

The $1/B$ is the same above and below the line, so it disappears. What is left is a simple rule: **subtract $\ln q_j$ from each score before the softmax.** This is called the logQ correction. The paper by Yi and others in the reading list shows how to estimate $q_j$ from a stream of clicks.

Apply it. $\ln 0.4 = -0.916$ and $\ln 0.1 = -2.303$, so A gains 0.916 and B gains 2.303:

| | A | B | Chance of the right item | Loss |
|---|---|---|---|---|
| User 1 | **2.916** | 3.303 | 0.405 | 0.905 |
| User 2 | 2.416 | **3.303** | 0.708 | 0.345 |

The pushes on A are now $0.405 - 1 = -0.595$ in row 1 and $0.292$ in row 2, together $-0.304$. Training now *raises* the scores of A.

Two details cause bugs in practice:

- The correction is for training only. When you serve, use the plain score.
- $q_j$ must be fresh. For a new hit with an old, tiny share, $-\ln q_j$ is very large. As a wrong answer it then looks far too strong, and it is pushed down hard in everybody else's row.

The function `batch_loss` in the lab returns this loss and its gradients, so you can check the numbers above.

## 6. The second stage

The second stage sees the user and the item together, so it can use facts about the pair. Our lab uses a small logistic regression with four inputs:

```python
def features(world, user, items, user_vec, item_vec, rate):
    logit = np.log(rate[items] / (1 - rate[items]))
    return np.column_stack([np.ones(len(items)), item_vec[items] @ user_vec[user], logit,
                            world.follows[user, world.author[items]].astype(float)])
```

`rate` is how often the item is clicked in general. Only the last column is a pair fact.

At work this is often a model of boosted trees. LightGBM has one made for sorting lists:

```python
ranker = lightgbm.LGBMRanker(n_estimators=300)
ranker.fit(X, y, group=[500, 500, 320])     # rows per request, in the same order as X
```

`group` says which rows belong to the same page. The [documentation](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html) requires that these numbers add up to the number of rows (checked 23 December 2026). Mix up the order, and you get a bad model without an error message.

**A leak to avoid.** The first-stage score is an input to the second stage. If the vectors were built from the same clicks that the second stage trains on, the score already contains the answer. In the lab, `prepare` uses the first half of the log for the vectors and the second half for the ranker. (Lesson 4.3, Splits and leakage.) In a real system, split by time: vectors from older clicks, ranker from newer ones.

### More than one goal

A click is one goal. The product also wants people to finish videos, like them, and not press "hide". So the second stage predicts several chances, and a formula joins them. The weights here are examples:

$$
\text{value} = 1 \cdot P(\text{finish}) + 3 \cdot P(\text{like}) - 20 \cdot P(\text{hide})
$$

| Video | Finish | Like | Hide | Value |
|---|---|---|---|---|
| A | 0.30 | 0.02 | 0.010 | $0.30 + 0.06 - 0.20 = 0.16$ |
| B | 0.25 | 0.04 | 0.002 | $0.25 + 0.12 - 0.04 = 0.33$ |

A is finished more often, and B wins. The weights say that one "hide" cancels 20 finished videos. That is a decision about the product, so its owner sets it, and a live test checks it. Because the chances are multiplied and added, each one must be true as a number, not only in order ([lesson 11.13](13-design-fraud.md), section 11).

One network can predict all goals from shared layers. If the goals pull against each other, sharing hurts. [YouTube's ranking system](https://research.google/pubs/recommending-what-video-to-watch-next-a-multitask-ranking-system/) uses several shared parts, and each goal learns its own mix of them.

### A page is more than ten good items

Score each video alone, and a chess fan gets ten videos about the same opening. So choose one item at a time, and subtract for being like something already chosen:

$$
\lambda \cdot \text{score} - (1 - \lambda) \cdot \text{largest similarity to a chosen item}
$$

This is **maximal marginal relevance** ([Carbonell and Goldstein, 1998](https://www.cs.cmu.edu/~jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf)). Say a chess video is in first place and $\lambda = 0.7$. A second chess video has score 0.85 and similarity 0.95: $0.595 - 0.285 = 0.31$. A cooking video has 0.60 and 0.10: $0.42 - 0.03 = 0.39$. Cooking comes next. With $\lambda = 0.9$ it is 0.67 against 0.53, and chess wins. A plain rule such as "at most two by one author" is easier to explain. Try it first.

### When the second stage is a deep network

Trees are weak with columns that have millions of values, such as the video's id. Deep ranking models give each id a learned vector. [DLRM](https://arxiv.org/abs/1906.00091) compares these vectors by dot products, [DCN-V2](https://arxiv.org/abs/2008.13535) multiplies inputs with each other, and [SASRec](https://arxiv.org/abs/1808.09781) reads the last things a user did with attention ([lesson 6.6](../../06-llms-from-scratch/beginner/06-attention-by-hand.md)).

Start with trees and good pair facts. Go deeper when you have very many clicks, when trees have stopped improving, and when the network fits into the same 30 ms.

<details>
<summary>Go deeper: the three ideas, with a small sum</summary>

- **Compare the vectors.** [DLRM](https://arxiv.org/abs/1906.00091) takes dot products between them and feeds the results to a small network. The cost is memory: 100 million users with 64 numbers of 4 bytes are 25.6 GB.
- **Multiply the inputs.** A layer of [DCN-V2](https://arxiv.org/abs/2008.13535) computes $x_0 \odot (W x + b) + x$, where $\odot$ multiplies place by place. Take $x = x_0 = (2, 3)$, $b = 0$, and a $W$ that puts the second input in first place and 0 in the second. The result is $(2 \cdot 3 + 2,\ 0 + 3) = (8, 3)$. The product of the two inputs is now in the first number, without anyone writing that column by hand.
- **Read the history in order.** [SASRec](https://arxiv.org/abs/1808.09781) uses attention (lesson 6.6) over the last things a user did. A [2024 system](https://arxiv.org/abs/2402.17152) goes further and treats the whole history as one long sequence for a very large model.
</details>

### When a model writes the next item

A language model has a fixed list of tokens and writes the next one. We have ten million videos. Can a model *write* the next video?

**Why not one token for each video?** The last layer would need one row for each of ten million items: the 5.12 GB of section 4, inside the model. And a new video has no row.

**A name made of codes.** Turn the title and the picture into a vector. Find the nearest of 256 code vectors: that is the first code. Subtract it, and find the nearest of 256 others for the rest: the second code. Once more gives the third. This name is a **semantic ID**. Similar videos often share their first codes. Three codes give $256^3 = 16{,}777{,}216$ names from only $3 \times 256 = 768$ tokens. If two videos get the same name, a fourth code tells them apart.

**By hand,** with the chess and cooking numbers of section 4, and two levels of two codes:

| | Code 1 | Code 2 |
|---|---|---|
| First level | (0.9, 0.1) | (0.1, 0.9) |
| Second level | (0.1, 0.1) | (-0.1, -0.1) |

The video on openings is (0.8, 0.0). Its squared distances to the first codes are 0.02 and 1.30, so it gets code 1. The rest is $(0.8, 0.0) - (0.9, 0.1) = (-0.1, -0.1)$, which is exactly the second code 2. Its name is (1, 2).

A video on endgames, (0.95, 0.2), also gets first code 1. The rest is (0.05, 0.1), with squared distances 0.0025 and 0.0625, so its name is (1, 1). The pasta video, (0.0, 0.9), gets (2, 2). Both chess videos begin with 1.

**Write.** The user's history becomes a sequence of codes, and a transformer writes the next codes, one at a time. Keeping several beginnings alive (beam search, [lesson 6.11](../../06-llms-from-scratch/beginner/11-decoding.md)) gives a list of videos.

![Each video gets a name of codes once, and for each request a transformer writes the next name, which is looked up in the catalogue](../images/generative-recommender.svg)

Nothing is searched here: the model writes a name, and the catalogue only says whether it exists.

**What it changes.** In [TIGER](https://arxiv.org/abs/2305.05065) (2023) this is a new first stage, and a second stage can still follow. [OneRec](https://arxiv.org/abs/2502.18965) (2025) goes further: one model writes a whole session of videos, and no separate stage is left. [Its authors report](https://arxiv.org/abs/2506.13695) that it handles 25% of the requests in the Kuaishou apps. YouTube's [PLUM](https://arxiv.org/abs/2510.07784) (2025) starts from a pretrained language model, and was tested live as one more source of candidates.

**What it costs.**

- The model can write a name that belongs to no video. TIGER reports about 0.1% to 1.6% such names in its top 10. So check every name against the catalogue.
- Rules such as "not blocked" must still be applied, after the writing.
- Each request takes several steps of a transformer, which usually means GPUs, and training needs very many clicks.

For the page of this lesson, test it first as one more source (section 7).

## 7. More than one source

Each source is blind in its own way, so real systems join several cheap ones:

| Source | Finds what the others miss |
|---|---|
| Vectors | items like the ones you clicked |
| Followed authors | items you asked for |
| New this hour | items without clicks |
| Popular in your country | something decent for a user we know nothing about |

How should 500 places be shared out? If you add a source on top, you mostly measure the effect of more candidates. Compare **at the same total**: 500 from vectors, against 250 and 250. The lab does this in the line called "half from followed authors".

Store the name of the source with each candidate. If a source breaks, the page may look normal, but the count per source will show it. If the vector search is down, the other sources still fill a page. [Lesson 11.7](../beginner/07-when-parts-fail.md) explains why such a spare must not depend on the part that failed.

## 8. The lab

In real data you never know every item that a user would have liked. So the lab makes up a world where the truth is known. There are 2,000 users, 5,000 items and 100 authors. Each user has a hidden taste, each item a hidden topic and quality, and each user follows about 5 authors. A formula turns these into a true chance that the user likes the item. Each user has seen 400 random items, and the clicks are drawn from those true chances. The system gets only the clicks and the list of followed authors.

> Run it yourself: `python code/ranking_lab.py`

The test takes the 10 best unseen items for each user, by the true chance, and calls them wanted. It reports four numbers: how many are among the candidates, how many are on the page, the sum of the true chances on the page, and the length of the page. Every line is computed in five different worlds. The range runs from the lowest to the highest.

**Popular items and first stage only.** These are the baselines. If two stages do not clearly beat both, the second stage is not worth its cost. With few clicks for each user, the vectors are mostly noise, and popularity may even beat them.

**20 to 500 candidates.** Look at the two "wanted" numbers side by side. Recall must go up with more candidates, because each longer list contains the shorter one. The page may stop improving much earlier. Choose the place where it flattens. If the page is still improving at 500, the first stage is the weak part.

**A perfect second stage.** This line uses the true chances to sort the same candidates. Its gap to the real second stage is what better ranking could still gain. Its gap to 10 is what only a better first stage could gain.

**The second stage on every item.** This is the slow design from the start. If two stages come close to it, the shortcut costs little. If not, the first stage throws away too much.

**What the lab cannot tell you.** Its log comes from random pages, and every shown item was looked at. On real pages, readers may never look at the lower places. That is the subject of the next lesson.

## 9. Where it breaks

### Rules that run last

Every product has rules: hide what the user already bought, what is not sold in this country, what a blocked author wrote.

The easy place to put them is at the end: take the finished ten and remove what is not allowed. Suppose a rule hits 40% of items. On average 6 of 10 survive. If each item is hit independently, a full page of 10 survives with a chance of $0.6^{10} = 0.006$, which is less than 1 page in 100.

The better place is the first stage: search only among the allowed items. This is the filter problem of lesson 7.12, and [lesson 11.19](19-design-company-search.md) returns to it with permissions. If some rules can only run late, run them on all 500 scored candidates and cut to ten afterwards.

The measurement is the more dangerous part. If the offline score is computed on the list that leaves the model, it describes a page that nobody saw. **Score the list that the user sees.** The lab's last two lines apply such a rule late and early.

### Two versions that do not fit

User vectors and item vectors only make sense together. Train again, and the first number may no longer mean chess. If the new user model goes live while the index still holds the old item vectors, every dot product is meaningless. Nothing crashes. Give both the same version number and refuse to serve if the numbers differ.

### The item nobody has clicked

A new item has no clicks, so factorized vectors cannot find it. It is not shown, so it gets no clicks. Two towers help, because a title is enough to make a vector. So does a separate source of new items. YouTube also trains on videos watched on other sites, not only on what its own system recommended. Otherwise, the paper says, new content could hardly surface.

### A better score and no better product

The same paper says that live results do not always agree with offline experiments, and that the live test decides. See lesson 4.28 (Designing an A/B test).

## 10. When one stage is enough

Two stages mean two models, an index and version numbers. Do the sum first. Scoring 3,000 products takes 60 ms, or 6 ms with a model ten times cheaper. That shop needs no first stage.

| Situation | Design |
|---|---|
| A few thousand items | one cheap model on every item |
| Many items, the same list for everybody | sort at night, store the list |
| Many items, a personal list, hours old is fine | two stages at night, store each user's list |
| Many items, and the last click matters | two stages during the request |

The third row is cheap and often forgotten. See lesson 10.20 (A list or a service?).

## Exercises

**1. The time budget.** A new second-stage model needs 50 microseconds per item, and 30 ms are left. How many candidates can it score? The old model takes 20 microseconds and 1,000 candidates. The first stage finds 7.4 of 10 wanted items at 1,000 and 7.1 at 600. The old model brings 80% of the found ones to the page. What share must the new one bring to be at least as good?

<details>
<summary>Answer</summary>

30 ms / 50 μs = 600 candidates. The old design brings 7.4 × 0.8 = 5.92 items to the page. The new one needs 5.92 / 7.1 = 0.834, so at least 83.4%. It also uses 30 ms of work in place of 20.
</details>

**2. The loss by hand.** Swap the click shares in section 5: A gets 10% and B gets 40%. What is the corrected chance of the right item for user 1? Is A now pushed up or down in total?

<details>
<summary>Answer</summary>

A becomes 2.0 + 2.303 = 4.303 and B becomes 1.0 + 0.916 = 1.916. The difference is 2.386, so the chance of A for user 1 is 1 / (1 + e^-2.386) = 0.916. For user 2, A is 3.803 and B is 1.916, a difference of 1.886, so A gets 0.868. The pushes are 0.916 - 1 = -0.084 and +0.868, together +0.784. That is more than without the correction (+0.354), and it is right: A is rare in batches, so each time it appears as a wrong answer it stands for many times when it did not.
</details>

**3. Which stage?** For one system you measure 9.1 of 10 wanted items among the candidates and 4.0 on the page. For another one, 4.4 and 4.0. Where do you work in each case?

<details>
<summary>Answer</summary>

First system: the second stage brings only 4.0 / 9.1 = 44% of what it was given. Work there. Second system: the second stage brings 91% of what it got, and even a perfect one could add only 0.4. Work on the first stage: more candidates, another source, better vectors.
</details>

**4. Use the loss.** Replace `factorize` in the lab by vectors trained with `batch_loss` and gradient descent, with and without `item_share`. Report recall for the 500 most clicked items and for the rest separately. What do you expect?

<details>
<summary>Answer</summary>

Without the correction, popular items are held down, so their recall should suffer most. If both versions give the same candidates, look for a bug. If the difference is smaller than the spread between seeds, say that you saw no effect.
</details>

## Check yourself

<details>
<summary>The second stage gets a much better model, and the page hardly changes. What do you check first?</summary>

Recall of the first stage. If the wanted items are not among the candidates, no model can show them. Then check whether a later rule changes the page.
</details>

## Summary

- A good model on ten million items is too slow. A cheap stage picks hundreds, and a costly stage sorts them.
- The first stage sets the ceiling. Measure recall of the candidates and quality of the page as two numbers.
- One vector per user and one per item makes the first stage fast, and blind to facts about pairs.
- With batch items as wrong answers, subtract the logarithm of each item's click share, or popular items are pushed down.
- A generative recommender gives each item a name of a few codes and writes the next name. Test it as one more source first.
- Apply rules before the cut, and score the page that the user sees.

**Next: [11.11 Learning from Clicks](11-learning-from-clicks.md).** Clicks also depend on the place on the page. A system that ignores this learns to admire its own choices.

## Further reading

- Covington, Adams and Sargin, [*Deep Neural Networks for YouTube Recommendations*](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) (2016). Read sections 2 and 3.4 first.
- Yi and others, [*Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/) (2019). Two towers and the correction.
