# 7.13 Hybrid Search and Reranking

In lesson 7.7 we compared two searches on 225 questions. For 33 of them, BM25 had nothing relevant in its top 10. LSA also failed on 33, but not the same 33. **Each one rescued 11 questions that the other lost.**

So both searches fail on $33 - 11 = 22$ questions. If someone could always tell us which of the two to trust, only 22 questions would come back empty, not 33. Nobody can. But we can run both and join the lists. This is called **hybrid search**.

Then we let a slower, smarter model sort the top of the joined list. This is called **reranking**.

By the end you will be able to:

- explain why you cannot add a BM25 score to a cosine
- join two rankings by hand and in code, in two ways
- explain why a cross-encoder is more accurate than an embedding, and why it is slow
- decide how many results to rerank from a time budget
- test the whole chain fairly

**You need:** lessons 7.6 and 7.7. **Time:** about 2 hours with the lab.

The code is [`code/hybrid_lab.py`](../code/hybrid_lab.py). **It has not been run yet, so this lesson has no results from it.** Numbers for BM25 and LSA come from lessons 7.6 and 7.7. Everything else is worked by hand, or comes from a linked source.

## 1. Why not just add the scores?

BM25 gives each paper a score. The embedding gives each paper a cosine. Add them and sort.

Take four papers with made-up but realistic scores:

| Paper | BM25 | Cosine | Sum |
|---|---|---|---|
| A | 23.0 | 0.61 | 23.61 |
| B | 14.0 | 0.71 | 14.71 |
| C | 11.0 | not found | 11.00 |
| D | not found | 0.69 | 0.69 |

The order is A, B, C, D. That is exactly the BM25 order. The embedding liked B and D best, and it changed nothing.

The reason is the size of the numbers. A cosine never goes above 1. A BM25 score has no fixed top. In lesson 7.6 the best match for question 1 scored 23.07. A gap of 0.1 is large for a cosine and nothing for BM25.

You might multiply the cosine by 20. That may fix this question and break the next one. A question with eight rare words adds up eight large parts in BM25. A question with two common words adds up two small ones. **There is no single exchange rate between the two scores.**

There are two ways out: keep only the positions, or rescale the scores for each question.

## 2. Reciprocal rank fusion

**Reciprocal rank fusion**, or **RRF**, uses only the position of each paper in each list. Let $r_i(d)$ be the position of paper $d$ in list $i$, where the best paper has position 1. Then

$$
\text{RRF}(d) = \sum_{i} \frac{1}{k + r_i(d)}
$$

The sum runs over the lists that contain $d$. A list without $d$ adds nothing. The number $k$ is a constant, usually 60. Position 1 in BM25 and position 1 in an embedding search are now worth the same, so the problem of section 1 is gone.

### Work one out by hand

BM25 returns papers 7, 3, 5, 1. The embedding returns 3, 9, 7, 2. With $k = 60$:

| Paper | From BM25 | From the embedding | Total |
|---|---|---|---|
| 3 | 1/62 | 1/61 | 0.0325 |
| 7 | 1/61 | 1/63 | 0.0323 |
| 9 | | 1/62 | 0.0161 |
| 5 | 1/63 | | 0.0159 |
| 1 | 1/64 | | 0.0156 |
| 2 | | 1/64 | 0.0156 |

Paper 3 wins. The two papers that appear in both lists have about double the score of the rest.

That is the idea of RRF in one line: **papers that both searches like go to the top.**

### What does k do?

Look at the gap between first and second place. With $k = 0$, first place is worth 1 and second place 0.5. With $k = 60$ they are worth 1/61 and 1/62, a difference of under 2%. A large $k$ says: being near the top matters, being exactly first does not.

We can say this more precisely. Take paper X, which is first in one list and missing from the other. Take paper Y, which is at position $r$ in both lists. When does Y beat X?

$$
\frac{2}{k + r} > \frac{1}{k + 1}
$$

Multiply both sides by $(k + r)(k + 1)$, which is positive:

$$
2(k + 1) > k + r \quad\Rightarrow\quad r < k + 2
$$

With $k = 60$, a paper at position 61 in *both* lists beats a paper that is *first* in only one. That is both the strength and the weakness of RRF:

- **Strength.** One search with a silly favourite cannot push it to the top alone.
- **Weakness.** Say a user types `ERR-4012`. BM25 finds the one right page and puts it first. The embedding does not find it at all. Now every page in the top 61 of both lists moves ahead of it.

So if exact codes matter to your users, test some questions with codes separately. A smaller $k$ trusts first places more: with $k = 1$, Y wins only from position 1 or 2.

Where does 60 come from? The [paper that introduced RRF](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) (2009) tried values from 0 to 500 on one collection. It reports that 60 was near the best, and "that the choice was not critical". A [later study](https://arxiv.org/abs/2210.11934) of keyword plus embedding search disagrees. It found RRF to be sensitive to its parameters. So start with 60, but do not treat it as a law. (Both read in December 2026.)

### The code

```python
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for place, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + place)
    return sorted(scores, key=scores.get, reverse=True)
```

It takes any number of lists, not only two. Python's sort keeps tied items in their old order, so on a tie the paper seen first stays ahead. Papers 1 and 2 above are such a tie.

## 3. Weighted fusion

RRF throws information away. If BM25 gives 23 to the first paper and 9 to the second, RRF sees only "first" and "second".

**Weighted fusion** keeps the scores, but rescales them for each question. Let $s$ be a score, and let $s_{min}$ and $s_{max}$ be the lowest and highest scores in that list:

$$
\hat{s} = \frac{s - s_{min}}{s_{max} - s_{min}}
$$

The best paper in each list now has 1 and the last has 0. This is called **min-max scaling**. Then we mix, with a weight $w$ between 0 and 1:

$$
\text{score}(d) = w\,\hat{s}_{\text{BM25}}(d) + (1 - w)\,\hat{s}_{\text{vector}}(d)
$$

A paper that is missing from a list gets 0 there.

**By hand**, with the four papers of section 1 and $w = 0.5$. For BM25, the lowest is 11 and the highest is 23, so B becomes $(14 - 11)/12 = 0.25$. For the cosine, the lowest is 0.61 and the highest is 0.71, so D becomes $(0.69 - 0.61)/0.10 = 0.8$.

| Paper | BM25 | Cosine | Mix |
|---|---|---|---|
| B | 0.25 | 1.0 | **0.625** |
| A | 1.0 | 0.0 | 0.500 |
| D | 0.0 | 0.8 | 0.400 |
| C | 0.0 | 0.0 | 0.000 |

Now both searches have a say. B wins, because both of them found it and the embedding put it first.

There are two things to watch:

- **The scale depends on the list.** Fetch 100 papers instead of 10 and the lowest score changes, so every rescaled score changes too.
- **The best paper always gets 1.** Even if the whole list is rubbish, its first paper looks perfect after scaling.

And there is a setting to choose, which takes labelled questions. The later study above found that weighted fusion did better than RRF, and that a small set of labelled questions was enough to tune it. So the choice is simple:

| You have | Use |
|---|---|
| No labelled questions | RRF. There is nothing you must tune |
| Labelled questions | Try both. Pick $w$ on one part, report on another |

### A third list: learned keywords

BM25 only matches words that are really there. Ask for "car insurance", and a passage about "vehicle cover" gets zero. An embedding can match it, but may miss an exact code. **SPLADE** sits between the two. A small transformer gives a text a weight for *every* word in its vocabulary, also for words the text does not contain. Nearly all weights are zero, so the result fits the same kind of index as BM25. This is called **learned sparse** search.

For each token $i$ of the text, the model scores how well vocabulary word $j$ would fit there, $w_{ij}$. The weight of word $j$ keeps the best score, drops negative ones, and flattens large ones:

$$
w_j = \max_i \, \ln\left(1 + \max(0, w_{ij})\right)
$$

**By hand**, with invented scores. The passage is "vehicle cover". For the word "car", its two tokens give 3.0 and -0.5. The weight is $\ln(1 + 3.0) = 1.39$. For "insurance" they give 0.2 and 1.2, so $\ln 2.2 = 0.79$. The question has a weight of 1.0 for "car" and 0.5 for "insurance". Multiply and add:

$$
1.0 \times 1.39 + 0.5 \times 0.79 = 1.78
$$

BM25 gave this passage 0. And you can still read *why* it matched, word by word, which an embedding does not show.

**Does it help?** On a large set of web questions, the [SPLADE v2 paper](https://arxiv.org/abs/2109.10086) (2021) gives an MRR@10 of 0.184 for BM25 and 0.368 for its best model. The best dense model in the same table had 0.370. (MRR averages one divided by the place of the first right result.) These models were trained on that kind of question, and BM25 was not.

**The price.** A model must read every document once, and normally every question too. Added words make the index longer. And it learned its words from its training texts, so your product codes and your language may be new to it. Check the licence as well: [`splade-v3`](https://huggingface.co/naver/splade-v3) forbids commercial use (checked 23 December 2026).

The `sentence-transformers` library has a [`SparseEncoder`](https://www.sbert.net/examples/sparse_encoder/applications/computing_embeddings/README.html) class for such models. Treat the result as one more list. It can replace BM25 or join it in `rrf`, and the test in section 6 decides.

## 4. A model that reads both texts

Think about what an embedding has to do. It turns a paper into one short list of numbers **before anyone has asked a question**. Later, all we do is compare two lists of numbers. A model used this way is called a **bi-encoder**, because the two texts are encoded apart.

A **cross-encoder** does the opposite. It puts the question and the passage into one input:

```text
[CLS] what is the lift of a thin wing? [SEP] we study the lift of ... [SEP]
```

In every layer, each word of the question can look at each word of the passage. "lift" in the question can find "lift" in the passage and check that it belongs to "thin wing" and not to "helicopter". The output is one number: how well the passage fits the question.

### The model

A cross-encoder is trained on questions with right and wrong passages. It learns to give the right ones a higher number. The hard negatives of lesson 7.7 matter here as well.

We will not train one. We use [`ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), a small open model with 6 layers and an Apache 2.0 licence. It was trained on MS MARCO, a large set of web search questions. That matters: our papers are about aircraft, not web pages.

### Why it is slow

With a bi-encoder, all the hard work on the papers is done once. For a new question you run the model once, for the question, and then compare numbers.

With a cross-encoder nothing can be prepared, because the input contains the question. **Every passage needs a full run of the model, for every question.**

The model card gives a speed of 1,800 passages per second on a V100, an older data centre GPU (checked December 2026). Let us use that to work out the time for one question:

| Passages to read | Time |
|---|---|
| 20 | 20/1,800 = 11 ms |
| 50 | 28 ms |
| 100 | 56 ms |
| 1,400 (all of Cranfield) | 0.8 s |
| 1,000,000 | 556 s, over 9 minutes |

Your speed depends on the hardware and on the length of the passages. But the shape stays the same: the time grows in step with the number of passages.

So nobody reranks everything. We use the cheap searches to make a **shortlist**, and the cross-encoder reads only that.

![Search, fuse, rerank](../images/fusion.svg)

### The code

```python
def rerank(question, passages):
    if not passages:
        return []
    scores = reranker().predict([(question, p) for p in passages], show_progress_bar=False)
    return np.argsort(-np.asarray(scores), kind="stable").tolist()
```

`reranker()` loads the model once and keeps it. The function returns positions, not texts, so you can still tell which paper each one was:

```python
order = rerank(question, [docs[d] for d in shortlist])
final = [shortlist[i] for i in order]
```

The model comes from the `sentence-transformers` library. Its raw scores can be negative, and they are not probabilities. For sorting, that does not matter.

## 5. How many should you rerank?

Call the length of the shortlist $n$. Three things change when $n$ grows.

**1. The ceiling rises.** The reranker can only move papers that are in the shortlist. So the share of relevant papers it can place in the top 10 is never higher than the share that is in the shortlist.

We already know some of these ceilings from lesson 7.7:

| Search | Recall@10 | Recall@100 |
|---|---|---|
| BM25 | 0.367 | 0.696 |
| LSA | 0.419 | 0.781 |

Take LSA alone. A perfect reranker on its top 100 could raise recall@10 from 0.419 to at most 0.781. The other 22% of the relevant papers are not in the list.

The ceiling also works for one question. Say 4 papers are relevant and 3 are in the shortlist. A perfect reranker puts those 3 at positions 1, 2 and 3. Using nDCG from lesson 7.6:

$$
\frac{1 + 0.631 + 0.5}{1 + 0.631 + 0.5 + 0.431} = \frac{2.131}{2.562} = 0.83
$$

If you measure 0.80 on this question, a better reranker is not what you need. You need a better shortlist.

**2. The time rises**, in step with $n$.

**3. The chances to be wrong rise.** Each extra passage is one more text that the reranker might love by mistake. [Drowning in Documents](https://arxiv.org/abs/2411.11767) (2024) tested this. The rerankers helped at first, then the gain shrank as the list grew, and past some point quality could fall.

So work backwards from your time budget. Suppose you may spend 100 ms on reranking, and you *measured* 400 passages per second on your own machine (an example value). Then $n$ can be at most $0.1 \times 400 = 40$. Test that and a few smaller values, and keep the smallest $n$ that you cannot tell apart from the best.

## 6. The experiment

We use Cranfield again, with the same 225 questions. The lab compares:

1. **Three searches alone:** BM25, LSA, and the pretrained embedding model `all-MiniLM-L6-v2`. The first two must repeat the known nDCG@10 of 0.349 and 0.403. If they do not, stop there.
2. **Three pairs, fused.** RRF with $k = 60$, and weighted fusion. Each search gives its top 100.
3. **Reranking** the top 20, 50 and 100. The shortlist is always BM25 plus MiniLM, joined with RRF. We fixed this before any run, so we cannot pick the shortlist that happens to look best.
4. **The ceiling** for each shortlist length: the nDCG@10 of a perfect reranker.

For each step the lab prints nDCG@10 and the time for one question. It times questions one at a time, after a warm-up, and prints the median and the 95th percentile. The slowest 5% of questions take longer than that second number.

**Keeping it honest.** RRF and the reranker have no settings that we tune. The weight $w$ does, and we try 11 values. In lesson 7.7 we saw that neighbouring questions often share a relevant paper. So we cut the questions into 5 blocks of neighbours. For each block, $w$ is chosen on the other four.

**Ranges.** Every comparison gets a 95% bootstrap range on the difference, question by question (lesson 7.6). Neighbouring questions are not fully independent, so doubt a range that only just misses zero.

> Run it yourself: `cd 07-llm-applications/code && python hybrid_lab.py path/to/cranfield-trec-dataset`

### How to read the result

Decide this before you see the numbers:

| If you see | It means |
|---|---|
| Fusion beats **both** its parts, and both ranges are above zero | The searches complete each other. Use hybrid search |
| Fusion beats the weaker part only | The better search alone is as good, and simpler |
| Fusion is **below** its better part | The weaker list is pulling it down. Try a weight, or drop that search |
| The range for weighted against RRF includes zero | You cannot tell. Keep RRF: nothing to tune |
| Reranking helps at 20 and no more at 100 | Use 20. You save most of the time |
| Reranking gets **worse** with a longer list | The model is misled by papers it was not trained for. Use a shorter list or another model |
| Reranking does not help at all | Our papers are too far from its web search training. Leave it out |

Every row can really happen. Look at a published test on 18 datasets, the [BEIR paper](https://arxiv.org/abs/2104.08663) (table 2, checked December 2026). A cross-encoder with the same size and design as ours sorted the top 100 of BM25. It beat BM25 alone on 16 of the 18. On HotpotQA, nDCG@10 went from 0.603 to 0.707. On Touché-2020, a set of arguments on debate topics, it fell from 0.367 to 0.271.

So a reranker is a good bet, but a bet. Cranfield is not one of those 18 sets. Only a run can tell.

## 7. Where it breaks

### The paper never made the shortlist

This is the failure you cannot see from the outside. The reranker sorts what it gets, and the final list looks fine. The best paper was at position 140, so nobody read it.

Question 35 from lesson 7.6 is a good example. One of its three relevant papers was at position 560 for BM25. A top 100 from BM25 does not contain it, however good the reranker is. LSA had the same three papers at 11, 39 and 53, so a second search *can* repair this one.

The last part of the lab counts the questions that lose a relevant paper this way, and prints one. When a user reports a bad answer, check in this order:

1. Is the right passage in the index at all? (If not: lesson 7.8.)
2. Is it in the shortlist? (If not: a better search, a longer list, or lesson 7.14.)
3. Is it in the final few? (If not: the reranker.)

### Other things that go wrong

**1. Two searches that make the same mistakes.** Fusion lives from difference. Two embedding models trained on similar data may miss the same papers. Count the rescues in both directions first, as in 7.7.

**2. Long passages are cut.** Our cross-encoder reads at most 512 tokens, for the question and passage together. The rest is dropped without an error. This is one more reason to rerank chunks and not whole documents.

**3. Filters on one side only.** If a user may not see a document, *both* searches must know. Filter only the vector search, and BM25 will bring the secret page back in through fusion.

## 8. In production

Search tools have fusion built in. Read the defaults, because they differ (checked December 2026):

| Tool | Default |
|---|---|
| [Elasticsearch](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) RRF | $k = 60$ |
| [Qdrant](https://qdrant.tech/documentation/concepts/hybrid-queries/) RRF | $k = 2$, and positions start at 0 |

Because Qdrant counts from 0, its first place is worth $1/2$ and its second $1/3$. In our formula, which counts from 1, that is $k = 1$. By the rule in section 2, that is a very different fusion from $k = 60$. If you move from one tool to the other and do not set $k$, your results change.

In Elasticsearch, check `rank_window_size` as well. It sets how many results each search hands to the fusion, and by default it is the number of results you ask for. Ask for 10, and a paper at position 11 in both lists is lost.

So start with one search and a test set. Add fusion, then a reranker, one at a time. Measure quality **and** time after each, and keep only the steps that earned their place.

## Exercises

**1. By hand.** List 1 is A, B, C. List 2 is C, D, A. Work out the RRF order with $k = 60$. (Answer: A gets 1/61 + 1/63 and C gets 1/63 + 1/61, so they tie. B and D get 1/62 each and tie too. Our code puts A first and B third, because it saw them first.)

**2. The cost of agreement.** Paper X is first in one list and missing in the other. Paper Y is at position 10 in both. Who wins with $k = 60$? With $k = 5$? (Answer: Y wins when $r < k + 2$. With 60, that is $10 < 62$, so Y. With 5, $10 < 7$ is false, so X.)

**3. A time budget.** Your reranker reads 250 passages per second and you may spend 200 ms. How long can the shortlist be? (Answer: 50 passages.)

**4. The ceiling.** A question has 2 relevant papers and one is in the shortlist. What is the best possible nDCG@10? (Answer: $1/1.631 = 0.61$.)

**5. Harder.** `rrf` takes any number of lists. Fuse BM25, LSA and MiniLM together. Compare with the best pair, and give a range. Be careful: which questions did you use to decide which pair is best?

## Check yourself

<details>
<summary>Why can you not add a BM25 score to a cosine?</summary>

They have different sizes. BM25 has no fixed top and changes with the question. A cosine is at most 1. The larger one decides the order alone.
</details>

<details>
<summary>Why can a cross-encoder not prepare its work in advance?</summary>

Its input contains the question, so nothing can be computed before the question arrives. A bi-encoder embeds the documents without the question.
</details>

<details>
<summary>Your shortlist has recall@50 of 0.60. Your boss wants recall@10 of 0.75. Will a better reranker help?</summary>

No. It can only sort what is in the list, so 0.60 is the limit. You need a longer or better shortlist.
</details>

<details>
<summary>A teammate shows that reranking lifts quality. What else do you ask for?</summary>

The time for one question, the range on the gain, and whether the length of the list was picked on the same questions.
</details>

## Summary

- BM25 and embeddings fail on different questions. In lesson 7.7, each rescued 11 that the other lost.
- Raw scores cannot be added. Use positions (RRF), or rescale for each question and mix with a weight.
- With $k = 60$, RRF rewards agreement strongly. A paper at position 61 in both lists beats a first place in one list.
- A cross-encoder reads the question and passage together. It cannot prepare anything, so its time grows with every passage.
- A reranker cannot find what the shortlist missed. Work out the ceiling before you tune it.
- In a published test, reranking helped on most datasets and hurt on a few. Measure on yours.

**Next: [7.14 Hard Questions](14-hard-questions.md).** Some questions fail with any ranking, because no single search can find the answer. We rewrite them, split them, and ask when a graph is worth its price.

## Further reading

- Cormack, Clarke and Büttcher, [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) (2009). Two pages, easy to read.
- Bruch, Gai and Ingber, [An Analysis of Fusion Functions for Hybrid Retrieval](https://arxiv.org/abs/2210.11934) (2022). The case for weighted fusion.
- Thakur et al., [BEIR](https://arxiv.org/abs/2104.08663) (2021). Ten kinds of search on 18 datasets.
- Jacob et al., [Drowning in Documents](https://arxiv.org/abs/2411.11767) (2024). What happens when rerankers read too much.
- The [`sentence-transformers` guide to cross-encoders](https://sbert.net/docs/cross_encoder/usage/usage.html).
