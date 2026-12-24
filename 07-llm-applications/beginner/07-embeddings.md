# 7.7 Embeddings: Search by Meaning

In lesson 7.6, BM25 could not connect "acoustic" with "sound". It compares spelling, not meaning. In this lesson we turn each text into a list of numbers, so that texts about the same thing get similar lists. Then we search by comparing the numbers. That list is called an **embedding**.

Most tutorials call a ready-made model here and move on. We will build one first, because then you will know why these models fail and how to fix them.

By the end you will be able to:

- explain what an embedding is, and why cosine similarity is used
- build a working embedding with nothing but a word table and SVD
- derive the contrastive loss, the loss behind modern embedding models, and train with it (optional, section 3)
- say what data leakage is, and split your data so that it does not happen
- choose and check a pretrained model

**You need:** lesson 7.6, matrix multiplication (lesson [2.3](../../02-maths-for-ml/beginner/03-matrices-as-maps.md)), and softmax from lesson 7.3 for the optional parts. **Time:** about 3 hours with the lab.

Every number here comes from running [`code/embeddings_lab.py`](../code/embeddings_lab.py), or small checks built on it. The one exception is WordLlama in section 6, which uses `pretrained_compare.py`. The lab uses only NumPy, needs no GPU, and takes about a minute.

```bash
python code/embeddings_lab.py path/to/cranfield-trec-dataset
```

## 1. Text as a point in space

You already know one way to turn text into numbers. Make a long list with one slot for every word. Fill a slot when its word is in the text, using IDF so rare words get bigger values. Our papers have 4,538 different words that appear in at least two documents, so every text becomes 4,538 numbers. Nearly all are zero, so this is called a **sparse** vector.

To compare two texts we use **cosine similarity**, the cosine of the angle between their vectors:

$$
\cos(u, v) = \frac{u \cdot v}{\|u\|\,\|v\|}
$$

Same direction gives 1. Nothing in common gives 0. We divide by the lengths because a long text and a short text on the same subject should still match.

A trick used everywhere: scale every vector to length 1 once, at the start. After that, cosine is just a dot product, and comparing one question with every document is a single matrix multiplication.

On our 225 questions, sparse vectors with cosine score 0.329 nDCG@10. BM25 scored 0.349. So far we have gained nothing, and the reason is simple. "Acoustic" and "sound" are different slots. A text that uses one and a text that uses the other still have nothing in common.

We need slots that stand for *topics*, not words.

## 2. The first real embedding: LSA

Here is an old idea that still works. Papers that say "acoustic" also tend to say "noise", "waves" and "propagation". So do papers that say "sound". The words around them overlap, even when the two words never meet.

Put all our document vectors in one big table $X$, with 1,400 rows (papers) and 4,538 columns (words). Then use **SVD** (singular value decomposition) to split it into three parts:

$$
X \approx U_k\,\Sigma_k\,V_k^\top
$$

You can read $V_k$ as a list of $k$ patterns. Each pattern is a mix of words that often appear together. SVD finds the $k$ patterns that rebuild the table with the smallest error, so words used in the same papers end up sharing patterns.

To embed a text, multiply its long vector by $V_k$. Now 4,538 numbers become 128:

```python
Vt = np.linalg.svd(X, full_matrices=False)[2]
W  = Vt[:128].T                 # 4,538 x 128
doc_vectors   = unit(X @ W)     # unit() scales each row to length 1
query_vectors = unit(Q @ W)
```

This is called **LSA** (latent semantic analysis), published in 1990. No neural network, no training loop.

| Method | Recall@10 | MRR@10 | nDCG@10 | Recall@100 |
|---|---|---|---|---|
| BM25 | 0.367 | 0.494 | 0.349 | 0.696 |
| **LSA, 128 numbers** | **0.419** | **0.548** | **0.403** | **0.781** |

LSA beats BM25 by 0.054 nDCG@10. The bootstrap range is +0.032 to +0.076, so this is not luck. (We explained the bootstrap in lesson 7.6.)

Now look at question 35, the acoustic one. BM25 ranked its three relevant papers 53rd, 77th and 560th. LSA ranks them 11th, 39th and 53rd. That is much better, though still outside the top 10.

### How many numbers?

| Size | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| nDCG@10 | 0.320 | 0.380 | 0.403 | 0.402 | 0.380 |

Too few, and different topics get squashed together. Too many, and the patterns start copying the original words, so we drift back towards plain word matching. **The squeeze is what creates the meaning.** With no pressure to share slots, "acoustic" and "sound" never have to.

### It did not replace BM25

LSA wins on average, but look at each question. BM25 finds nothing relevant for 33 questions. LSA also finds nothing for 33 questions, and they are not the same ones. LSA rescues 11 that BM25 lost, and loses 11 that BM25 had.

One it loses is question 187, about "the buckling of circular-cylindrical shells under bending". Our reading is that the question needs exact terms, and LSA has blurred them into the general idea of shells and buckling.

The two methods make different mistakes. That is why real systems run both, which is lesson 7.13.

## 3. Learning from pairs (optional)

> Optional, go deeper: how embedding models are trained. You can skip sections 3 and 4 now. Lesson 7.22 needs section 3.

LSA was never told what we want. It only rebuilds a table. Modern embedding models are trained on the goal itself: **texts that belong together should be close, and everything else should be far.**

For that we need pairs that belong together. We do not need people to label them. Every paper has a title and a body, so take the title as a pretend question and the body as its answer. That gives us 1,398 pairs for free. Real models use the same trick at a huge scale, with things like questions and accepted answers, or titles and articles.

Our model stays as small as possible: one table $W$, with a row of 128 numbers for each word. A text's embedding is the weighted sum of its word rows, scaled to length 1. A real model puts a transformer in the middle, so each word's numbers also depend on the words around it. The training method is the same.

### The loss

Take a batch of $n$ pairs. Title $i$ should match body $i$. The other $n - 1$ bodies in the batch act as wrong answers. These are called **in-batch negatives**, and they cost nothing, because we have embedded those bodies anyway.

So each title faces a multiple-choice question: which of these $n$ bodies is mine? We already know how to train on multiple choice. Use softmax and cross-entropy. Let $s_{ij}$ be the cosine between title $i$ and body $j$:

$$
\mathcal{L}_i = -\ln \frac{\exp(s_{ii}/\tau)}{\sum_{j=1}^{n} \exp(s_{ij}/\tau)}
$$

This is called **InfoNCE**, or contrastive loss. The letter $\tau$ (tau) is the **temperature**.

### Why we need a temperature

A cosine can never go above 1. Suppose the right body scores 0.8 and two wrong ones score 0.6 and 0.1. That is a good result. Watch what softmax makes of it:

| Temperature | Chance given to the right body | Loss |
|---|---|---|
| 1 | 0.43 | 0.84 |
| 0.1 | 0.88 | 0.13 |
| 0.05 | 0.98 | 0.02 |

At $\tau = 1$ the loss stays high however good the model is, because the scores are too close together. A small $\tau$ stretches the gaps. It also puts most of the push on the wrong answers that score highest, which are the ones worth fixing.

Too small is a problem as well. The model then obsesses over one or two hard cases, and some of those are not really wrong. Values from 0.01 to 0.1 are common. We use 0.05.

### The gradient

This part shows what training really does. Call the softmax output $p_{ij}$. For softmax with cross-entropy, the gradient with respect to each score is

$$
\frac{\partial \mathcal{L}_i}{\partial s_{ij}} = \frac{1}{\tau}\,(p_{ij} - y_{ij})
$$

where $y_{ij}$ is 1 for the right body and 0 for the others. Training moves *against* the gradient, so:

- **Right body:** $p_{ii} - 1$ is negative, so its score goes **up**. If $p_{ii}$ is already near 1, almost nothing happens.
- **Wrong body:** $p_{ij}$ is positive, so its score goes **down**. A wrong body with a high score is pushed hard. One the model already ignores is hardly touched.

So the model pulls true pairs together and spends its pushing on the most confusing wrong answers. You do not have to choose them. The softmax does it for you.

One more step. We scaled each vector to length 1, and the gradient must pass back through that. If $u = z / \|z\|$ and $g$ is the gradient at $u$, then

$$
\frac{\partial \mathcal{L}}{\partial z} = \frac{g - (g \cdot u)\,u}{\|z\|}
$$

The part we subtract is the part pointing along $u$. Moving that way changes only the length, and we throw the length away, so it cannot help.

Here is the core of the code:

```python
s = u @ v.T / tau                                  # every title against every body
p = np.exp(s - s.max(axis=1, keepdims=True))       # subtract the max so exp cannot overflow
p /= p.sum(axis=1, keepdims=True)
loss = -np.log(p[np.arange(n), np.arange(n)]).mean()

g = p.copy()
g[np.arange(n), np.arange(n)] -= 1                 # p - y
g /= n * tau
gu, gv = g @ v, g.T @ u                            # back to the two sets of vectors
gu = (gu - (gu * u).sum(1, keepdims=True) * u) / nu
gv = (gv - (gv * v).sum(1, keepdims=True) * v) / nv
grad_W = A.T @ gu + B.T @ gv
```

**Always check a gradient you wrote by hand.** Move one weight up a tiny bit, then down, and see how much the loss changes. We did this for 50 weights. The largest gap from our formula was less than one part in ten million, so the maths is right.

### Does it work?

![Similarity between 8 titles and 8 bodies, before and after training](../images/contrastive-before-after.svg)

Each row is a title and each column is a body. True pairs sit on the diagonal. After training, the diagonal is dark and the rest is pale. The loss fell from 2.10 to 0.07.

It looks perfect. Now test it on the 225 real questions:

| Method | nDCG@10 |
|---|---|
| Random start, no training | 0.152 |
| Random start, trained on pairs | 0.335 |
| BM25 | 0.349 |
| LSA | 0.403 |
| **LSA start, trained on pairs** | **0.429** |

Two lessons here.

**A low loss does not mean good search.** The model trained from random numbers solved its training task almost completely and still lost to BM25. The task was too easy. A title shares many words with its own body, so the model could win by matching words. It never had to learn that "acoustic" means "sound". A model learns only what its training task forces it to learn.

**The starting point matters more than the training.** Starting from LSA, the same five passes over the data reach 0.429. That beats plain LSA by 0.026 (range +0.014 to +0.039). This is the same reason nobody trains an embedding model from zero for one project. You start from a pretrained one and adjust it.

*An honest note: we tried three learning rates for the last row and kept the best one, judged on these same questions. So 0.429 is slightly generous. The next one up gave 0.424.*

## 4. Hard negatives (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Random wrong answers are easy. If the question is about wing flutter, a paper on rocket fuel teaches the model nothing. It needs wrong answers that *look* right. These are called **hard negatives**.

The usual recipe:

1. Run BM25 for each training question and take the top 30.
2. Remove the papers known to be relevant.
3. What is left looks right but is marked wrong. Add some to each batch.

There is a danger. Some of those papers *are* relevant, and nobody marked them. Remember document 486 from the last lesson: a very good match, labelled as wrong. Train on that and you teach the model a mistake. These are called **false negatives**.

The same thing can happen inside a batch. If two questions share a relevant paper, each one's right answer shows up as the other's wrong answer. Our code blocks every case we know about, by setting the score to a huge negative number so softmax ignores it. If you forget this step, nothing crashes. The model just gets a little worse.

## 5. Fine-tune on real questions, and test it honestly

> Optional, go deeper: the training. Do not skip the word **data leakage** and the rule at the end of this section. The rest of the course uses both.

Now we train on the 225 real questions and their marked papers. We obviously cannot test on questions we trained on. So we use **cross-validation**: split the questions into 5 groups, train on 4, test on the one left out, and repeat until every question has been tested once.

With a random split, we get 0.472. A big jump from 0.403. **It is also misleading.**

Look at the first two questions in the dataset. Both are about aeroelastic models of high speed aircraft. In this collection, neighbouring questions often come from the same source. We checked. Neighbouring questions share a relevant paper 33% of the time. For other pairs of questions it is 2%.

So when the split is random, the model trains on question 1 and is tested on question 2, having already seen the answer. This is **data leakage**: information from the test has slipped into the training.

The fix is to keep neighbours together, and leave out whole blocks of questions:

| Split | Random negatives | Hard negatives |
|---|---|---|
| Random (leaks) | 0.463 | 0.472 |
| **Blocks (more honest)** | **0.432** | **0.442** |

More than 40% of the improvement was leakage. The real gain over LSA is +0.039 (range +0.018 to +0.061). That is still good. It is just not what we first thought.

What about hard negatives? They added 0.010, but the range is -0.003 to +0.022, which includes zero. On 225 questions we cannot say they helped. They are widely used on large datasets, so do not drop the idea. Just do not claim a gain you did not measure.

> **Rule:** before you split your data, ask what makes two examples nearly the same. Same customer, same document, same day, same author? Keep those together.

### The whole ladder

| Step | nDCG@10 |
|---|---|
| Count the words | 0.026 |
| BM25 | 0.349 |
| LSA | 0.403 |
| LSA, trained on titles and bodies | 0.429 |
| LSA, trained on real questions (honest split) | 0.442 |

## 6. Pretrained models

In real work you start from a model trained on a very large number of pairs. It is a transformer, so it can tell "bank" the river from "bank" the money. It is used just like ours: text in, one vector out, compare with a dot product.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vectors = model.encode(texts, normalize_embeddings=True)
```

**Do not assume it will win.** We tested WordLlama, a very small pretrained model that averages fixed word vectors. It scored **0.319**, below BM25. It learned from general text, and our papers are about boundary layers and hypersonic flow. Our own model, trained on just these 1,400 papers, beat it easily.

A transformer model is much stronger than that one. How strong on *this* data? Find out:

```bash
uv pip install sentence-transformers
python code/pretrained_compare.py path/to/cranfield-trec-dataset \
    sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5
```

Write your two scores under the ladder above. Before you run it, guess whether they will beat 0.442.

### Choosing one

1. **Make a shortlist** from the MTEB leaderboard, a public ranking of embedding models. Do not just take the top one. Models get tuned for the ranking, and your documents are not in it.
2. **Check the limits:** the longest text it accepts, the languages it knows, its licence, and the size of its vectors.
3. **Test it on your own questions.** Even 50 real questions with known answers tell you more than the leaderboard does.

### What the vectors cost

Each number normally takes 4 bytes. For one million chunks:

| Vector size | Memory |
|---|---|
| 384 | 1.5 GB |
| 768 | 3.1 GB |
| 3,072 | 12.3 GB |

That is before any search index. Some models are trained so that you can cut the vector short and keep most of the quality. These are called **Matryoshka** embeddings, after the Russian dolls that fit inside each other. Do not cut the vectors of a model that was not trained for it without testing first.

## 7. What breaks in production

**1. Long text is cut without warning.** Every model has a maximum length. `all-MiniLM-L6-v2` stops at 256 tokens. Whatever comes after is ignored, with no error. If the answer is at the bottom of the page, it is not in your index. Our script prints how many texts get cut.

**2. The missing prefix.** Some models expect a fixed sentence before each question. The model card tells you. Leave it out and everything runs, only worse.

**3. Mixing two models.** Vectors from different models cannot be compared, even when they are the same size. If you change the model, you must embed every document again. Save the model name and version next to the vectors.

**4. There is always a "best" match.** BM25 can return nothing. Embedding search always returns the nearest vector, even for a question your documents cannot answer. The raw score is not a safe cut-off either, because 0.7 means different things in different models. Lesson 7.9 deals with this.

**5. Codes and numbers.** To an embedding, `ERR-4012` and `ERR-4021` are almost the same. To your user they are different problems. Keep BM25 next to it.

**6. Opposites look alike.** "The valve is open" and "the valve is closed" share nearly every word and the same subject, so their vectors are usually close. Similar means *about the same thing*, not *saying the same thing*.

## Exercises

**1. By hand.** Two vectors: $u = (3, 4)$ and $v = (4, 3)$. Find their cosine. Then double $u$ and find it again. (Answer: 0.96 both times. Length does not matter.)

**2. Temperature (optional, section 3).** Use the scores 0.8, 0.6 and 0.1. For $\tau = 0.1$, work out the gradient for each of the three. Which wrong body is pushed harder, and by how many times? (Answer: the push depends on $p$, so the 0.6 body gets $e^{5}$, about 148 times, more than the 0.1 body.)

**3. Break the mask (optional, section 4).** In `cross_validate`, stop passing `same` to the loss. How much does nDCG@10 change? Run it with three different seeds before you decide.

**4. Make the task harder (optional, section 3).** The model from a random start learned to match words. Remove from each title any word that also appears in its body, and train again. Does search improve? Explain what you see.

**5. Read the losses.** Find the 11 questions that BM25 answers and LSA loses. What do they have in common? Write a simple rule that chooses BM25 or LSA for each question, and test it fairly.

**6. Harder.** Put stemming from lesson 7.6 into the vectorizer. Does LSA still gain from it? Think first about what the squeeze already does to "heated" and "heating".

## Check yourself

<details>
<summary>Why does LSA with 512 numbers do worse than with 128?</summary>

With more room, words no longer have to share patterns. The vectors move back towards plain word matching.
</details>

<details>
<summary>(Optional, section 3.) Your contrastive loss is almost zero but search is bad. What happened?</summary>

The training task was too easy. The model found a shortcut, such as matching shared words. Use harder negatives, or pairs that are closer to real questions.
</details>

<details>
<summary>(Optional, section 3.) Why does a bigger batch usually help contrastive training?</summary>

Every other item in the batch is a wrong answer. More items make the choice harder, and make it more likely that some of the wrong answers are confusing ones. It also raises the risk of false negatives.
</details>

<details>
<summary>You fine-tuned a model and the score jumped a lot. What do you check first?</summary>

Leakage. Look for near-copies of test questions, or their answers, in the training set. Split by group and measure again.
</details>

<details>
<summary>You switch to a better embedding model. What must you do before going live?</summary>

Embed every document again with the new model. Old and new vectors cannot be mixed.
</details>

## Summary

- An embedding turns text into a list of numbers, so that closeness stands for similar meaning.
- Squeezing many words into few numbers forces related words to share. That alone took us from 0.349 to 0.403.
- Contrastive training pulls true pairs together and pushes the most confusing wrong answers away.
- A model learns only what its task forces it to learn. A low loss proves nothing about search.
- Split your data so that near-copies stay together. Our first result was too good, and it was leakage.
- Embeddings and BM25 fail on different questions. Keep both.

**Next: [7.8 Parsing and Chunking](08-parsing-and-chunking.md).** So far our texts were short and clean. Real documents are 40-page PDFs with tables, and a bad cut can separate a price from its column name.

## Further reading

- Deerwester et al., *Indexing by Latent Semantic Analysis* (1990). The original LSA paper.
- van den Oord et al., *Representation Learning with Contrastive Predictive Coding* (2018). Where the name InfoNCE comes from.
- Reimers and Gurevych, *Sentence-BERT* (2019). How transformers became practical for this.
- Karpukhin et al., *Dense Passage Retrieval* (2020). In-batch and BM25 hard negatives for question answering.
- Kusupati et al., *Matryoshka Representation Learning* (2022).
