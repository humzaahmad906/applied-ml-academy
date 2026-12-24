# 7.12 Vector Search at Scale

In lesson 7.7 we compared each question with all 1,400 papers. That took no time at all. With 100 million passages, it takes far too long.

This lesson is about finding the nearest vectors *without* looking at all of them. We will build the three ideas inside almost every vector database: **IVF**, **PQ** and **HNSW**. Then you will be able to read a database's settings page and know what each number does.

By the end you will be able to:

- explain the trade between speed, memory and accuracy
- build IVF, PQ and HNSW from scratch
- tune an index by measuring it, not by copying settings from a blog
- avoid the filter bug that hits most RAG systems with user permissions

**You need:** lesson 7.7. **Time:** about 3 hours with the lab.

The numbers come from [`code/vector_search_lab.py`](../code/vector_search_lab.py). It takes about 3 minutes.

```bash
uv pip install numpy faiss-cpu
python code/vector_search_lab.py path/to/cranfield-trec-dataset
```

## 1. When do you need this?

First, the honest answer: later than you think.

Exact search means one dot product per vector. We timed it with FAISS, a fast search library, on one processor thread, with 128 numbers per vector:

| Vectors | Exact search | HNSW |
|---|---|---|
| 10,000 | 0.24 ms | 0.13 ms |
| 50,000 | 1.2 ms | 0.21 ms |
| 200,000 | 10.6 ms | 0.21 ms |
| 400,000 | 19.9 ms | 0.19 ms |

(We made these vectors up, in clusters, to get enough of them. Your times will differ. Look at the shape: exact search grows with the collection, and HNSW hardly moves.)

At 50,000 vectors, exact search takes about a millisecond. The language model after it takes hundreds. **If you have under about 100,000 vectors, use exact search.** It is always right, there is nothing to tune, and adding or deleting is easy.

Above that, we accept a small loss. We look at a few vectors and *probably* find the nearest ones. This is called **approximate nearest neighbour** search, or ANN.

### Measure the loss

To score an ANN index, compare it with exact search. **Recall@10** here means: of the true 10 nearest vectors, how many did we find?

Be careful, because this is not the recall from lesson 7.6. That one asked if we found the *relevant* documents. This one asks if the index found the same vectors exact search would find. An index can have perfect recall and still return rubbish, if the embeddings are bad.

**Our data:** each of the 9,329 sentences in Cranfield, as a vector of 128 numbers from lesson 7.7. We search with the same 225 questions.

## 2. IVF: look in the right drawers

Imagine a cabinet with 100 drawers. Similar vectors go in the same drawer. When a question arrives, open the few drawers closest to it and ignore the rest.

That is **IVF** (inverted file). To make the drawers we use **k-means**:

1. Pick 100 vectors at random as centres.
2. Put every vector with its nearest centre.
3. Move each centre to the average of its members.
4. Repeat steps 2 and 3 about 15 times.

To search, find the nearest centres, then compare the question with the vectors in those cells only:

```python
def search(self, q, k, probes):
    near = np.argsort((self.C * self.C).sum(1) - 2 * self.C @ q)[:probes]
    ids = np.concatenate([self.lists[c] for c in near])
    order = np.argsort(-(self.X[ids] @ q))[:k]
    return ids[order].tolist()
```

The number of cells you open is usually called `nprobe`:

| Cells opened | Recall@10 | Vectors compared |
|---|---|---|
| 1 | 0.665 | 2.2% |
| 2 | 0.824 | 3.3% |
| 5 | 0.912 | 6.8% |
| 10 | 0.944 | 12.5% |
| 20 | 0.977 | 23.4% |
| 100 | 1.000 | 101.1% |

Opening one cell misses a third of the answers. The reason is the borders. If the question lands near the edge of its cell, some of its nearest neighbours are just across the line, in the next one.

Opening all 100 cells costs *more* than exact search, because we also compare with the 100 centres.

**How many cells?** Suppose you have $N$ vectors and $C$ cells, and open $p$ of them. You do about $C + pN/C$ comparisons. That is smallest when $C = \sqrt{pN}$. This is why common advice is to use a few times $\sqrt{N}$ cells.

## 3. PQ: make the vectors smaller

IVF saves time. It does not save memory. A hundred million vectors with 768 numbers each need about 307 GB. That is a very expensive machine.

**PQ** (product quantization) replaces each vector with a short code:

1. Cut the 128 numbers into 16 parts of 8 numbers each.
2. For each part, run k-means and get 256 typical patterns.
3. For each vector, store only *which* pattern each part is closest to.

A number from 0 to 255 fits in 1 byte. So 16 parts take 16 bytes, where the full vector takes 512. That is 32 times smaller.

**Why cut it into parts?** With 256 patterns in each of 16 parts, we can describe $256^{16}$ different vectors, a number with 39 digits. We only store $16 \times 256$ patterns. One big list of patterns could never cover that much.

**Search is fast too.** A dot product over the whole vector is the sum of the dot products over its parts. So for each question we compute 256 values for each part, once. After that, scoring a document is 16 table lookups and a sum:

```python
def scores(self, q):
    table = np.stack([b @ q[i * self.w:(i + 1) * self.w] for i, b in enumerate(self.books)])
    return table[np.arange(self.parts), self.codes].sum(axis=1)
```

The scores are only estimates, and it shows:

| Bytes per vector | Smaller by | Recall@10 | After re-checking the top 100 |
|---|---|---|---|
| 8 | 64x | 0.552 | 0.977 |
| 16 | 32x | 0.666 | 0.996 |
| 32 | 16x | 0.801 | 1.000 |

Read the last column carefully. On its own, PQ is poor. But the right answers are nearly always *somewhere* in its top 100. So we take those 100, load their full vectors from disk, and compare exactly. That takes us from 0.666 to 0.996.

This is the most useful pattern in all of search: **a cheap method to make a shortlist, then an exact one to sort it.** You saw it in lesson 7.6, and it comes back in 7.13.

## 4. HNSW: walk through a map

IVF and PQ came first. The default in most vector databases today is **HNSW** (hierarchical navigable small world). The name is worse than the idea.

### The basic idea: friends of friends

Connect each vector to some of its near neighbours, like a map of towns and roads. To find the vector closest to a question:

1. Start anywhere.
2. Look at all the neighbours of where you are.
3. Move to the one closest to the question.
4. Stop when no neighbour is closer.

It works, with two problems. If you start far away, you need many small steps. And you can get stuck in a spot where every neighbour is worse, although a better place exists further on.

### Fix 1: add motorways

Think of a long car trip. You take the motorway, then a main road, then small streets.

HNSW builds several levels. Level 0 holds every vector. Level 1 holds a random few of them. Level 2 holds fewer still. Links on the upper levels are long, because there are few points there.

![A search starts on the sparse top level and moves down](../images/hnsw-levels.svg)

Start at the top, walk as close as you can, then drop down and carry on from there.

When a vector is added, its top level is chosen at random:

$$
\text{level} = \left\lfloor \frac{-\ln(\text{random number between 0 and 1})}{\ln M} \right\rfloor
$$

where $M$ is the number of links per vector. With $M = 16$, about 1 vector in 16 reaches level 1, and 1 in 256 reaches level 2. Our index came out as 9,329, then 582, then 45, then 3, then 1. That is close to dividing by 16 each time.

Each level cuts the job by about the same factor, so the number of levels grows with $\log N$. That is the reason HNSW hardly slowed down in the first table.

### Fix 2: keep more than one option open

To avoid getting stuck on level 0, do not follow a single path. Keep a list of the best `ef` vectors found so far. Always continue from the closest one you have not visited. Stop when that one is worse than everything in your list.

```python
while to_visit:
    x, node = heapq.heappop(to_visit)              # closest one not visited yet
    if x > -best[0][0] and len(best) >= ef:        # worse than all we have: stop
        break
    new = [n for n in self.links[node][level] if n not in seen]
    if not new:
        continue
    seen.update(new)
    for x, n in zip(self.dist(q, new).tolist(), new):
        if len(best) < ef or x < -best[0][0]:
            heapq.heappush(to_visit, (x, n))
            heapq.heappush(best, (-x, n))          # minus, so the worst is on top
            if len(best) > ef:
                heapq.heappop(best)
```

A bigger `ef` explores more. It is slower and more accurate, and you can change it for every search without rebuilding anything.

### Building it

Adding a vector is a search. Find its nearest neighbours in the current map, link to them, and link them back. If one of them now has too many links, drop some.

There is a clever detail in choosing the links. Suppose your 16 nearest neighbours all sit in one tight group. Link to all 16 and you have 16 roads to the same village, and none to anywhere else. So HNSW accepts a neighbour only if it is closer to *you* than to any neighbour you have already taken. That spreads the roads out.

### Results

| `ef` | Recall@10 | Vectors compared |
|---|---|---|
| 10 | 0.957 | 224 (2.4%) |
| 20 | 0.988 | 325 (3.5%) |
| 50 | 0.999 | 603 (6.5%) |
| 100 | 1.000 | 1,038 (11.1%) |

![Recall against share of vectors compared, for IVF and HNSW](../images/ivf-vs-hnsw.svg)

For the same work, HNSW finds more. Comparing about 7% of the vectors, IVF reaches 0.912 and HNSW 0.999.

**Is our code right?** We built the same index with FAISS and the same settings. At `ef` 10, 50 and 200, FAISS got 0.947, 0.998 and 1.000. We got 0.957, 0.999 and 1.000.

Now the number of links, with `ef` at 50:

| $M$ | Recall@10 | Vectors compared |
|---|---|---|
| 4 | 0.972 | 252 |
| 8 | 0.992 | 403 |
| 16 | 0.999 | 603 |
| 32 | 0.999 | 696 |

Going from 16 to 32 gave us nothing except more memory.

We also turned off the clever link choice, and took the nearest neighbours every time. Recall was 0.996 with 465 comparisons, against 0.999 with 603. So on this data, the clever choice made little difference. It is meant for data in tight, separate groups. Test it on yours before you repeat what the paper says.

### What it costs

HNSW needs memory for the links. Level 0 allows $2M$ links of 4 bytes each, so $M = 16$ adds about 128 bytes per vector. For one million vectors with 768 numbers, that is 3.07 GB of vectors plus 0.13 GB of links. The links are cheap. The vectors are the problem, because HNSW jumps around so much that they normally have to stay in memory.

## 5. Why it works at all

Here is a test worth remembering. Take random numbers instead of sentence vectors. Same count, same size, same settings:

| Data | `ef` 50 | `ef` 200 |
|---|---|---|
| Our sentences | 0.999 | 1.000 |
| Random vectors | 0.567 | 0.916 |

Same code, and it falls apart. Look at the similarities:

| | Best match | 100th best | Middle |
|---|---|---|---|
| Sentences | 0.75 | 0.39 | 0.04 |
| Random | 0.33 | 0.20 | 0.00 |

With random vectors in 128 dimensions, everything is almost equally far from everything else. There is no "closer" to walk towards. This is called the **curse of dimensionality**.

Real text escapes it, because it is not random. Sentences gather around topics, and that structure is what the index uses.

So **never test an index on random vectors.** The result says nothing about your data. It works the other way too: the neat clusters we made for the speed table are easier than most real data.

## 6. The filter problem

Real systems rarely search everything. They search "documents this user may see" or "only from 2026". The simple way is to search first, then remove what is not allowed.

We asked for the top 100, then applied a filter:

| Filter keeps | Results left | Questions with fewer than 10 |
|---|---|---|
| 50% of vectors | 49.4 | 0% |
| 10% | 9.8 | 42% |
| 1% | 1.0 | 100% |

With a 1% filter you are left with one result on average. There were 93 or so allowed sentences to choose from. No error appears. The user just gets a bad answer, and only users with narrow access see it. That makes it a hard bug to find.

What to do instead:

- **Very few vectors allowed:** skip the index. Take the allowed ones and compare exactly. With a few thousand, this is instant.
- **Many allowed:** use a database that filters *during* the walk, so it keeps going until it has enough allowed results. Most have this. Check that it is switched on.
- **Clean separation, such as one customer each:** give each customer a separate index. It is also safer, because a filter bug cannot show one customer's data to another.

**Always test recall with your real filters on**, not only without them.

## 7. Which one to use

| Situation | Start with |
|---|---|
| Under about 100,000 vectors | Exact search |
| Up to tens of millions, fits in memory | HNSW |
| Too big for memory | IVF with PQ, or an index made for disk such as DiskANN |
| Already using Postgres | `pgvector`, which has both HNSW and IVF |
| Vectors change all the time | HNSW, with a planned rebuild |

**How to tune HNSW:**

1. Take 200 real questions and find the true top 10 with exact search. You do this once.
2. Start with $M = 16$ and a build `ef` of 100 to 200.
3. Raise the search `ef` until recall is about 0.95 to 0.99.
4. Raise $M$ only if a large `ef` still is not enough. It means a rebuild.

Do not chase 1.000. The step from 0.99 to 1.000 can double the time, and the vector you gain is the 10th best, not the best.

## 8. What breaks in production

**1. Deletes.** Removing a vector would leave holes in the map. So most databases only *mark* it as deleted, and still walk through it. After many deletes, search gets slower and recall drops. Plan regular rebuilds.

**2. Recall drops and nobody notices.** The collection grows ten times and `ef` stays the same. No error, just slightly worse answers. Run the recall test from step 1 every week.

**3. The wrong distance.** If the model was trained for cosine and your index uses dot product on vectors that are not length 1, long vectors win. Scale to length 1 before you add anything.

**4. Old cells.** IVF learns its cells from the data you had on day one. If your content changes, some cells become huge and slow. Build it again.

## Exercises

**1. By hand.** You have 1,000,000 vectors and open 10 cells. Use $C = \sqrt{pN}$ to find the best number of cells and the number of comparisons. (Answer: about 3,162 cells and 6,325 comparisons, or 0.6% of the data.)

**2. Memory.** How much memory do 50 million vectors with 1,024 numbers need? And with 64-byte PQ codes? (Answer: 205 GB and 3.2 GB.)

**3. Combine them.** Write a class that uses IVF to choose cells and PQ to score inside them, then re-checks the top 100. Reach 0.95 recall. What share of the vectors did you compare?

**4. Fix the filter.** Change `search_level` so it walks through every node but only adds *allowed* ones to `best`. Run the 1% filter again. How many comparisons does it need now?

**5. Break it.** Delete 30% of the nodes and all their links without repairing anything. Measure recall. Then invent a repair.

**6. Harder.** Our sentences are easy at `ef` 50. Find the questions with the worst recall at `ef` 10. What do they have in common? Look at how close their best match is.

## Check yourself

<details>
<summary>Why is ANN recall not the same as search quality?</summary>

It only compares the index with exact search on the same vectors. If the embeddings are bad, a perfect index returns bad results perfectly.
</details>

<details>
<summary>What is the difference between M and ef?</summary>

M is how many links each vector gets. It is fixed when you build. ef is how many candidates you keep open during a search, and you can change it any time.
</details>

<details>
<summary>PQ alone gives 0.67 recall. Why use it?</summary>

It is 32 times smaller, and the right answers are nearly always in its top 100. Re-check those with full vectors and recall goes to 0.996.
</details>

<details>
<summary>One customer says search finds almost nothing. Everyone else is happy. What do you check?</summary>

Filters. That customer may be allowed to see only a tiny share of the vectors, and the filter runs after the search.
</details>

## Summary

- Under about 100,000 vectors, use exact search.
- IVF groups vectors into cells and opens a few. PQ shrinks vectors to a few bytes. HNSW walks a map with several levels.
- A cheap shortlist followed by an exact check beats either one alone.
- ANN works because real data has structure. Test on your own vectors, never on random ones.
- Test with your filters on.

**Next: [7.13 Hybrid Search and Reranking](13-hybrid-and-reranking.md).** Searching is fast now, but BM25 and embeddings still fail on different questions. We join their results, then let a slower and smarter model sort the best ones.

## Further reading

- Jégou, Douze and Schmid, *Product Quantization for Nearest Neighbor Search* (2011).
- Malkov and Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs* (2016).
- Subramanya et al., *DiskANN* (2019).
- The FAISS wiki, for practical advice on choosing an index.
