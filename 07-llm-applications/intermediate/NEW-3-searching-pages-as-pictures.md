# NEW-3 Searching Pages as Pictures

A repair company has 20,000 scanned pages: delivery notes, price tables, drawings with small labels. Someone asks: "Which form has the torque for the M8 bolt?"

The answer is in a table on one of those pages. But OCR read the table as loose words and numbers. Then the chunker cut it in two, so "M8" is in one piece and its torque in the next. On another page the label "M8" stands inside a drawing, and OCR skipped it. Every text search misses.

So why turn the page into text at all? In this lesson we search the *pictures* of the pages. By the end you will be able to:

- say what each step of a text pipeline can lose
- explain how ColPali turns a page into many small vectors, and why it uses a language model for that
- compute MaxSim on a page by hand, and show the user where the match is
- work out what such an index costs, and name three ways to make it smaller
- decide when to search pictures, when to search text, and when to do both

**You need:** lessons [7.16](16-rag-tools.md) (section 3, MaxSim), [7.23](23-inside-a-vlm.md) and [7.25](25-reading-documents.md). **Time:** about 2 hours.

The lab is [`code/page_search_lab.py`](../code/page_search_lab.py). It works on made-up pages and runs in seconds. No real model was run for this lesson. The repair company is an example. Facts about papers and models were read on 25 December 2026.

```bash
uv pip install numpy
python code/page_search_lab.py hand      # the sums of section 4
```

## 1. What the text pipeline loses

To search scans with words, you first need words. A careful pipeline has four steps, and each one can lose the answer:

| Step | What it does | What can go wrong |
|---|---|---|
| Layout detection | finds text blocks, tables and figures | a table is taken for two columns of text |
| OCR | turns each block into words | small labels in a drawing are skipped, 8 becomes 3 |
| Captions | a VLM describes each figure in words | the caption says "a technical drawing", not "M8" |
| Chunking | cuts the text into pieces | a row is separated from its column title |

The errors add up. *By hand*, with made-up rates: if each step keeps the answer in 95 of 100 cases, and the steps fail independently, all four keep it in $0.95^4 = 0.81$. So about one answer in five is gone before the search begins.

The pipeline is also slow. The [ColPali paper](https://arxiv.org/abs/2407.01449) (2024) timed such a chain on one GPU (table 5): 0.81 seconds for the layout, 2.67 for OCR, 3.71 for captions and 0.03 for the embedding. That is 7.22 seconds per page. The authors' own model, which looks at the picture only, took 0.39 seconds on the same machine.

For our library:

- text chain: $20{,}000 \times 7.22 = 144{,}400$ seconds, about 40 hours
- page as a picture: $20{,}000 \times 0.39 = 7{,}800$ seconds, a little over 2 hours

Most of the 7.22 seconds are captions and OCR. Digital PDFs with real text inside need no OCR, so there the comparison looks different.

## 2. First try: one vector per page

You already know a model that puts pictures and sentences in one space: CLIP, from [lesson 7.22](22-clip.md).

This is weak for our question, for the reason you met in lesson 7.16. One vector has to stand for everything on the page.

*By hand.* Say the page is cut into 1,024 patches, and the label "M8" fills one of them. In a plain average, that patch has a weight of $1/1{,}024$, about 0.1%. Two pages that differ only in that label get almost the same vector. A trained model does not take a plain average, so it can do better. But it still has to choose what to keep before it knows the question.

The cure is also the one from 7.16: do not squeeze. Keep one vector for each part of the page, and let each word of the question look for its own best match. Here a part is a patch.

## 3. ColPali: a VLM that stops before it writes

We need patch vectors that can be compared with *word* vectors. A VLM has them already. In lesson 7.23 the picture went through a vision encoder and a projector, and its vectors were put in the row next to the text. ColPali takes such a model, **PaliGemma**, and changes only the end.

**For a page, once:**

1. The page is resized to 448 x 448 pixels and cut into patches of 14 x 14. That gives $32 \times 32 = 1{,}024$ patches.
2. The vision encoder turns each patch into a vector. A projection makes it as long as a word vector.
3. These vectors go through the **language model**, together with a short fixed text of 6 tokens.
4. A normal VLM would now write a word. ColPali does not. It takes the final vector of *every* token in the row.
5. One more matrix shrinks each of them to 128 numbers. The result is a table of 1,030 x 128, and that is stored.

**For a question, each time:** the words go through the same language model and the same last matrix. Each token becomes 128 numbers too. There is no picture and no vision encoder here.

Then we compare with MaxSim.

![ColPali. Offline, a page goes through a vision encoder and a language model and becomes many small vectors. Online, the question becomes one vector per word, and MaxSim compares them.](../images/colpali-figure-1.png)
<sub>Picture: lower half of [Figure 1](https://arxiv.org/abs/2407.01449) by Faysse et al., [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Cropped, white background added.</sub>

The left half runs once per page, the right half for every question.

Read the left half from left to right, and the right half from right to left. They meet at the orange box. "proj." is a projection, one matrix. The second one makes the vectors 128 long. $N_d$ is the number of page vectors, and $D$ is 128. The page is drawn with four patches, but there are 1,024. NDCG@5 is a score for the first five results, where 1 is perfect.

### Why go through the language model?

The vision encoder already gives a vector per patch. Why not stop there and save time?

Because the vectors must be compared with words. In a VLM, the language model was trained on pictures and words in one row. To answer questions about a picture, it had to connect the patch that shows "M8" with the token "M8". So its final vectors for patches and for words already live in a similar space. MaxSim needs that.

The patches also see each other on the way. The vector of a number in a table can take in something of the column title above it. The chunker cut exactly this link.

The paper tested the two ideas one after the other. The scores are averages over its benchmark, in NDCG@5 times 100 (table 2):

| Model | Vectors per page | Score |
|---|---|---|
| text chain with captions, best of two searches | a few per page | 67.0 |
| fine-tuned vision encoder (SigLIP) | 1 | 58.6 |
| the same idea, through the language model | 1 | 58.8 |
| ColPali: through the language model | 1,030 | 81.3 |

With one vector per page, the language model hardly changed the average, and both of these rows lost to the text chain. So "use pictures" alone was not the cure. The jump came when every patch was kept.

One caution: the authors built this benchmark themselves, for pages where the look matters. Test it on yours.

### How it is trained

The training data are pairs: a question, and the page that answers it. There were 118,695 of them. For 37% of them, a large VLM wrote the question.

The loss is a close relative of the one in [lesson 7.7](../beginner/07-embeddings.md). In a batch, the pages of the other questions serve as wrong answers. The score is MaxSim. In 7.7, the right document had to beat all wrong ones in the batch together. Here it has to beat only the best-scoring wrong page:

$$
\text{loss} = \log\left(1 + e^{\,s^- - s^+}\right)
$$

$s^+$ is the MaxSim score of the right page, and $s^-$ that of the strongest wrong page. *By hand:* with $s^+ = 2.0$ and $s^- = 1.6$ the loss is $\log(1 + e^{-0.4}) = 0.51$. With $s^- = 2.4$ it is $\log(1 + e^{0.4}) = 0.91$.

The vision encoder was kept as it was. Only small LoRA matrices in the language model (lesson 7.30) and the new last matrix were trained.

## 4. MaxSim on a page, by hand

Take vectors of two numbers. Read them as "torque" and "M8". The question has two tokens:

$$
q_1 = (1, 0) \text{ for "torque"} \qquad q_2 = (0, 1) \text{ for "M8"}
$$

Each page has 2 x 2 patches, from top left to bottom right:

- Page A: $(1, 0)$, $(0, 1)$, $(0, 0)$, $(0, 0)$. One patch shows the torque, one shows M8, two are empty.
- Page B: $(0.6, 0.8)$, $(0, 0)$, $(0, 0)$, $(0.8, 0.6)$. Two patches are a bit of both.

For each question token, find the best patch:

- A: "torque" finds $(1, 0)$, score 1. "M8" finds $(0, 1)$, score 1. Sum: $1 + 1 = 2$.
- B: "torque" finds $(0.8, 0.6)$, score 0.8. "M8" finds $(0.6, 0.8)$, score 0.8. Sum: $0.8 + 0.8 = 1.6$.

![Two question tokens look for their best patch on two pages. On page A both find an exact match, sum 2. On page B both find 0.8, sum 1.6.](../images/maxsim-on-a-page.svg)

The arrows are also an explanation: they show the user where on the page the answer should be.

Page A wins. (Empty patches are zeros here to keep the sum small. Real vectors have length 1, also those of white paper.)

The code is the function from lesson 7.16:

```python
def maxsim(question, passage):
    return float((question @ passage.T).max(axis=1).sum())
```

Replace `max` by `argmax`, and you get the *place* of each match:

```python
def best_patches(question, page):
    return (question @ page.T).argmax(axis=1).tolist()
```

Patch number $n$ in a grid of 32 columns is in row `n // 32` and column `n % 32`. So you can draw a frame around it. That is a free check for the user, and a single vector cannot give it.

But the frame is no proof. There is a best patch on every page, also on a useless one.

> Run it yourself: `python code/page_search_lab.py hand`. Compare with the sums above. Patches are counted from 0.

## 5. The bill

Now the price. A page has 1,024 patches and 6 text tokens, so 1,030 vectors. Each has 128 numbers of 2 bytes:

$$
1{,}030 \times 128 \times 2 = 263{,}680 \text{ bytes}
$$

That is the 257.5 KB in the paper, which counts 1,024 bytes as one KB. For our library:

| Stored per page | Bytes per page | 20,000 pages |
|---|---|---|
| one vector of 384 numbers, 4 bytes each | 1,536 | 30.7 MB |
| ColPali | 263,680 | 5.27 GB |

That is 172 times more.

### Cure 1: pool similar patches

Much of a page is white paper, and white patches have similar vectors. So join the most similar patches and keep their mean. This is called **token pooling**. With a **factor** of 3, a third of the vectors is left.

```python
def pool(page, factor):
    sums, target = [v for v in page], max(1, len(page) // factor)
    while len(sums) > target:
        means = unit(np.stack(sums))
        likeness = np.einsum("ik,jk->ij", means, means)              # every cosine between two groups
        np.fill_diagonal(likeness, -np.inf)
        i, j = sorted(np.unravel_index(likeness.argmax(), likeness.shape))
        sums[i] = sums[i] + sums.pop(j)                              # a sum points the same way as the mean
    return unit(np.stack(sums))
```

In the paper, a factor of 3 removed 66.7% of the vectors and kept 97.8% of the score. But one dataset, the one with the most text on its pages, was a clear exception and lost more. A full page has little white to throw away, so patches that say *different* things are joined.

### Cure 2: a shortlist

Search first with something cheap, then use MaxSim only on the best pages. This is the two-step search of [lesson 7.13](13-hybrid-and-reranking.md).

*By hand.* A shortlist of 100 pages and a question of 20 tokens: $100 \times 20 \times 1{,}030 = 2.06$ million short dot products. Over the whole library it would be 200 times as many, 412 million.

This saves *computing*, and the big vectors can stay on a disk, because only 100 pages are read per question. It does not save storage. And if the cheap step uses one vector per page, it has the weakness of section 2: a page that [never made the shortlist](13-hybrid-and-reranking.md#the-paper-never-made-the-shortlist) cannot be rescued.

For our library you may not need it. The authors report about 1 millisecond per 1,000 pages for MaxSim on their machine, so roughly 20 for our library, next to about 30 for running the model on the question.

### Cure 3: fewer or shorter vectors

You can cut the page into fewer patches. But a variant with 512 patches lost 24.8 points of NDCG@5 (out of 100) in the paper.

Or make each vector shorter. Section 6 has an example.

> Run it yourself: `python code/page_search_lab.py size`. It prints the bill for each case in this lesson.

## 6. What came after

The recipe has stayed: a VLM that does not write, one vector per token, MaxSim. The model below was exchanged. Two examples:

**[jina-embeddings-v4](https://huggingface.co/jinaai/jina-embeddings-v4)** sits on Qwen2.5-VL-3B. The same model gives either one vector of 2,048 numbers, or many vectors of 128. So one model can do the shortlist and the MaxSim step.

**[ColQwen3.5-4.5B-v4](https://huggingface.co/athrael-soju/ColQwen3.5-4.5B-v4)** (November 2026) sits on Qwen3.5-4B. It uses up to 1,792 picture tokens per page, and up to 2,048 numbers per vector. *By hand*, at full size with 2 bytes per number:

$$
1{,}792 \times 2{,}048 \times 2 = 7{,}340{,}032 \text{ bytes per page, or 147 GB for our library}
$$

That is 28 times ColPali's bill. The model was trained so that you may keep only the first numbers of each vector and scale it back to length 1. With 128 numbers, a page costs $1{,}792 \times 128 \times 2 = 458{,}752$ bytes, and the library 9.2 GB. The model card reports 67.14 at full size and 66.55 at 128 on one benchmark (NDCG@10 times 100). Sixteen times less storage for 0.59 points: look for such a table before you accept the default.

**How to choose.** Do not start from a leaderboard. Take 50 real questions from your users, mark the right page for each, and compare two or three models with the ranges of [lesson 7.5](../beginner/05-build-the-test-first.md).

**Check two licences.** A page searcher is a trained addition to another model, and the licence below counts too:

| Page searcher | Its own page says | The model below |
|---|---|---|
| [ColPali v1.3](https://huggingface.co/vidore/colpali-v1.3) | MIT | [Gemma terms](https://huggingface.co/vidore/colpaligemma-3b-pt-448-base) |
| jina-embeddings-v4 | Qwen Research License | the same |
| ColQwen3.5-4.5B-v4 | Apache 2.0 | [Apache 2.0](https://huggingface.co/Qwen/Qwen3.5-4B) |

The Jina card says that its first licence was a mistake, corrected because of the model below. If you sell a product, read such pages before you build the index.

### In code

Sentence Transformers can load these models. This follows the ColPali model card:

```python
from sentence_transformers import MultiVectorEncoder      # sentence-transformers[image], version 6 or later

model = MultiVectorEncoder("vidore/colpali-v1.3")
pages = model.encode_document(["scan_0001.jpg", "scan_0002.jpg"])      # once
question = model.encode_query(["torque for the M8 bolt"])              # for every question
scores = model.similarity(question, pages)                             # MaxSim
```

To store the vectors, you need a database that takes several vectors per item. Lesson 7.16 names one.

## 7. From page to answer

The search returns a page, not a sentence. Something still has to read it.

**Give the picture to a VLM.** Send the question with the pictures of the best pages, and ask for the answer and the page number.

**Mind the budget.** In lesson 7.23, a page of 1,536 x 2,048 pixels cost 3,072 tokens in Qwen3-VL. Five pages are $5 \times 3{,}072 = 15{,}360$ tokens for one question. So send few pages. You can also crop: the best patches tell you roughly where to look. Keep a wide margin, because a table needs its titles.

**Search and reading use different pictures.** ColPali finds a page from 448 x 448 pixels. That is enough to find it, often not enough to read it. Always give the VLM the original scan.

**Keep the text search as well.** Users also type "form 4471-B" or an article number. An exact string is still best found as words, with BM25 (lesson 7.6). So run cheap OCR over the scans in the background, without captions, and search that text too. Then join the two lists with reciprocal rank fusion, as in [lesson 7.13](13-hybrid-and-reranking.md#2-reciprocal-rank-fusion). Both lists must hold *pages*: if BM25 returns chunks, replace each chunk by its page first.

**Check the answer.** The reader can still invent a number. Use the checks from lesson 7.25.

## 8. The experiment

**The question.** How much is lost with one vector per page, and how much by pooling?

**The data.** The lab makes its own library: 200 pages of 64 patches. Each word is a fixed random direction. A page shows 10 words, one patch each, and the rest is background. Every vector gets some noise. A question asks for three words that stand together on exactly one page, so there is one right answer.

These pages are made up. Real patches are not random directions, and no language model is involved. So the **order** of the methods and the reason for it are the lesson. The size of the gap says nothing about your library.

**The conditions.** All see the same pages and questions: MaxSim with all 64 patches, one vector (the mean), and MaxSim after pooling by 2, 3 and 6, which leaves 32, 21 and 10 vectors.

**The score.** The share of questions whose right page comes first. `bootstrap_diff` resamples the questions and gives a range for the difference to "all patches". It covers the luck in the questions. For the luck in the pages, change `--seed`.

> Run it yourself: `python code/page_search_lab.py compare`

**How to read the result.**

- *One vector is far behind.* Three words among 64 patches drown in the mean, as in section 2.
- *A pooling factor costs nothing you can see.* There were enough groups left for every word to keep its own. Count: 10 words and the background are 11 kinds of patches.
- *A pooling factor clearly costs.* Different words had to share a group. Compare the number of kinds with the number of vectors left.
- *A range includes zero.* You cannot tell the two apart with these questions. Ask for more with `--questions`.

## 9. Where it breaks

1. **Small print.** The page is only 448 pixels high in ColPali. An A4 page is 11.69 inches tall, so type in 10 point is $10/72 \times 448/11.69 = 5.3$ pixels high. At 6 pixels, lesson 7.23 warned, a 3 and an 8 may look the same. More patches per page help, and cost more.
2. **Long tables.** Forty rows that look alike give many similar patches. The right *page* is found, the right row is not.
3. **Numbers.** A vector stands for what something is about, and "118" and "113" are both short numbers in a table. Do not trust page search to tell them apart. That is work for BM25 and for the reader.
4. **Crowded pages win too often.** MaxSim has no correction for length (lesson 7.16). A page full of text has more chances for a good match than a page with one drawing.
5. **Languages.** ColPali's own training set was English only. What it can do in other languages comes from the model below. Test each language that your users write.
6. **Every page costs the same.** An empty back side also gets 1,030 vectors. Remove blank pages before you index.
7. **A new model means a new index.** Vectors of two models cannot be compared. Keep the scans.
8. **Private pages.** Give the index the same access rules as the scans, and filter by user before the search.

## Exercises

**1. Another model.** A page searcher makes 729 patch vectors of 128 numbers, at 2 bytes each. How many bytes per page? (Answer: $729 \times 128 \times 2 = 186{,}624$.)

**2. Pooling.** You pool 1,024 patches with a factor of 3. About how many vectors are left? How much do they cost for 20,000 pages? (Answer: 341. $341 \times 256 = 87{,}296$ bytes per page, so about 1.75 GB.)

**3. A shorter question.** On the two pages of section 4, the user asks only for "M8". Which page wins? (Answer: A, with 1 against 0.8.)

**4. Think.** Your users mostly search for article numbers. Which search do you keep? (Answer: BM25 on the OCR text, because it finds exact strings. Join it with page search for the other questions, if your test shows that they gain from it.)

**5. Fuller pages.** Run `compare` with `--words 30`, so that pages are three times fuller. Before you run it, say which pooling factors should suffer now, and why. (Answer: 30 words and the background are 31 kinds of patches. A factor of 2 leaves 32 vectors, which is just enough in the best case. A factor of 3 leaves 21 and a factor of 6 leaves 10, so different words must share a vector.)

## Check yourself

<details>
<summary>Why does ColPali send the patches through the language model, when the vision encoder already gives a vector per patch?</summary>

There, pictures and words were trained in one row, so a patch and a word that mean the same have similar vectors. MaxSim compares exactly these two.
</details>

<details>
<summary>Pooling with a factor of 3 worked on your forms. Can you use it for your contracts?</summary>

Not without a test. Forms have much white space, so similar patches are joined. A contract is full of text, and patches with different content would be joined.
</details>

## Summary

- A text pipeline for scans has several steps, and what one step loses, no search can find.
- One vector per page is cheap, but a small label drowns in it.
- ColPali runs the page through a VLM, writes nothing, and keeps a vector of 128 numbers for every patch. MaxSim compares them with the words of the question.
- The best patches show the user where to look.
- The price is storage: 5.27 GB for 20,000 pages, 172 times one small vector. Pool, use a shortlist, or shorten the vectors, and test what you lose.
- Join page search with text search. Then give the original scan to a VLM, and check its answer.

**Next: [7.26 Project 3: Document Reader](26-project-document-reader.md).** Now we build the reader: a picture goes in, checked JSON comes out, and doubtful documents go to a person.

## Further reading

- Faysse et al., [*ColPali: Efficient Document Retrieval with Vision Language Models*](https://arxiv.org/abs/2407.01449) (2024). The model, the benchmark, and the tests that did not help.
- Khattab and Zaharia, [*ColBERT*](https://arxiv.org/abs/2004.12832) (2020). Late interaction for text, where MaxSim comes from.
