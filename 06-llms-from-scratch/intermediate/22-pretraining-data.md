# 6.22 Data for Pretraining

[Lesson 6.21](21-scaling-laws.md) treated every token as equal. They are not. The same model with the same compute ends at a different loss on raw web text than on cleaned text. This lesson follows web text from a raw crawl to a training set, and spends most of its depth on the step with real maths in it: finding near-duplicates among billions of documents without comparing every pair.

By the end you will be able to:

- name the stages from a Common Crawl archive to training tokens, and what each removes
- tell heuristic filters from classifier filters, and say how each goes wrong
- prove that MinHash estimates Jaccard similarity, and tune LSH bands with the S-curve
- test a near-duplicate finder on TinyStories with copies you planted

**You need:** Python sets and dictionaries, basic probability, and the TinyStories files of [lesson 6.3](../beginner/03-bpe-tokenizer.md). **Time:** about 2 hours with the lab.

The code is [`code/dedup_lab.py`](../code/dedup_lab.py). It has not been run on TinyStories yet; its `check` command tests every function on toy inputs. It needs only NumPy.

```bash
python code/dedup_lab.py check     # hand sums and toy inputs
python code/dedup_lab.py run       # planted near-copies in TinyStories, two LSH settings
python code/dedup_lab.py rules     # how many stories each Gopher rule would drop
```

## 1. The problem: the web is messy and repeats itself

The usual public source is **Common Crawl**, released as snapshots of the web. Each comes as **WARC** files, the raw HTTP responses with full HTML, and **WET** files, plain text already pulled out of that HTML.

The simple method is to train on the WET text. The FineWeb paper ([Penedo and others, 2024](https://arxiv.org/abs/2406.17557), opened 23 December 2026) found that WET files "retained too much boilerplate and menu text", and that text they extracted from the WARC files with `trafilatura` trained a clearly better model.

Repetition is the other problem. [Lee and others (2021)](https://arxiv.org/abs/2107.06499) (opened 23 December 2026) found a single 61-word sentence repeated 61,036 times in the C4 dataset. After deduplication their models emitted memorised training text about ten times less often, and they found train-test overlap in over 4% of the validation sets of standard datasets.

So there are two jobs: keep the text you want, and stop the model reading the same thing thousands of times.

## 2. The pipeline

| Stage | What it removes | Typical tool |
|---|---|---|
| Text extraction | HTML, menus, footers, banners | `trafilatura`, `resiliparse` |
| Language identification | Pages in unwanted languages | a fastText classifier |
| Heuristic filters | Spam, link lists, gibberish | hand-written rules |
| Classifier filters | Text unlike what you want to teach | a small trained model |
| Deduplication | Exact and near copies | hashing, MinHash with LSH |
| PII masking | E-mail and IP addresses | regular expressions |
| Decontamination | Overlap with your test sets | n-gram matching |

**Extraction** guesses which part of a page is the content. The DCLM paper ([Li and others, 2024](https://arxiv.org/abs/2406.11794), opened 23 December 2026) found `resiliparse` and `trafilatura` similar in quality, both clearly better than WET, with `resiliparse` about 8 times faster. At web scale, speed decides.

**Language identification** uses **fastText**, a very small model over character n-grams, fast enough to run on every page. FineWeb keeps a page if English scores at least 0.65. What you drop here the model never learns.

### Heuristic filters

Rules about simple statistics of a page. The best known come from the Gopher paper ([Rae and others, 2021](https://arxiv.org/abs/2112.11446), appendix A, opened 23 December 2026). A document is removed if:

- it has fewer than 50 or more than 100,000 words
- its mean word length is outside 3 to 10 characters
- the ratio of `#` symbols or of ellipses to words is above 0.1
- more than 90% of its lines start with a bullet, or more than 30% end with an ellipsis
- fewer than 80% of its words contain a letter
- it contains fewer than two of *the, be, to, of, and, that, have, with*

The last rule is neat: keyword pages and code rarely use two of these words, while almost any real English text does.

Rules are cheap and explainable. Their weakness is that they encode one idea of a good page. Run `python code/dedup_lab.py rules` and see which rule removes the most TinyStories. Short children's stories were not what the rules were written for, and the word-count rule can remove good text.

### Classifier filters

Train a model to tell "text like this" from random web text, and keep what it likes best.

- **DCLM** trained a fastText classifier with positives from OpenHermes 2.5 (instruction-style data) and high-scoring posts of the ELI5 subreddit, and random web text as negatives. It did best among the filters they compared, and they keep the top 10% of documents by its score.
- **FineWeb-Edu** asked Llama-3-70B-Instruct to score 460,000 pages for educational value from 0 to 5, trained a small regression head on an embedding model with 410,000 of those scores, and kept pages scoring 3 or more. On the other 50,000 the head reached an F1 of 82% against the large model's labels. Scoring all 15 trillion tokens of FineWeb took 6,000 H100 GPU hours, and left 1.3 trillion.

The second recipe is distillation ([lesson 6.26](26-distillation.md)) used for data: an expensive model labels a sample, a cheap one copies its judgement onto everything.

The risk is narrowness. A classifier keeps what looks like its positive examples. FineWeb-Edu chose its threshold as a trade-off between knowledge and reasoning benchmarks and others such as HellaSwag, a common-sense test.

## 3. Near-duplicates

Exact duplicates are easy: hash each document after folding case and spaces, and keep one per hash. Llama 3 ([Grattafiori and others, 2024](https://arxiv.org/abs/2407.21783), opened 23 December 2026) also removes any **line** seen more than 6 times in a bucket of 30 million documents, which catches cookie notices inside otherwise different pages.

The hard case is pages that are *almost* the same: one article on two sites, a template with a few words changed.

### Jaccard similarity of shingles

Cut each document into **shingles**, the set of all runs of $n$ consecutive words (FineWeb uses $n = 5$), and compare sets with the **Jaccard similarity**:

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

It is 1 for identical sets and 0 for disjoint ones. Runs of words make order count: the same 200 words in another order share few 5-word runs.

We cannot just compute it for all pairs. For $n$ documents there are $n(n-1)/2$ pairs: $199{,}990{,}000$ for the 20,000 stories of our lab, and about $5 \times 10^{17}$ for a billion pages.

### MinHash: a short summary that keeps Jaccard

Take a random hash function $h$, which acts like shuffling all possible shingles into a random order. For a set $A$ keep only $\min_{x \in A} h(x)$, its **MinHash**.

**The claim.** $P\big(\min h(A) = \min h(B)\big) = J(A, B)$.

**The proof.** Look at $A \cup B$. In a random order each of its elements is equally likely to come first. Call it $x$. It is the smallest element of every set that contains it.

- If $x$ is in both sets, both minimums are $h(x)$: a match.
- If $x$ is in only one, that set's minimum is $h(x)$ and the other's is larger: no match.

So they match exactly when the first element of the union is in the intersection, which happens with probability $|A \cap B| / |A \cup B|$.

**By hand.** $A = \{a, b, c, d\}$, $B = \{b, c, d, e\}$: union 5, intersection 3, $J = 0.6$. If the order is $c, e, a, b, d$, both sets' first element is $c$: a match. If the order starts with $a$, $A$'s minimum is $a$, which $B$ lacks: no match. Three of the five possible first elements give a match.

One MinHash is a coin flip with probability $J$. With $k$ independent hash functions, the share that match estimates $J$. It is a mean of $k$ yes-or-no outcomes, so its standard deviation is

$$
\sqrt{\frac{J(1-J)}{k}}
$$

FineWeb uses $k = 112$. At $J = 0.8$ that is $\sqrt{0.16/112} = 0.038$. A document is now 112 numbers, and two signatures estimate their Jaccard to within a few hundredths.

A cheap stand-in for a random order is $h(x) = (a x + b) \bmod p$ with random $a, b$ and a prime $p$, applied to a fixed hash of each shingle. It is not truly random, which is one reason the lab checks the results against theory.

### LSH: only look at likely pairs

**Locality-sensitive hashing (LSH)** finds likely pairs without comparing all of them. Split each signature of $k = b \times r$ values into $b$ **bands** of $r$ values. For each band, bucket documents by the exact values in that band. Two documents that share a bucket in at least one band are a **candidate pair**, and only candidates are compared properly.

For two documents with Jaccard $s$:

- one band matches completely with probability $s^r$
- all $b$ bands fail with probability $(1 - s^r)^b$

so

$$
P(\text{candidate}) = 1 - (1 - s^r)^b
$$

### The S-curve by hand

With $b = 20$, $r = 5$ (100 hashes):

| $s$ | $s^5$ | $(1 - s^5)^{20}$ | $P(\text{candidate})$ |
|---|---|---|---|
| 0.8 | 0.32768 | 0.00036 | **0.9996** |
| 0.5 | 0.03125 | 0.5299 | **0.4701** |
| 0.3 | 0.00243 | 0.9525 | **0.0475** |

Pairs at 0.8 are almost always caught, pairs at 0.3 almost never, and in between the curve rises steeply in an S shape. The steep part is where one band out of $b$ tries is likely to match, $b \cdot s^r \approx 1$:

$$
s^* \approx \left(\frac{1}{b}\right)^{1/r} = \left(\frac{1}{20}\right)^{1/5} = 0.549
$$

**Choosing $b$ and $r$.** More rows per band move the curve right and make it steeper. More bands move it left. FineWeb uses 14 bands of 8, so $s^* = (1/14)^{1/8} = 0.719$, aimed at pages at least 75% similar.

| $s$ | 0.5 | 0.6 | 0.7 | 0.75 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|
| $b = 20, r = 5$ | 0.470 | 0.802 | 0.975 | 0.996 | 1.000 | 1.000 |
| $b = 14, r = 8$ | 0.053 | 0.211 | 0.565 | 0.772 | 0.924 | 1.000 |

The first setting catches nearly everything above 0.7, but makes about half the pairs at 0.5 into candidates you pay to check. The second checks far fewer, and misses about a quarter of pairs at 0.75. Decide which mistake costs more.

**Clusters.** If A matches C and B matches C, FineWeb puts all three in one cluster and keeps one document. Joining such chains is done with a **union-find** structure.

### More deduplication is not always better

FineWeb first deduplicated all 96 snapshots against each other. For the oldest snapshots this removed up to 90% of the data, and the model barely improved. Training on one old snapshot's kept 10% and its removed 90% (deduplicated on its own) separately, the removed part made the better model; the kept part had more ads and keyword lists. Their hypothesis is that good pages get copied across crawls, so global deduplication leaves the pages nobody copied. Deduplicating each snapshot on its own matched the RefinedWeb dataset. Deduplication changes *which* data remains, so measure it with a model, not a count.

## 4. Personal data and test sets

**PII**, personally identifiable information, is all over the web. FineWeb anonymises e-mail addresses and public IP addresses with patterns, and so does our `mask_pii`. Patterns catch formats, not meaning: a phone number in words passes through, and a careless IP pattern would also mask a version number like 1.2.3.4. Masking reduces what a model can repeat; it does not make a dataset safe.

**Decontamination.** If a benchmark is in the training data, a high score may be memory. The GPT-3 paper ([Brown and others, 2020](https://arxiv.org/abs/2005.14165), opened 23 December 2026) flagged a test example as possibly contaminated if it shared any 13-word run with the training data. They meant to remove overlaps before training, report that a bug left part of them in, and analysed the effect afterwards instead. Remove overlaps before training, and check that the removal ran. Our `contaminated` applies the 13-gram rule to one document; [lesson 6.20](20-evaluating-base-models.md) measures a whole test set.

## 5. Mixtures

A training set mixes sources, and the weights are a choice. In the GPT-3 paper's Table 2.2, filtered Common Crawl had 410 billion tokens and 60% of a 300 billion token run: $0.6 \times 300 / 410 = 0.44$ passes, as the table lists. Small sources thought to be good, such as Wikipedia, were **upsampled**: read more than once.

Llama 3 reports a final mix of roughly 50% general knowledge, 25% mathematics and reasoning, 17% code and 8% multilingual tokens, chosen with small scaling experiments, the method of lesson 6.21 applied to mix weights. Near the end it **anneals**: as the learning rate falls, it upsamples small sets of high-quality code and mathematics, keeping the training sets of common benchmarks out of them.

Lesson 6.21 noted that up to about 4 epochs of repeated data were found close to as good as fresh data. That limits upsampling.

## 6. Synthetic data

Our own dataset is synthetic: the [TinyStories card](https://huggingface.co/datasets/roneneldan/TinyStories) (opened 23 December 2026) says its stories were generated by GPT-3.5 and GPT-4. Simple, regular text is why a 6 million parameter model can learn it.

- **Rephrasing can help.** WRAP ([Maini and others, 2024](https://arxiv.org/abs/2401.16380)) rewrites web pages in styles like "Wikipedia" or "question and answer" and trains on real and rewritten text together; on C4 they report about 3 times faster pretraining.
- **Replacing real data hurts.** [Shumailov and others (2023)](https://arxiv.org/abs/2305.17493) trained each model on the last one's output and saw the tails of the distribution vanish, **model collapse**. [Gerstgrasser and others (2024)](https://arxiv.org/abs/2404.01413) found collapse when synthetic data *replaces* real data, and none when it *accumulates* alongside it. (All three opened 23 December 2026.)

Keep real data in the mix, mark which documents are synthetic, and test against real held-out text.

## 7. Licences and provenance

Web text is not free of rights by default. Datasets carry licences: TinyStories is CDLA-Sharing-1.0 and FineWeb-Edu is ODC-By, according to their Hugging Face cards. Those cover the *dataset*, not necessarily every page inside it, and code repositories carry their own licences.

Keep **provenance** with every document: source, URL, snapshot, licence and the filters it passed. When a rule changes or someone asks for removal, you can then find and rebuild exactly the affected part.

## 8. The code

The MinHash signature applies every hash function to every shingle at once:

```python
PRIME = (1 << 31) - 1

def minhash(shingle_set, hashers):
    a, b = hashers                     # one random (a, b) per hash function
    x = np.fromiter((base_hash(s) for s in shingle_set), dtype=np.uint64, count=len(shingle_set))
    return ((a[:, None] * x[None, :] + b[:, None]) % PRIME).min(axis=1)
```

`base_hash` uses `hashlib.blake2b`, because Python's `hash` changes for strings on every run, which would make the lab impossible to repeat. The prime is below $2^{31}$ so `a * x` stays inside 64 bits.

```python
def lsh_candidates(signatures, bands, rows):
    pairs = set()
    for band in range(bands):
        buckets = defaultdict(list)
        for doc, row in enumerate(signatures[:, band * rows:(band + 1) * rows]):
            buckets[row.tobytes()].append(doc)
        for docs in buckets.values():
            pairs.update((docs[i], docs[j]) for i in range(len(docs)) for j in range(i + 1, len(docs)))
    return pairs
```

`clusters` joins pairs with union-find. The file also has `gopher_rules`, `mask_pii`, `contaminated` and `exact_key`.

`python code/dedup_lab.py check` tests the S-curve values and thresholds above, the toy Jaccard of 0.6, that 4,000 MinHashes of two sets with $J = 0.5$ agree on a share within four standard deviations of 0.5, that identical sets always become candidates, that clusters join chains, that a version number is not masked, and that a plain story passes every Gopher rule.

## 9. The tool people use at work

FineWeb was built with [datatrove](https://github.com/huggingface/datatrove), its authors' library, which runs extraction, filters and MinHash deduplication as steps across many machines. On one machine, [`datasketch`](https://ekzhu.com/datasketch/lsh.html) (docs opened 23 December 2026) has MinHash and LSH ready made:

```python
from datasketch import MinHash, MinHashLSH

lsh = MinHashLSH(num_perm=100, params=(20, 5))   # 20 bands of 5 rows
for key, shingle_set in documents.items():
    m = MinHash(num_perm=100)
    for s in shingle_set:
        m.update(s.encode("utf8"))
    lsh.insert(key, m)
```

It can also pick $b$ and $r$ itself from a target `threshold`, weighing false candidates against misses. If you let it, find out which it picked and draw their S-curve.

## 10. The lab: planted near-copies

**Question.** For two LSH settings, what share of near-copies at each similarity is caught, and does it follow the S-curve?

**Data.** The first 20,000 stories of `TinyStories-train.txt`. We add a changed copy of 1,000 of them, chosen at random, replacing 0%, 2%, 5%, 10%, 15%, 20% or 30% of the words with random words from the corpus. Because we planted them, we know every true pair.

**Compared.** The same 112 MinHashes per story, banded as $b = 20, r = 5$ (the first 100) and as FineWeb's $b = 14, r = 8$.

**Honest test.** Each planted pair's true Jaccard is computed exactly from its shingle sets, not from signatures. Pairs are binned by Jaccard in steps of 0.1, and each bin reports its count, so you can judge noise: a share from $m$ pairs has a standard deviation near $\sqrt{P(1-P)/m}$. Seeds are fixed.

**Scores.** Per bin, the share caught against the S-curve at the bin's mean Jaccard. Per setting, the number of candidate pairs, and how many non-planted candidates are really above the threshold.

> Run it yourself: `python code/dedup_lab.py run` (with `data/TinyStories-train.txt` in place)

| You see | It means |
|---|---|
| Caught shares within about two standard deviations of theory in every bin | Code and maths agree; the S-curve is a safe guide for choosing $b$ and $r$ |
| A bin far below theory | Check the hash code first: a biased family or an overflow in `a * x` breaks the independence the proof needs |
| Many non-planted candidates above the threshold | TinyStories has natural near-copies. It was generated from prompts, and similar prompts give similar stories. Read some pairs |
| Many non-planted candidates far below the threshold | False candidates you pay to check. Compare the two settings |
| $b = 14, r = 8$ misses pairs near 0.7 that $b = 20, r = 5$ catches | Expected from the table in section 3 |

Random word swaps are not how real pages get copied. The lab tests the machinery, not how well 5-word shingles match real copying (exercise 5).

## 11. Where it breaks

**1. Short documents.** A 40-word story has 36 shingles, and one changed word removes up to 5 of them. One threshold treats short and long documents differently.

**2. Shared boilerplate.** Two different articles with one long footer can look similar. Remove repeated lines before deduplicating documents.

**3. Order and scope.** Deduplicate before filtering and you waste compute on pages you will drop; deduplicate globally and, as FineWeb found, you may keep the worse pages.

**4. Filters that agree with themselves.** Classifiers keep one style; rules built for web pages drop short stories. Read samples of what each stage throws away.

**5. New test sets.** Decontamination covers the benchmarks you listed. Keep the n-gram index to check new ones later.

## Exercises

**1. By hand.** $A = \{1, 2, 3, 4, 5, 6\}$, $B = \{4, 5, 6, 7\}$. What is $J$? (Answer: $3/7 = 0.429$, which is also the share of MinHashes that should match.)

**2. By hand.** With $b = 20, r = 5$, what is $P(\text{candidate})$ at $s = 0.6$? (Answer: $0.6^5 = 0.0778$, $(1 - 0.0778)^{20} = 0.198$, so 0.802.)

**3. Choose a setting.** With 128 hashes, which of $b = 32, r = 4$; $b = 16, r = 8$; $b = 8, r = 16$ puts the steep part nearest 0.8? (Answer: thresholds $(1/32)^{1/4} = 0.42$, $(1/16)^{1/8} = 0.71$, $(1/8)^{1/16} = 0.88$. The last two are closest, one on each side; draw both curves before choosing.)

**4. Estimate error.** How many hashes give a standard deviation of 0.02 at $J = 0.5$? (Answer: $0.25/k = 0.0004$, so $k = 625$.)

**5. Harder: real copies.** Change `mutate` to move a paragraph, or to add a fixed 30-word footer, and rerun. Which copies do 5-word shingles catch? Then try $n = 3$ and $n = 8$.

## Check yourself

<details>
<summary>Why does one MinHash match with probability exactly J?</summary>

They match exactly when the first element of the union, in the random order, is in both sets. Every element of the union is equally likely to come first.
</details>

<details>
<summary>You want fewer false candidates. Add bands or rows?</summary>

Rows. Longer bands match by chance less often, which moves the curve right and steepens it. You then catch fewer true pairs near the threshold.
</details>

<details>
<summary>A classifier filter raises knowledge scores and lowers a common-sense one. Why?</summary>

The kept data has narrowed towards the classifier's positive examples. Lower the threshold or widen the positives, and watch both scores.
</details>

## Summary

- WARC to tokens: extract, identify the language, filter by rules and by classifier, deduplicate, mask PII, decontaminate. Each step can remove the wrong thing.
- In DCLM, a model-based filter beat the other filters it was compared with. Such filters risk narrowing the data.
- One MinHash matches with probability $J$. With LSH, a pair at $s$ becomes a candidate with probability $1 - (1 - s^r)^b$: for $b = 20, r = 5$, 0.9996 at 0.8, 0.4701 at 0.5, 0.0475 at 0.3, steepest near 0.549.
- Deduplication changes which data remains. Measure it with a model.
- Mix weights, upsampling, annealing and synthetic data are choices. Keep real data in the mix and keep provenance.

**Next: [6.23 Encoders: BERT, Labels and Tags](23-encoders.md).** The filters that decide what a model reads are small classifiers. Next we build the kind of model that is best at labels: one that reads the whole text in both directions.

## Further reading

- Penedo and others, [*The FineWeb Datasets*](https://arxiv.org/abs/2406.17557) (2024). Every stage of a web pipeline, each tested with a model.
- Leskovec, Rajaraman and Ullman, *Mining of Massive Datasets*, chapter 3. The textbook treatment of MinHash and LSH.
- Li and others, [*DataComp-LM*](https://arxiv.org/abs/2406.11794) (2024). Controlled comparisons of extraction, filters and deduplication.
