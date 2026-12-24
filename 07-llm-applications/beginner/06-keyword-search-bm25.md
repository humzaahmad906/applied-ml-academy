# 7.6 Keyword Search: BM25 from Scratch

Every RAG system starts with a search. If the search misses the right passage, the language model never sees it, and no prompt can fix that. So before we touch embeddings, we will build the search method that has been the standard starting point for decades: **BM25**. It needs no training and no GPU, and you can write it in about 30 lines.

By the end you will be able to:

- explain every part of the BM25 formula and say why it is there
- build a working BM25 search engine with plain Python
- measure a search engine with recall@10, MRR and nDCG
- say when BM25 will fail, before it fails in front of a user

**You need:** basic Python, and what a logarithm is (lesson [2.6](../../02-maths-for-ml/beginner/06-chain-rule-exp-log.md)). **Time:** about 2 hours with the lab.

All numbers in this lesson come from running [`code/bm25_lab.py`](../code/bm25_lab.py) or small checks built on it. Run it yourself and compare.

## 1. The problem

We have a pile of documents and a question in plain words. We want the 10 documents most likely to answer it, best first.

The dataset is the **Cranfield collection**: 1,400 short summaries of aircraft research papers, plus 225 real questions. For each question, experts marked which documents are relevant. That last part matters most. It means we can measure our search instead of guessing.

```bash
git clone --depth 1 https://github.com/oussbenk/cranfield-trec-dataset
uv pip install numpy nltk
python code/bm25_lab.py cranfield-trec-dataset
```

We will follow question 1 through the whole lesson:

> what similarity laws must be obeyed when constructing aeroelastic models of heated high speed aircraft

(*Aeroelastic* means how a structure bends and shakes in moving air.)

First we cut text into **tokens**, the small units we match on. Here a token is any run of letters or digits, in lower case:

```python
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())
```

## 2. First try: count the words

The simplest idea is to score a document by how many times the question's words appear in it.

It does very badly. The top result for question 1 is a paper called "on the flow in a reflected shock tunnel". It has nothing to do with the question. It scores 46 because it is the longest document in the set (662 tokens), so it contains a lot of "of" and "be".

This one failure shows three separate problems:

1. **Common words count as much as rare ones.** "of" is worth the same as "aeroelastic".
2. **Repeats count forever.** The 40th "of" adds as much as the first.
3. **Long documents win** just by being long.

BM25 is three fixes, one for each problem. We will build them in that order.

## 3. Fix 1: rare words are worth more (IDF)

"of" is in 1,394 of our 1,400 documents. Finding it tells us nothing. "aeroelastic" is in 16. Finding it tells us a lot.

So we give each word a weight, called **IDF** (inverse document frequency). Let $N$ be the number of documents and $n$ the number that contain the word:

$$
\text{IDF} = \ln\left(1 + \frac{N - n + 0.5}{n + 0.5}\right)
$$

> Optional, go deeper: where the formula comes from. You can read on at "Here are real values from our data".

**Where does this come from?** Start with a fair question: how much more likely is this word in a relevant document than in an irrelevant one? Let $p$ be the chance that a relevant document contains the word, and $q$ the chance that an irrelevant one does. Probability theory gives the weight as a log of odds:

$$
w = \ln \frac{p\,(1-q)}{q\,(1-p)}
$$

Before the search we do not know which documents are relevant, so we make two guesses:

- We know nothing about $p$, so take $p = 0.5$. Then $p/(1-p) = 1$ and it disappears.
- Nearly all documents are irrelevant to any one question, so $q \approx n/N$.

That leaves

$$
w = \ln\frac{1-q}{q} = \ln\frac{N-n}{n}
$$

Add 0.5 to the top and bottom so we never divide by zero. One problem is left: if a word is in more than half the documents, the fraction drops below 1 and the log goes negative. A matching word would then *lower* the score. Adding 1 inside the log keeps it above zero. That is the formula above, and it is the version used by Lucene, the search library inside Elasticsearch and OpenSearch.

Here are real values from our data:

| Word | Documents containing it | IDF |
|---|---|---|
| of | 1,394 | 0.00 |
| flow | 702 | 0.69 |
| boundary | 460 | 1.11 |
| aeroelastic | 16 | 4.44 |
| slipstream | 14 | 4.57 |

Look at "flow". In normal English it is a useful word. In a pile of aircraft papers it is nearly noise. IDF worked that out from the data alone, without a list of words to ignore.

## 4. Fix 2: repeats matter less and less (saturation)

If a document says "flutter" twice, that is better evidence than once. If it says it 40 times instead of 39, nobody cares. We want a curve that climbs fast, then flattens.

Let $f$ be the number of times the word appears in the document. BM25 uses

$$
\frac{f\,(k_1 + 1)}{f + k_1}
$$

Check how it behaves with the usual value $k_1 = 1.2$:

| $f$ | 1 | 2 | 4 | 10 | 100 |
|---|---|---|---|---|---|
| score | 1.00 | 1.38 | 1.69 | 1.96 | 2.17 |

- One mention always gives exactly 1, because the $k_1 + 1$ on top cancels the bottom.
- However many times the word appears, the score never reaches $k_1 + 1 = 2.2$.

This ceiling does something important. **No single word can take over the score.** A document matching three different question words usually beats one that repeats a single word 50 times. That is what we want, and it also blunts keyword stuffing.

$k_1$ sets how fast the curve flattens:

- $k_1 = 0$: the score is 1 if the word is there at all. Repeats are ignored.
- $k_1$ very large: the curve becomes a straight line, and we are back to plain counting.

## 5. Fix 3: be fair about length

Three mentions of "flutter" in a 50-word summary means the summary is about flutter. Three mentions in a 600-word one might be a side remark.

But there are two reasons a document can be long, and they need opposite treatment:

- **It is wordy.** Same content, more words. We should correct for length.
- **It covers more.** Really more content. We should not punish it.

We cannot tell which one we have, so BM25 goes part of the way, using a setting $b$ between 0 and 1. Let $L$ be the document's length and $\bar{L}$ the average length:

$$
B = 1 - b + b\,\frac{L}{\bar{L}}
$$

With $b = 0$, length is ignored. With $b = 1$, we correct fully. The usual value is $b = 0.75$. An average-length document always gets $B = 1$, so nothing changes for it.

Now multiply $k_1$ by $B$ in the curve from fix 2. In a long document $B$ is above 1, so the curve climbs more slowly and each mention is worth less.

![BM25 score against word count, for short, average and long documents](../images/bm25-saturation.svg)

All three curves head for the same ceiling. Length changes how quickly you get there, not how high you can go.

## 6. The whole formula

Put the three fixes together and add up over the words of the question $Q$:

$$
\text{score}(D, Q) = \sum_{w \in Q}
\underbrace{\ln\left(1 + \frac{N - n_w + 0.5}{n_w + 0.5}\right)}_{\text{rare words count more}}
\cdot
\underbrace{\frac{f_w\,(k_1 + 1)}{f_w + k_1\left(1 - b + b\,L/\bar{L}\right)}}_{\text{repeats flatten, length is fair}}
$$

If you forget the formula, remember the three problems. You can rebuild it from them.

### Work one out by hand

Four tiny documents, and the question **"wing flutter"**:

| | Document | Length |
|---|---|---|
| 1 | the engine makes noise | 4 |
| 2 | the wing and the tail and the body | 8 |
| 3 | wing flutter at high speed | 5 |
| 4 | flutter flutter flutter flutter of the panel in the long wind tunnel report | 13 |

The average length is $30/4 = 7.5$. Each question word is in 2 of the 4 documents, so both have $\text{IDF} = \ln(1 + 2.5/2.5) = 0.693$.

**Document 3.** $B = 0.25 + 0.75 \times 5/7.5 = 0.75$. Each word appears once:

$$
0.693 \times \frac{1 \times 2.2}{1 + 1.2 \times 0.75} = 0.803
$$

Two words match, so the total is **1.605**.

**Document 4.** $B = 0.25 + 0.75 \times 13/7.5 = 1.55$. "flutter" appears 4 times:

$$
0.693 \times \frac{4 \times 2.2}{4 + 1.2 \times 1.55} = \mathbf{1.041}
$$

Document 3 wins with two mentions against four, because it matches *both* words. Plain counting would have picked document 4.

## 7. Build it

Going through all 1,400 documents for every question is wasteful, because most of them contain none of the rare words. So we prepare an **inverted index** first. It works like the index at the back of a book: for each word, a list of the documents that contain it, with the counts.

```python
class BM25:
    def __init__(self, docs, k1=1.2, b=0.75, tokenizer=tokenize):
        self.k1, self.b, self.tokenizer = k1, b, tokenizer
        self.postings = defaultdict(list)          # term -> [(doc_id, count), ...]
        self.length = {}
        for doc_id, text in docs.items():
            tokens = tokenizer(text)
            self.length[doc_id] = len(tokens)
            for term, count in Counter(tokens).items():
                self.postings[term].append((doc_id, count))
        self.n = len(docs)
        self.avg_len = sum(self.length.values()) / self.n

    def idf(self, term):
        df = len(self.postings.get(term, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query, k=10):
        scores = defaultdict(float)
        for term in self.tokenizer(query):
            idf = self.idf(term)
            for doc_id, tf in self.postings.get(term, ()):
                norm = 1 - self.b + self.b * self.length[doc_id] / self.avg_len
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
```

Three details are easy to miss:

- We use `self.postings.get(term, ())`, not `self.postings[term]`. On a `defaultdict`, square brackets would quietly add every unknown word to the index.
- We never look at documents with no matching word. That is where the speed comes from.
- Ties are broken by document number, so two runs always give the same order.

**Is it correct?** Do not trust your own maths. Check it against something else. We compared every score, for all 225 questions, with the `bm25s` library in its `lucene` mode. That library leaves out the constant $k_1 + 1$, which does not change the order. After putting it back, the largest difference was 0.00002, which is rounding.

### Look inside one result

The best match for question 1 is document 184, "scale models for thermo-aeroelastic research", with a score of 23.07. It is relevant. Here is where the points come from:

| Word | Times in document | IDF | Points |
|---|---|---|---|
| aeroelastic | 3 | 4.44 | 7.14 |
| similarity | 3 | 3.32 | 5.34 |
| models | 2 | 3.08 | 4.36 |
| aircraft | 1 | 2.98 | 3.11 |
| when | 1 | 1.81 | 1.89 |
| be | 4 | 0.71 | 1.22 |
| of | 5 | 0.00 | 0.01 |

This is a real strength of BM25. You can explain every result to a user, a colleague or an auditor. Embeddings cannot do this.

It shows a weakness too. "when" earned 1.89 points for nothing. It is rare in research papers, so IDF thinks it is important.

## 8. Measure it

"The results look good" is not a measurement. We use three numbers. Each looks at the top 10 results and is averaged over all questions.

- **Recall@10.** Of all the relevant documents, what share is in the top 10? For RAG this usually matters most, because the model can only use what we hand it.
- **MRR@10** (mean reciprocal rank). One divided by the position of the first relevant result. First place gives 1, second gives 0.5, tenth gives 0.1.
- **nDCG@10** (normalised discounted cumulative gain). Every relevant result earns points, and fewer the further down it sits: $1/\log_2(\text{position} + 1)$. We then divide by the best possible total, so a perfect list scores 1.

**A quick example.** A question has 2 relevant documents, and we find them at positions 1 and 3.

- Recall@10 is $2/2 = 1$.
- MRR@10 is $1/1 = 1$.
- For nDCG, we earned $1/\log_2 2 + 1/\log_2 4 = 1.5$. The best possible, positions 1 and 2, is $1 + 1/\log_2 3 = 1.631$. So nDCG is $1.5/1.631 = 0.92$.

Only nDCG noticed that the second document could have been higher.

### The results

| Method | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| Count the words | 0.026 | 0.058 | 0.026 |
| Count x IDF | 0.262 | 0.402 | 0.249 |
| **BM25** | **0.367** | **0.494** | **0.349** |

IDF alone takes us from useless to usable. The other two fixes together add 40% more nDCG on top.

Now switch the parts off one at a time, to see what each one earns:

| BM25 with... | nDCG@10 |
|---|---|
| everything on ($k_1 = 1.2$, $b = 0.75$) | 0.349 |
| full length correction ($b = 1$) | 0.344 |
| almost no saturation ($k_1 = 1000$) | 0.325 |
| no length correction ($b = 0$) | 0.313 |
| repeats ignored ($k_1 = 0$) | 0.280 |

Every change makes it worse, so each part is doing work. This kind of test is called an **ablation**. Use it whenever someone tells you that every piece of their system is needed.

### A trap in this dataset

The question file numbers its questions 1, 2, 4, 8, 9 and so on, up to 365. The answer file numbers them 1 to 225, by position. If you join the two on the printed number, the code runs, nothing crashes, and nDCG@10 falls from 0.349 to 0.016.

When a score looks far too low, check the join before you blame the model.

## 9. Two ways to improve it

### Stemming

To BM25, "heated", "heating" and "heat" are three unrelated words. A **stemmer** cuts words down to a shared root, so all three become "heat".

| | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| BM25 | 0.367 | 0.494 | 0.349 |
| BM25 + stemming | 0.388 | 0.521 | 0.374 |

Is +0.024 real, or luck? We only have 225 questions. To find out, we use the **bootstrap**: pick 225 questions at random, allowing repeats, work out the average gain, and do that 10,000 times. The middle 95% of those gains runs from +0.008 to +0.042. Zero is outside that range, so the gain is probably real.

Stemming has a cost. The Porter stemmer turns both "university" and "universe" into "univers". It also leaves "theory" as "theori" and "theoretical" as "theoret", so those two still do not match. Never stem product codes or names.

### Tuning k1 and b

We tried 24 combinations on the odd-numbered questions, keeping the even ones aside for a fair test. The winner was $k_1 = 1.2$, $b = 0.75$, exactly the defaults. Tuning gained nothing here.

That is a useful result. Start with the defaults, and spend your time on tokenizing and chunking first. Tuning is more likely to pay when your documents are unusual, for example very short product titles.

If you do tune, **never report the score on the same questions you tuned on.** It will look better than it really is.

## 10. Where BM25 breaks

BM25 matches words, not meaning. Question 35 shows it clearly:

> are there any papers dealing with acoustic wave propagation in reacting gases

Three documents are relevant. BM25 ranks them 53rd, 77th and 560th. The first is titled "viscosity effects in **sound** waves of finite amplitude". The question says *acoustic* and the paper says *sound*. To BM25 those have nothing in common.

This is called **vocabulary mismatch**, and it is the reason embeddings exist. It is not rare: for 33 of our 225 questions, BM25 puts nothing relevant in the top 10.

There is good news in the same data. Recall@10 is 0.367, but recall@100 is 0.696. Many of the "missing" documents were found, just ranked too low. That is why real systems fetch many results cheaply, then sort them again with a slower and smarter model. We build that in lesson 7.13.

| BM25 is strong on | BM25 is weak on |
|---|---|
| Error codes, part numbers, IDs | Synonyms (acoustic and sound) |
| Names and rare terms | Questions worded unlike the document |
| New jargon no model was trained on | Questions in another language |
| Explaining why a result matched | Word order ("dog bites man" and "man bites dog" score the same) |

**The labels are not perfect either.** For question 1, BM25 puts document 486 second. Its title is "similarity laws for aerothermoelastic testing". The answer file says it is *not* relevant. Read it and decide for yourself. When your score looks low, read some of the "wrong" answers. Sometimes the label is what is wrong.

## 11. In production

You would not ship our Python class. Common choices:

| Tool | Use it when |
|---|---|
| `bm25s` | You want fast BM25 inside a Python program |
| Elasticsearch or OpenSearch | You need filters, updates and many machines |
| Postgres full-text search | Your data is already in Postgres. Note that its built-in ranking is **not** BM25 |

Three mistakes to avoid:

**1. Different tokenizing for documents and questions.** If you stem one and not the other, matches quietly disappear. Use one function for both, as our class does.

**2. Assuming every "BM25" is the same.** We ran the popular `rank_bm25` library (`BM25Okapi`) with the same $k_1$ and $b$. It scored 0.335 nDCG@10 against our 0.349. The reason is IDF. For words in more than half the documents, it replaces the negative weight with a fixed positive one. So "the", "of" and "flow" all get a weight of 1.43, where ours are 0.01, 0.00 and 0.69. The noise words are back. If you switch library, measure again.

**3. Splitting codes apart.** Our tokenizer turns `ERR-4012` into `err` and `4012`, so it can match the wrong error. If your documents are full of codes, keep each one as a single token and test it.

**How fast is it?** On our small set, the index answers a question in about 2.4 ms. Checking every document takes about 34 ms. The gap grows with more documents, because rare words still have short lists. Common words have long lists, and those are what slow a big index down.

## Exercises

**1. By hand.** In the four-document example, work out the score of document 2 for "wing flutter". (Answer: 0.675)

**2. Drop the common words.** Write a tokenizer that ignores about 30 words like "the", "of" and "what". Does nDCG@10 improve? IDF already gives "of" a weight of zero, so why would it help at all? Look at the table in section 7 for a hint.

**3. Fix the codes.** Change `tokenize` so `ERR-4012` stays whole *and* its parts can still be found. Write three tests for it.

**4. Read the failures.** Take five questions where BM25 finds nothing relevant in the top 10. For each one, read a relevant document and write down the cause: different words, a vague question, or a doubtful label. How many could better keyword search fix?

**5. Harder.** Titles matter more than body text. Load each document's title separately and count title words three times. Tune that number on the odd questions, and report on the even ones with a bootstrap range.

## Check yourself

<details>
<summary>Why can one repeated word not dominate a BM25 score?</summary>

Its contribution can never go above IDF x (k1 + 1), however often it appears.
</details>

<details>
<summary>What do k1 = 0 and b = 0 each switch off?</summary>

k1 = 0 ignores repeats, so a word is either there or not. It also makes b useless, because b only acts through k1. b = 0 ignores document length.
</details>

<details>
<summary>Your RAG bot gives wrong answers, and recall@10 is 0.4. Do you change the prompt?</summary>

No. Most of the relevant text never reaches the model. Fix the search first.
</details>

<details>
<summary>When would you pick BM25 over embeddings?</summary>

When exact terms matter (codes, names, part numbers), when you need to explain results, or when you have no labelled data and need a solid baseline today. In practice you often run both.
</details>

## Summary

- BM25 is three fixes to counting words: rare words count more, repeats flatten out, and length is treated fairly.
- On Cranfield it scores 0.349 nDCG@10, against 0.026 for plain counting. Stemming takes it to 0.374.
- It misses synonyms completely. "acoustic" does not find "sound".
- Always measure, always test on questions you did not tune on, and always read some failures.

**Next: [7.7 Embeddings: Search by Meaning](07-embeddings.md).** We teach a model that "acoustic" and "sound" belong together, and run it on the same 225 questions to see whether it really beats what you built today.

## Further reading

- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009). The full derivation, by one of the inventors.
- Manning, Raghavan and Schütze, *Introduction to Information Retrieval* (2008). Free online. Chapters 6, 8 and 11.
- [Lucene BM25Similarity](https://lucene.apache.org/core/8_10_0/core/org/apache/lucene/search/similarities/BM25Similarity.html). The formula used in production.
