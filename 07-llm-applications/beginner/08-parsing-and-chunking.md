# 7.8 Parsing and Chunking

So far our documents were short and clean. Real ones are 40-page PDFs. Before you can search them, you have to get the text out (**parsing**), and cut it into pieces small enough to search and to hand to a model (**chunking**). Each piece is a **chunk**.

Both jobs can ruin a RAG system without a single error message. There is also a lot of advice about chunk size. We will test it.

By the end you will be able to:

- explain why text comes out of a PDF in the wrong order, and fix it
- cut documents by size, by sentence and by structure
- work out how often a cut destroys an answer (optional, section 4)
- compare chunk sizes fairly, and pick one from a table instead of from habit

**You need:** lessons 7.6 and 7.7. **Time:** about 2 hours with the lab.

Every number comes from [`code/chunking_lab.py`](../code/chunking_lab.py), and the full output is in [`code/results/chunking_lab.txt`](../code/results/chunking_lab.txt). It takes about 11 minutes on a laptop, mostly for the embeddings.

```bash
mkdir ~/qasper && cd ~/qasper
curl -O https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz
curl -O https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz
for f in *.tgz; do tar xzf $f; done
cd -        # back to the course folder
uv pip install numpy pypdf pdfplumber matplotlib sentence-transformers
python code/chunking_lab.py ~/qasper
```

## 1. A table cut in half

Here is a made-up delivery guide with a price table for 24 countries. We cut it the simplest way: every 100 tokens, wherever that lands. Then we search it with BM25 for this question:

> What does a 5 kg parcel to Norway cost?

This is the chunk that holds the answer:

```text
8 | 13 | 22 | 4 |
| Latvia | 10 | 16 | 29 | 5 |
...
| Norway | 12 | 21 | 39 | 5 |
...
```

Is it 12, 21 or 39? The column names are in another chunk, so neither you nor the model can tell. The first row is worse: it has lost its country.

The search did badly too. This chunk came fourth. First place went to the chunk with some of the column names and no Norway. It matches "kg" and "to", and the "5" in our question matches a delivery time of 5 days.

We counted how many of the 24 rows share a chunk with the column names:

| Method | Size 100 | Size 200 |
|---|---|---|
| Cut every N tokens | 0 | 6 |
| Our `chunk()`, built below | 24 | 24 |

A language model may just pick a number and sound sure. So let us do both jobs properly, starting with the text.

## 2. What a PDF really stores

A PDF is a drawing. It says "put these letters at this position", not "this is a paragraph". The [pypdf documentation](https://pypdf.readthedocs.io/en/stable/user/extract-text.html) says: "PDF files don't contain a semantic layer" (checked December 2026).

Here is the start of a real one:

```text
BT /F116 14.3462 Tf 162.075 752.139 Td [(A)-250(Dataset)-250(of)-250(Inf)25(ormation-Seeking)...
```

Use font F116 at size 14.3. Go to position (162, 752). Draw "A", move a little, draw "Dataset". There are no spaces, only moves. Even "Information" is in two parts. Everything else must be guessed from the positions:

| You want | You guess it from |
|---|---|
| A space | A gap between letters |
| A line | Words at the same height |
| A column | An empty strip down the page |
| A heading | Larger or bolder letters |
| A table | Words that line up in both directions |

### Reading order

Many papers, contracts and reports have two columns. If you collect words by height, from the left edge to the right edge, you get half of one sentence followed by half of another:

> tions by their target readers that require supporting **pers, to (i) those from arXiv with an associated**

![Two ways to read a page with two columns](../images/reading-order.svg)

The fix is to look for the empty strip:

1. Group the words into lines by height.
2. Near the middle of the page, find the position that the fewest lines cross. That is the gap.
3. If more than half of the lines cross it, the page has one column. Read it normally.
4. Otherwise read the left side, then the right side. A line with no gap, such as a title, runs across both columns. Finish everything above it first.

In the code this is `by_columns`.

**Does it work?** Our dataset has the clean text of each paper, and arXiv has the PDFs. So we took 40 papers and counted how many of their 3,999 sentences come out in one piece, and how many words come out whole.

| Reader | Sentences in one piece | Words found |
|---|---|---|
| Left edge to right edge | 0.150 | 0.987 |
| [`pdfplumber`](https://github.com/jsvine/pdfplumber), default settings | 0.148 | 0.908 |
| Our column reader | 0.878 | 0.987 |
| `pypdf` | 0.891 | 0.975 |

Reading across destroys 85% of the sentences. Two thirds of the survivors come from just five papers, which have one column.

Look at the last column too. With default settings, `pdfplumber` loses 9% of the words, because it joins neighbours: "acrossthepaper". BM25 will never match that. It adds a space only where the gap is wider than 3 points, and these papers have narrower ones. We count any gap above 15% of the letter size as a space. In `pdfplumber` this setting is called `x_tolerance_ratio`. (We built our reader on 12 other papers, and tried four values for this setting on them.)

`pypdf` returns the text in the order it was stored, and these files were stored in reading order. That is luck, not a rule. **Always read a page of the extracted text before you build anything on top.**

No reader reaches 1.0. Some sentences run over a page break, some contain formulas, and authors sometimes change a paper on arXiv later.

### Headings and tables

We tried a simple rule for headings: a short line where every word is bold or larger than the body text. It found 499 of the 562 real headings (89%). But only 31% of the lines it picked were headings. The rest were titles, author names, bold words in tables and so on. Tables are harder still.

For real work, use a tool made for this. [Docling](https://github.com/docling-project/docling) is open source (MIT licence) and handles page layout, reading order and tables. It can write Markdown, which is what our chunker reads. Scanned pages hold a picture and no letters. Lesson 7.25 deals with those.

## 3. Three ways to cut

A **token** here is one word or one punctuation mark. Language models split text a little finer: for the model in section 6, one of our tokens is about 1.14 of its own.

**Fixed.** Start a new chunk every 200 tokens, even in the middle of a sentence.

**Sentence.** Add whole sentences until the next one does not fit. Then start a new chunk.

**Structure.** Never cross a heading. Inside a section, keep whole paragraphs together. Cut a paragraph at its sentences only if it is too long by itself.

The last two share one function. It packs a list of units, which are sentences or paragraphs:

```python
def pack(text, units, size, overlap):
    pieces, now, used = [], [], 0
    for unit in units:
        n = count(text[slice(*unit)])
        if now and used + n > size:                      # does not fit: close this chunk
            pieces.append((now[0][0], now[-1][1]))
            keep, used = [], 0
            for old in reversed(now):                    # repeat the last few units
                m = count(text[slice(*old)])
                if used + m > overlap or used + m + n > size:
                    break
                keep, used = [old] + keep, used + m
            now = keep
        now, used = now + [unit], used + n
    return pieces + [(now[0][0], now[-1][1])] if now else pieces
```

It returns positions in the text, not strings. Keep them in your index, so you can show where an answer came from.

**Fixing the table.** A chunk that starts in the middle of a table has lost its header, so we put the header back. We do the same with the heading of the section:

```python
def chunk(text, size=200, overlap=0):
    return [(heading(text, s) + table_header(text, s) + text[s:e]).strip()
            for s, e in structure(text, size, overlap)]
```

Now the Norway chunk comes first instead of fourth, and it starts with `| Country | Up to 2 kg | 2 to 10 kg | 10 to 30 kg | Days |`. The answer is 21 euros. The repeated lines come on top of `size`.

## 4. How often does a cut destroy the answer? (optional)

> Optional, go deeper. Take two things with you. **Overlap** means that each chunk repeats the end of the one before it. And with chunks of 200 tokens, an overlap of 40 lowered the share of answers that were cut in two from 31% to 15%.

**Overlap** means that each chunk repeats the end of the one before it. An answer cut in two by one chunk may then be whole in the next. We can work out how much this helps.

Let $s$ be the chunk size, $o$ the overlap, and $a$ the length of the passage we need, all in tokens. A new chunk starts every $t = s - o$ tokens.

Say the passage begins $r$ tokens after the start of a chunk. It can land anywhere, so $r$ is equally likely to be $0, 1, \dots, t - 1$. That is $t$ cases.

The passage is whole in that chunk if its end fits:

$$
r + a \le s \quad\Rightarrow\quad r \le s - a
$$

So $s - a + 1$ cases are good. The bad ones are what is left:

$$
t - (s - a + 1) = (s - o) - s + a - 1 = a - o - 1
$$

Divide by the number of cases:

$$
P(\text{cut}) = \frac{a - o - 1}{s - o}
$$

If the overlap is at least $a - 1$, this is zero or less, which means the passage is never cut. Above 1 means always cut.

**By hand.** In our data the middle answer passage has 43 tokens. Take chunks of 200:

- No overlap: $(43 - 0 - 1)/200 = 21\%$ are cut.
- Overlap of 40: $(43 - 40 - 1)/(200 - 40) = 1.3\%$ are cut.

**Is the formula right?** We averaged it over all 1,067 passages, then counted the real cuts:

| Size | Overlap | Formula | Counted |
|---|---|---|---|
| 100 | 0 | 0.504 | 0.507 |
| 200 | 0 | 0.293 | 0.312 |
| 200 | 40 | 0.159 | 0.147 |
| 400 | 0 | 0.156 | 0.171 |
| 800 | 0 | 0.078 | 0.073 |

It matches well. Long passages push the average above our 21%.

So overlap halves the number of cut answers, from 31% to 15%. That sounds like a clear win. We will see.

## 5. A fair test

We need long documents, real questions, and the exact place of each answer. [QASPER](https://huggingface.co/datasets/allenai/qasper) has all three. People who work with language technology read only the title and abstract of a paper, and asked what they wanted to know. Others then read the paper and marked the passage with the answer. The licence is CC BY 4.0.

We keep the questions whose answer is in the text, not in a table or figure. If several people answered, we use the answer with the fewest passages. That leaves 270 **dev** papers to choose settings on, and 403 **test** papers to report on. The median (middle) test paper has 3,948 tokens. We search inside the paper that the question is about.

First, a common test. Take the top 5 chunks and check whether the answer is in them:

| Size | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|
| Fixed, top 5 chunks | 0.140 | 0.305 | 0.491 | 0.714 | **0.920** |

Bigger is better, and 800 wins easily. But five chunks of 800 tokens are 4,000 tokens, and the middle paper has 3,948. We handed over the whole paper. A test that you pass by returning everything is broken.

What you pay for is the text the model reads, so that must be equal. **Give every method the same number of tokens.** We walk down the ranking until we have exactly 1,000 tokens, and cut the last chunk to fit. The answer counts as found only if *all* of the marked passage is in those tokens.

| Size, 1,000 tokens for all | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|
| Fixed | 0.357 | 0.467 | 0.495 | 0.455 | 0.408 |
| Sentence | 0.467 | 0.542 | 0.548 | 0.497 | 0.417 |
| **Structure** | 0.477 | 0.567 | 0.594 | 0.592 | 0.532 |

![The same chunks, scored two ways](../images/fair-budget.svg)

The winner of the first test is now next to last in its row. The curve has a top, and we can say why:

- **Too small**, and the passage is cut, or the chunk has too few words to be recognised.
- **Too big**, and each chunk brings a lot of text you did not need. At 800 you get one chunk and a bit, so the first one has to be right.

Always add a floor as well. Random chunks score 0.261, because 1,000 tokens is a quarter of a typical paper.

### What we can claim

We tried 30 settings on the dev papers: five sizes, three methods, with and without overlap. The best was structure, 200 tokens, no overlap. On the test papers it scores **0.594**.

One hard paper hurts all the questions about it. So our bootstrap (lesson 7.6) resamples papers here, not questions. Otherwise the range would come out too narrow.

| Structure 200 against | Difference | 95% range |
|---|---|---|
| Fixed 200 | +0.099 | +0.071 to +0.127 |
| Sentence 200 | +0.046 | +0.022 to +0.070 |
| Structure 100 | +0.027 | +0.002 to +0.052 |
| Structure 400 | +0.002 | -0.025 to +0.028 |
| Structure 800 | +0.062 | +0.032 to +0.092 |

Cutting by structure helps. Between 200 and 400 we cannot tell.

**The best size depends on how much you hand over.** Same method, three budgets:

| Tokens handed over | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|
| 500 | 0.347 | **0.425** | 0.417 | 0.384 | 0.330 |
| 1,000 | 0.477 | 0.567 | **0.594** | 0.592 | 0.532 |
| 2,000 | 0.596 | 0.719 | 0.788 | **0.789** | 0.754 |

So "what is the best chunk size?" has no answer until you say how many tokens you can afford. The lab compared sizes on dev only at 1,000 tokens, so a fifth of the budget is a starting point, not a rule.

## 6. Three popular tips, tested

**Overlap.** Remember that it halves the cut answers. Now look at the score, with 20% overlap against none:

| Method, size 200 | Difference | 95% range |
|---|---|---|
| Fixed | +0.007 | -0.021 to +0.034 |
| Sentence | -0.014 | -0.039 to +0.011 |
| Structure | +0.005 | -0.004 to +0.014 |

Nothing we can measure. Overlap repairs some cuts, but it has a price. Fixed chunks went from 8,912 to 10,990, so there is 23% more to store and embed. And when two neighbours are both found, you pay for the shared part twice. On this data the gain and the cost cancel out.

**Search small, hand over big.** You search with small chunks, which are easy to match, then hand over the larger **parent** chunk around each hit. We tried eight pairs of sizes on the dev papers. All eight scored below plain chunks of 200. The best pair, search with 100 and hand over 200, changed the test score by -0.005 (range -0.023 to +0.014).

This does not make the idea useless. Our score only asks whether the passage arrived, not whether the model *understands* it better with more text around it. Lesson 7.15 tests the answers.

**Put the heading in the search text.** Adding the section heading to each chunk before searching changed the score by +0.004 (range -0.004 to +0.011). With embeddings it was +0.014 (range -0.001 to +0.030). Zero is just inside, so we cannot claim a gain, but it is cheap to test on your data.

### With embeddings

Does all this hold when we search by meaning? We ran `granite-embedding-small-english-r2`, an open model that reads up to 8,192 tokens, so no chunk is cut short. (Lesson 7.7 explains what goes wrong when one is.) On the dev papers:

| Size | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|
| Structure, embeddings | 0.580 | 0.680 | **0.709** | 0.662 | 0.623 |

The same size wins. On the test papers it scores **0.709** too, against 0.550 for fixed chunks of the same size. That is a gain of +0.159 (range +0.128 to +0.190). It beats BM25 on the same chunks by +0.115 (range +0.082 to +0.150). Lesson 7.13 joins the two.

### Two more ideas, not tested here (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

We did not run these two. Here is how they work, and what others measured (read in December 2026).

**Semantic chunking** cuts where the subject changes. Embed every sentence and compare each one with the next. Say the cosines between five sentences are 0.82, 0.79, 0.31 and 0.77. The drop to 0.31 is after the third sentence, so you cut there. The rule "cut at the lowest values" needs a limit, and that is one more setting to tune. You also embed every sentence once just to find the cuts.

[Qu et al.](https://arxiv.org/abs/2410.13070) (2024) compared it with cutting after a fixed number of sentences. When they glued short, unrelated documents together, the semantic cuts won clearly on some sets. On normal documents they did not: on QASPER, fixed cuts scored 90.99, and the two semantic methods 89.27 and 90.77 (F1 for finding the right document). They conclude that the gains are not consistent enough to pay for the extra work. So consider it for text without headings that jumps between subjects, such as a long meeting transcript. If you have headings, the author has already marked the subjects.

**Late chunking** changes the order of the work. Normally you cut, then embed each chunk alone. A chunk that starts with "It was approved in March" does not know what "it" is. In late chunking, the model reads the *whole* document first and makes one vector for each token. Only then do you cut, and average the token vectors inside each chunk. Attention has already let "it" look back at "the building permit", so some of that meaning is in the average.

*By hand*, with two numbers per token: the first stands for "permit", the second for "approved". Read alone, "it" is (0, 0) and "approved" is (0, 1). The average is (0, 0.5), which has nothing about a permit. Read in the full text, "it" might become (0.8, 0), and the average is (0.4, 0.5). A question about the permit can now find it.

The [paper](https://arxiv.org/abs/2409.04701) (2024) reports an average nDCG@10 of 54.3 against 52.4 when cutting by sentences, over three models and four datasets. It helped most with small chunks. With large ones, normal chunking sometimes won. You need two things: a model that reads long texts, and access to its token vectors. A service that returns one vector per text cannot do it, unless it offers this option itself.

Both ideas fit our test. Add them as methods, and give them the same 1,000 tokens.

## 7. Where it breaks

### The answer sits in two places

So far, every question had one marked passage. For 150 more test questions, the answer is spread over several, and all of them have to arrive:

| Tokens handed over | One place | Several places |
|---|---|---|
| 500 | 0.417 | 0.147 |
| 1,000 | 0.594 | 0.313 |
| 2,000 | 0.788 | 0.520 |

Here is a real one: "what datasets where used?" (spelled like that). One marked passage talks about STSB and SICK. The other talks about STSB and MRPC. Our search brought the first and missed the second. A model that reads this can answer "STSB and SICK", with a citation, and be wrong.

For the 108 questions with exactly two places, 1,000 tokens brought both parts for 41, only one part for 30, and nothing for 37.

Those 30 are the dangerous ones. If nothing is found, the model has a chance to say so. Half of an answer looks complete. A new chunk size is not the real fix, because the two parts are not next to each other. You need a second search (lesson 7.14).

### Other things that go wrong

**1. Headers and footers.** "Page 12 of 40, Confidential" can land in the middle of a sentence. Remove lines that repeat at the same height on many pages.

**2. "It was approved in March."** What was? A chunk that starts with "it" or "this" has lost its subject.

**3. No structure to use.** Our papers came with clean headings. If your parser finds none, fix it before you tune the chunker.

## 8. What to do with your own documents

1. Parse one document and read the output, above all a table and a page with two columns.
2. Decide how many tokens you will hand to the model.
3. Cut by structure, with no overlap. Repeat table headers. Start near a fifth of that number.
4. Mark the answers to 50 real questions. Test half and double that size, **at the same number of tokens**.

Docling's `HybridChunker` cuts by structure, and [repeats table headers](https://docling-project.github.io/docling/concepts/chunking/) by default (checked December 2026). Whatever you use, print ten chunks and read them.

## Exercises

**1. By hand (optional, section 4).** Your answers are about 60 tokens long and your chunks are 300. How many answers are cut without overlap? How much overlap brings it to zero? (Answer: $59/300 = 19.7\%$. An overlap of 59 tokens.)

**2. The price of overlap.** You have 1,000,000 tokens and chunks of 200. About how many chunks do you store with no overlap, and with an overlap of 100? (Answer: 5,000 and about 10,000. A new chunk starts every 200 tokens, then every 100.)

**3. Break the fair test.** Set `BUDGET` to 4,000 and run the grid again. Which size wins now, and why should you not believe it? (Answer: work out what share of the middle paper you are handing over. Then look at the score for random chunks.)

**4. Better headings.** Improve `big_or_bold` so that more of the lines it picks are real headings, without finding fewer of them. Download a few dev papers and choose your rule there. Report on the 40 test papers.

**5. Harder.** Our `structure` never joins two short sections. Join a section under 50 tokens with the next one. Pick the limit on dev, and report on test with a range.

## Check yourself

<details>
<summary>Why is "is the answer in the top 5 chunks?" a bad way to compare chunk sizes?</summary>

Bigger chunks hand over more text, so they win without searching any better. Compare at the same number of tokens.
</details>

<details>
<summary>The text of your PDF looks fine, but keyword search finds nothing. What do you check?</summary>

Whether words were joined. If the gaps are narrow, the reader may drop the spaces.
</details>

<details>
<summary>Overlap halves the number of cut answers. Why did the score not improve?</summary>

The repeated text uses up part of the token budget. On our data, that cost was about as large as the gain.
</details>

<details>
<summary>A colleague says 512 tokens is the best chunk size. What do you ask?</summary>

How many tokens go to the model, on which documents it was tested, and whether every size got the same number of tokens.
</details>

## Summary

- A PDF stores letters and positions. Lines, columns, headings and tables are guesses. Reading straight across two columns left only 15% of our sentences in one piece.
- Cut by structure, and repeat table headers. A number without its column name is worse than no number.
- Compare chunk sizes at the same number of tokens. The top-5 test made a poor choice look best.
- With 1,000 tokens, structure chunks of 200 to 400 tokens did best. Overlap, bigger parents and added headings gave no gain we can be sure of.
- When an answer sits in two places, one search often brings only half of it.

**Next: [7.9 Answers You Can Check](09-answers-you-can-check.md).** The right pieces now reach the model. Next we make it use them, show where each fact came from, and say "I don't know" when it should.

## Further reading

- Dasigi et al., [A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers](https://arxiv.org/abs/2105.03011) (2021). The QASPER paper.
- Smith and Troynikov, [Evaluating Chunking Strategies for Retrieval](https://www.trychroma.com/research/evaluating-chunking) (2024). A similar test on other data. Small chunks wasted fewer tokens there too, but overlap did help one of their models.
- Anthropic, [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (2024). An LLM writes a line of context for each chunk: a stronger version of our heading test.
