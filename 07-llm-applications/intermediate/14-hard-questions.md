# 7.14 Hard Questions

Here is a short question, taken from the [IRCoT paper](https://arxiv.org/abs/2212.10509):

> In what country was Lost Gravity manufactured?

Lost Gravity is a roller coaster. One text says it was built by a company called Mack Rides. Another text says that Mack Rides is a company from Germany. So the answer is Germany, and you need both texts.

Now look at the question again. It never says "Mack Rides". You only learn that name by reading the first text. And the second text does not say "Lost Gravity". A search with the question alone has almost nothing to match it with.

![A question that needs two texts](../images/two-steps.svg)

A better ranking does not fix this. The question itself is the problem. In this lesson we let a language model change the question, or search more than once. Every such trick costs time and money, so we also ask when **not** to do it.

By the end you will be able to:

- tell which kind of hard question you have
- rewrite, multiply or split a question, and join the results in the right way
- work out by hand what each method costs, and what a graph costs to build
- decide with a small formula whether an extra step is worth it

**You need:** lessons 7.6, 7.8 and 7.13. **Time:** about 2 hours with the lab.

The code is [`code/hard_questions_lab.py`](../code/hard_questions_lab.py). **It has not been run yet, so this lesson has no results from it.** Numbers come from lesson 7.8, from sums worked in front of you, or from linked papers, all read in December 2026.

## 1. How bad is it?

We met this problem in lesson 7.8. When the answer sat in one place, 1,000 tokens contained it for 0.594 of the questions. When it was spread over several places, that fell to 0.313.

A little probability shows why. Say a search finds any one needed passage with chance $p$. If the passages were independent, the chance to find all $m$ of them would be

$$
P(\text{all}) = p^m
$$

With $p = 0.8$, one passage is found 80% of the time, two 64%, and three 51%. Each extra passage takes another cut. The passages are not really independent, so treat this as a rough guide.

In our example the second text is even harder to find, because its key name is not in the question. So there are different kinds of hard:

| Kind | Example | What is missing |
|---|---|---|
| Unclear | "What about its battery?" | The subject. It is earlier in the chat |
| Other words | "noise from a plane" in a library that says "acoustic" | The library's words |
| Several parts | "Which is older, A or B?" | Nothing. But one search must find two things |
| A chain | The roller coaster question | A name you find only in step 1 |
| The whole library | "What do customers complain about most?" | No passage holds the answer |
| A count or a sum | "How many parcels to Norway came late?" | The answer is in no text. It must be calculated from a table |

Each kind needs another tool.

## 2. Unclear questions: rewrite

People do not talk to a chatbot in full questions:

```text
User: Tell me about the X200 laptop.
Bot:  ...
User: What about its battery?
```

Search for "What about its battery?" and you get every battery in the library. So we ask a language model first: *write the last message as a question that makes sense alone*. It gives "What is the battery life of the X200 laptop?" Then we search for that.

This is called **query rewriting**. It has two rules:

- **Keep the original.** Log both. When a rewrite goes wrong, the search looks broken and is not.
- **Do not rewrite what is already clear.** The first message of a chat needs no rewrite.

## 3. Other words: several versions, or a made-up answer

### Several versions

Ask the model for three other ways to say the question. Search with all four, and join the lists. All four versions ask for *the same thing*, so a paper that shows up in many of the lists is a good sign. That is exactly what RRF rewards (lesson 7.13). So use `rrf`.

### HyDE

A question and its answer are often written differently. "How long does a refund take?" shares few words with "Payments are returned within 5 working days."

**HyDE** (hypothetical document embeddings) turns this around. Ask the model to *write* an answer, without looking anything up. Then embed that text and search with it. The made-up answer may be wrong. Perhaps it says 14 days. That is fine, because we throw it away after the search. We only need it to *sound* like the real passage.

The [HyDE paper](https://arxiv.org/abs/2212.10496) (2022) tried it with an embedding model trained without any labelled questions. On one test set (TREC DL19, table 1), nDCG@10 went from 44.5 to 61.3. The same embedding model, trained on labelled questions, had 62.1. So HyDE nearly made up for the missing training.

Does it help a search that is already good? [Weller et al.](https://arxiv.org/abs/2309.08541) (2023) tested 11 such methods on 12 datasets with 24 search models. Their finding: adding text from a language model helps weak searches, and generally **harms** strong ones. The extra text brings noise.

So improve your search first. HyDE is for when you have no labelled questions and a search that struggles. It has one more danger: if the subject is new or private, the model has never heard of it. Its made-up answer will then sound like something else.

## 4. Several parts: split

"Which is older, the Harbour Museum or the Lantern Theatre?" is two simple questions in one. Ask a model to split it:

```text
When did the Harbour Museum open?
When did the Lantern Theatre open?
```

Search for each, and join the lists. But be careful how.

### Do not use RRF here

The two parts need *different* passages. The right passage for part 1 has no reason to be in the list for part 2. But RRF rewards passages that are in both lists.

**By hand.** P is the right passage for part 1, first in list 1 and missing from list 2. Q is the same for part 2. Z talks about old buildings in general. It is fifth in both lists. With $k = 60$:

| Passage | RRF score |
|---|---|
| P | $1/61 = 0.0164$ |
| Q | $1/61 = 0.0164$ |
| Z | $2/65 = 0.0308$ |

The useless passage wins. Lesson 7.13 shows why: with $k = 60$, agreement down to position 61 beats a single first place.

Taking turns is better. Take the first of each list, then the second of each list, and skip repeats:

```python
def interleave(rankings):
    out = []
    for place in range(max((len(r) for r in rankings), default=0)):
        for ranking in rankings:
            if place < len(ranking) and ranking[place] not in out:
                out.append(ranking[place])
    return out
```

Now P and Q are first and second. The rule to remember:

> **Same need, several searches: use RRF. Different needs: take turns.**

Taking turns has a price too. With 10 places and 3 lists, each list gets only about 3.

## 5. A chain: search, read, search again

Splitting works when you can write all the parts at the start. For the roller coaster you cannot. The second search needs the name "Mack Rides", and nobody has read that yet.

So the model has to read between the searches:

1. Search with the question.
2. Give the top 3 passages to the model. Ask: *what should I search for next?*
3. Search with its reply, for example "Mack Rides country".
4. Take turns between the two lists.

```python
def follow_up(q):
    first = search(q)
    passages = "\n\n".join(search.library[t] for t in first[:3])
    query = lines(llm(NEXT.format(q=q, passages=passages)), most=1)
    return interleave([first, *(search(t) for t in query)]), query
```

`lines` cleans the reply: it removes numbering, bullets and empty lines. If the model returns nothing usable, we still have the first list.

You can repeat steps 2 and 3. [IRCoT](https://arxiv.org/abs/2212.10509) (2022) does this after every sentence the model writes. With GPT-3, it reports up to 21 points better retrieval on four multi-step datasets, HotpotQA among them.

**Errors add up here.** If each step goes right with chance $q$, then $n$ steps all go right with chance $q^n$. With $q = 0.9$, three steps give 73% and five give 59%. If the first search misses, the model reads the wrong passages and confidently searches for the wrong name. So set a small limit on the rounds, in code and not in the prompt. A model that decides freely when to search is an **agent**, and that is the subject of [lesson 8.13](../../08-ai-agents-security/intermediate/13-search-agents.md).

## 6. The whole library: graphs

"What do customers complain about most?" has no passage to find. You would have to read everything. Top 10 search cannot do it, whatever the ranking.

**GraphRAG** prepares for this before any question comes:

1. A language model reads every chunk and writes down the people, places and things in it, and how they are related.
2. These become a **graph**: things are the points, relations are the lines.
3. A program finds groups of points that are closely connected.
4. A language model writes a summary of each group.

For a question about the whole library, the model reads the group summaries. For a chain question, you can follow lines from one point to the next.

### What it costs to build

Look at step 1. **A language model must read the whole library.** With normal search, only a small embedding model does.

Let $N$ be the number of chunks, $t$ the tokens in a chunk, $i$ the tokens of instructions, and $o$ the tokens written for each chunk. With prices $c_{in}$ and $c_{out}$ for one token:

$$
\text{cost} = N\,(t + i)\,c_{in} + N\,o\,c_{out}
$$

**By hand.** The [GraphRAG paper](https://arxiv.org/abs/2404.16130) used a set of podcast texts with 1,669 chunks of 600 tokens, about 1 million tokens. The other values here are examples, not real prices: 1,500 tokens of instructions, 500 tokens written, 1 dollar per million tokens read and 4 dollars per million written.

- Read: $1{,}669 \times 2{,}100 = 3.50$ million tokens, so 3.50 dollars.
- Written: $1{,}669 \times 500 = 0.83$ million tokens, so 3.34 dollars.
- Together **6.84 dollars**, before the group summaries.

Embedding the same 1 million tokens, at an example price of 0.02 dollars per million, costs 2 cents. The graph costs about 340 times more. For a small library, 7 dollars is nothing. For one that is 1,000 times larger, it is about 6,800 dollars, and you pay again for every document that changes.

Time matters too. The paper reports 281 minutes to build that graph. That is about 10 seconds per chunk. Microsoft's own [GraphRAG project](https://github.com/microsoft/graphrag) warns that building "can be an expensive operation" and tells you to start small.

### What it costs to ask

The same paper gives the size of its group summaries. The top level has 26,657 tokens and the most detailed level 746,100. A question about the whole library reads a full level. Ten normal chunks of 600 tokens are 6,000. So even the cheapest level reads more than 4 times as much per question.

### Is it better?

It depends on the question.

**For questions about the whole library, yes.** In the GraphRAG paper, a model compared pairs of answers. It found the graph answers more complete than plain search in 72% to 83% of the comparisons. Plain search gave the more direct answers. The judge was a language model, and such judges have habits (lesson 7.5).

**For questions with an answer in the text, not clearly.** [Han et al.](https://arxiv.org/abs/2502.11371) (2025, updated 2026) ran plain RAG and several graph methods under equal conditions, with Llama 3.1 8B:

| Test set | Plain RAG | Best graph method |
|---|---|---|
| NQ, one step (F1) | **64.8** | 63.0 |
| HotpotQA, several steps (F1) | 60.0 | **63.0** |
| MultiHop-RAG, several steps (accuracy) | 67.0 | **70.3** |

F1 here measures how many words of the answer are right. On one-step questions, plain search won. On questions with several steps, the best graph method won by about 3 points.

The average hides something. On MultiHop-RAG, questions about *time order* went from 30.7 to 50.6 with a graph method. But on questions that have **no** answer, plain search was right 96.0% of the time, and the same graph method 80.1%. You win one kind and lose another.

And the price: on that set, preparing plain search took 135 seconds. Two graph methods took 5,560 and 7,702 seconds, which is 41 and 57 times longer.

### A cheaper relative: a tree of summaries

[RAPTOR](https://arxiv.org/abs/2401.18059) (2024) needs no names and no relations. It groups chunks with similar embeddings and lets a model summarise each group. Then it groups and summarises the *summaries*, and so on up. In the end you search chunks and summaries together, as one list. A question about a detail finds a chunk. A broad one finds a summary.

**By hand.** In the paper, a summary has 0.28 of the length of what it covers. So each level reads 0.28 of the level below, and all levels together read $1 + 0.28 + 0.28^2 + \dots = 1/0.72 = 1.39$ times the library. For our 1 million tokens at the example prices, that is 1.39 million read and $0.28 \times 1.39 = 0.39$ million written: $1.39 + 1.56 = 2.95$ dollars. The graph cost 6.84 before its summaries. (We left out the instructions, and that a chunk may be in two groups.)

With GPT-4 on QASPER, the paper reports an answer F1 of 55.7, against 53.0 for plain embedding search. Its authors also found small inventions in about 4% of the summaries. So never cite a summary as a source. Keep links down to its chunks, and cite those. A changed document means new summaries all the way up.

## 7. The answer is in a table: write SQL

"How many parcels to Norway came late?" The records are in a database, 4,000 rows of them. Turn each row into text and search, and you get 10 rows. The model counts those and says "7". More rows do not help much, because language models are poor at counting long lists. A database is not.

So let the model write the **query**, and let the database calculate. This is called **text-to-SQL**:

1. Give the model the question, the table definitions, and what each column *means*, with a few example values.
2. It writes one `SELECT`.
3. Code runs it, with limits.
4. If the database returns an error, show the model that error and let it try once more.
5. The model puts the result in a sentence. Show the query next to it.

```python
import itertools, sqlite3

READING = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}

def run_readonly(path, query, max_rows=50, max_ticks=1000):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)               # this file cannot be changed
    db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in READING else sqlite3.SQLITE_DENY)
    ticks = itertools.count()
    db.set_progress_handler(lambda: next(ticks) >= max_ticks, 10_000)    # stop endless queries
    try:
        cursor = db.execute(query)                                       # one statement only
        return [c[0] for c in cursor.description], cursor.fetchmany(max_rows)
    finally:
        db.close()
```

"Only write SELECT" in the prompt is a wish. The first two lines of the function are rules. `mode=ro` protects this file, but `VACUUM INTO` could still write a copy of it to another place. The authorizer refuses everything except reading. On a database server, use an account that may only read, and only the tables and rows this user may see ([lesson 3.32](../../03-data-engineering/intermediate/32-access-and-backups.md)).

**The hard part is meaning.** Three parcels to Norway:

| id | promised_on | delivered_on |
|---|---|---|
| 1 | 3 March | 5 March |
| 2 | 4 March | 4 March |
| 3 | 6 March | *empty* |

It is 31 March. The model writes `WHERE delivered_on > promised_on` and gets 1. But parcel 3 is still on the road, and it is late too. A comparison with an empty value is never true, so the row vanished without an error. The answer is 2. No model can guess your company's rule for "late". Write such rules down, or better, give the model a prepared view with a column `is_late`.

**Test the results, not the text.** Two different queries can both be right. Run the model's query and a correct one, and compare the rows. In [lesson 7.29](../advanced/29-training-data.md), 98.8% of the queries of a small tuned model ran, and only about two thirds of those matched the reference. On [BIRD](https://arxiv.org/abs/2305.03111), a test with large and messy databases, ChatGPT got 40% right in 2023 and people 93%. The best system on its [leaderboard](https://bird-bench.github.io/) now has 83.6% (read 23 December 2026). So about one answer in six is still wrong there, and it looks as sure as the others.

If people ask the same 20 questions, write those 20 queries yourself and let the model only choose one.

## 8. When plain search is enough

Rewriting, HyDE and splitting each cost one more model call per question. Again take example prices of 1 and 4 dollars per million tokens. Say a splitting call reads 300 tokens and writes 60:

$$
300 \times \frac{1}{10^6} + 60 \times \frac{4}{10^6} = 0.00054 \text{ dollars}
$$

With 10,000 questions a day, that is 5.40 dollars a day. Often money is not the problem. **Time is.** The user waits for this call before the first search even starts.

The other price is harm. A rewrite can break a question that worked before. Let $h$ be the share of hard questions, $g$ the gain on them, and $l$ the loss on all the others. Using the method on *every* question changes your score by

$$
\Delta = h\,g - (1 - h)\,l
$$

**By hand**, with example values. Say 5% of the questions are hard, the method lifts those by 20 points, and it costs the easy ones 1 point:

$$
\Delta = 0.05 \times 20 - 0.95 \times 1 = 1.00 - 0.95 = 0.05 \text{ points}
$$

A method that is excellent on hard questions brings nothing overall. Set $\Delta = 0$ to find the largest loss you can accept:

$$
l = \frac{h\,g}{1 - h}
$$

With 5% hard questions that is 1.05 points. With 40% it is 13.3 points. So **the share of hard questions decides, more than the method does.** Count it before you build anything: read 100 real questions and sort them into the table of section 1.

This gives us a clear rule. Plain search is enough when:

- most questions need one passage (the NQ row above: the graph did not even win), or
- your misses are ranking misses, which a reranker can fix (lesson 7.13), or
- your documents change often, so a graph would always be old.

Add a step when many of your questions are chains or have several parts. Consider a graph when people really ask about the whole library, and it changes slowly.

You can also choose for each question. A small **router** sends easy questions to plain search and hard ones to the slow way. Then only the questions it sends the wrong way are harmed. But the router makes mistakes too, so test it like any other part.

## 9. The experiment

**Data.** [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), licence CC BY-SA 4.0. For each question, people marked the supporting paragraphs, normally two. There are two types: **bridge** (a chain, like the roller coaster) and **comparison** (two parts). Our library is every paragraph that comes with 2,000 of the questions, right ones and distractors together. That is far smaller than Wikipedia, so expect higher scores than in a real library.

**Methods.** All use the same search, BM25 plus embeddings with RRF. All hand over exactly 10 paragraphs.

| Method | Model calls | Searches | Joined by |
|---|---|---|---|
| One search | 0 | 1 | |
| One search, top 50 reranked | 0 | 1 | |
| Several versions | 1 | up to 4 | RRF |
| HyDE | 1 | 1 | |
| Split first | 1 | up to 4 | Taking turns |
| Search, read, search | 1 | 2 | Taking turns |

The second row matters most. Would a reranker have done the same, without a language model?

**Score.** The share of questions where **all** needed paragraphs are in the 10. We count "only some" apart, because half an answer looks complete (lesson 7.8). The lab also prints searches, model calls, tokens and seconds per question.

**Honest split.** The prompts may be changed only while looking at 100 dev questions. The 200 test questions are for one final run. If a test question shares a needed paragraph with a dev question, we drop it. The examples inside the prompts are made up.

**Ranges.** Each comparison gets a bootstrap range and a McNemar test (lesson 7.5). There are nine comparisons, so one can look good by luck. Be strict: $0.05 / 9 \approx 0.006$ is a safer limit for the p-value.

The language model is [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), a small open one (Apache 2.0). A larger model may write better queries. So a bad result here is a result about *this* model.

> Run it yourself: `cd 07-llm-applications/code && python hard_questions_lab.py --split test` (first with `--split dev`, to check the prompts)

### How to read the result

| If you see | It means |
|---|---|
| "Search, read, search" gains on bridge questions, not on comparison ones | The chain was the problem. Use it for chains only |
| "Split first" gains on comparison questions only | Splitting cannot guess the hidden name. That fits section 5 |
| The reranker does as well as the model methods | Use the reranker. It needs no language model |
| "Several versions" or HyDE score **below** one search | The search was already strong, and the added text is noise |
| A method finds fewer "none" but more "only some" | Not a win. More half answers reach the user |
| All ranges include zero | 200 questions are too few to tell, or nothing helps. Do not pick the highest number |

**A warning about the data.** Not every HotpotQA question truly needs two steps. [Min et al.](https://arxiv.org/abs/1906.02900) (2019) built a model that reads each paragraph alone. It still reached 67 F1, close to the best multi-step models of that time. So this test may make plain search look better on chains than it is. Your own questions are the test that counts.

## 10. Where it breaks

**1. The rewrite changes the question.** "Side effects of drug A, *not* B" becomes "side effects of drug A and B". Always search with the original as well, as the lab does.

**2. The model answers instead of searching.** Asked for the next query, it writes "It was built in Italy." Now you search for a wrong guess. Read 20 of the queries it writes before you look at any score.

**3. A chain with a wrong first step.** The second search then finds passages that fit the wrong name very well. The final answer has citations and is still wrong.

**4. One thing with two names in a graph.** "Mack Rides" and "Mack Rides GmbH" become two points, and the line from the coaster to the country is gone. In Han et al., only about 66% of the answer names in HotpotQA were in the graph at all.

## Exercises

**1. By hand.** A search finds one needed passage with chance 0.7. What is the chance to find two, if they are independent? (Answer: $0.7^2 = 0.49$.)

**2. RRF or taking turns?** (a) Three ways to say the same question. (b) "Compare the prices of plans A, B and C." (c) The question in English and in German. (Answer: RRF, taking turns, RRF.)

**3. Is it worth it?** 10% of your questions are hard. The method gains 15 points on them. How much may it cost the others? (Answer: $0.1 \times 15 / 0.9 = 1.67$ points.)

**4. The cost of a graph.** You have 20,000 chunks of 400 tokens. Use the example prices, with 1,500 tokens of instructions and 500 written. (Answer: read 38 million tokens, 38 dollars. Written 10 million, 40 dollars. Together 78 dollars, before summaries.)

**5. Break it.** In the lab, replace `interleave` with `rrf` in `split`. Before you run it, write down which type of question should suffer most, and why.

**6. Harder.** Write a router with simple rules, such as "contains *older*, *both* or *or*". Build it on dev. On test, report the score, the time, and how many questions it sent the wrong way.

## Check yourself

<details>
<summary>Why can a better reranker not fix the roller coaster question?</summary>

It can only sort what the search found. The second text shares almost no words with the question, so it may never reach the shortlist. The missing name has to come from the first text.
</details>

<details>
<summary>HyDE writes a wrong answer. Why can the search still work?</summary>

The text is used only to find similar passages. It has to sound like the right passage, not be correct.
</details>

<details>
<summary>What makes a graph expensive?</summary>

A language model reads every chunk before the first question, and again when documents change. After that, questions about the whole library read long summaries.
</details>

<details>
<summary>A method gains 20 points on hard questions. Why might you not use it for everyone?</summary>

If few questions are hard, a small loss on the easy ones cancels the gain. Every user also waits longer.
</details>

## Summary

- Find out which kind of hard question you have: unclear, other words, several parts, a chain, or the whole library.
- Same need, several searches: RRF. Different needs: take turns.
- Splitting works if all parts are known at the start. A chain needs reading between searches.
- A graph makes a language model read the whole library. In a published comparison, the best graph method won by about 3 points on two sets with several steps, and lost on one-step questions. Two graph methods took 41 and 57 times longer to prepare than plain search.
- A count or a sum belongs to the database. Let the model write a query, run it read-only, and check what it means.
- The share of hard questions decides. Count it first, and compare every method with a plain reranker.

**Next: [7.15 Testing a RAG System](15-testing-rag.md).** You have changed many parts by now. When an answer is wrong, was it the search or the model? We score them apart, and build a judge that can block a bad change.

## Further reading

- Yang et al., [HotpotQA](https://arxiv.org/abs/1809.09600) (2018). The dataset.
- Gao et al., [Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496) (2022). HyDE.
- Trivedi et al., [Interleaving Retrieval with Chain-of-Thought Reasoning](https://arxiv.org/abs/2212.10509) (2022). IRCoT, and the source of our first question.
- Edge et al., [From Local to Global](https://arxiv.org/abs/2404.16130) (2024). GraphRAG.
- Han et al., [RAG vs. GraphRAG](https://arxiv.org/abs/2502.11371) (2025). A fair comparison, with costs.
