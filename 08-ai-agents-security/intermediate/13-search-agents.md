# 8.13 Agentic RAG: When to Search Again

Three questions reach the counter of Oddwell Tool Hire.

1. "What do 4 days at 30 a day come to?"
2. "How much is the deposit for a floor sander?"
3. "From whom do we buy the oil for the pressure washer?"

The first needs no search. It is a sum. The second needs one. The third needs three: the handbook page about the pressure washer names its engine, the page about that engine names the oil, and the page about the oil names the supplier.

Lesson [7.14](../../07-llm-applications/intermediate/14-hard-questions.md) built a search in two rounds: search, read, search again. It *always* did two. For question 1 that is two too many, for question 3 one too few. No fixed number is right for all three.

So let the model decide. This is called **agentic RAG**: an agent whose tool is search. The freedom has a price, and this lesson is about whether you get your money's worth.

By the end you will be able to:

- name the four decisions in a search agent, and who should take each
- build a search tool with a budget, a memory and a stop rule
- work out by hand what a check of the results brings, and when another search is not worth it
- test the agent fairly against simpler ways

**You need:** lessons [7.6](../../07-llm-applications/beginner/06-keyword-search-bm25.md), [7.14](../../07-llm-applications/intermediate/14-hard-questions.md) and [8.2](../beginner/02-the-agent-loop.md). **Time:** about 2 hours with the lab.

The code is in [`code/search_agent_lab.py`](../code/search_agent_lab.py). No real model has been run for this lesson, so it reports no scores of its own. Numbers are worked by hand, are labelled examples, or come from linked papers, read on 23 December 2026.

## 1. Four decisions

Take the third question. A good run, written by us, looks like this:

| Step | The model | What it learns |
|---|---|---|
| 1 | searches "pressure washer engine" | the machine has a Kestrel 4 engine |
| 2 | searches "Kestrel 4 oil" | that engine takes SAE 30 oil |
| 3 | searches "SAE 30 oil buy" | we buy it from Harbour Supplies |
| 4 | answers | |

Nobody could have written query 2 before reading the result of query 1, so by the test of [lesson 8.5](../beginner/05-workflow-or-agent.md) this is a real job for an agent. In every round it takes four decisions:

![Search at all, ask what, is it enough, stop](../images/search-decisions.svg)

1. **Search at all?**
2. **Ask what?** The query should name one missing fact.
3. **Is this enough?**
4. **Stop?** If it is not enough, try once more or say "not found".

## 2. Decision 1: search at all?

A needless search costs time and puts unrelated text in front of the model. Not searching when it *is* needed is worse: the model answers from memory, and it has never seen your deposits.

The rule should follow the kind of fact, not how sure the model feels:

> Facts about the shop, its items and its rules must come from the handbook. Sums and everyday knowledge need no page.

This rule goes into the system message and, in short form, into the description of the tool.

You can also decide *before* the agent starts. [Adaptive-RAG](https://arxiv.org/abs/2403.14403) (2024) trains a small model to sort questions into three groups: no search, one search, several rounds. That is the router of lesson 8.5. It is cheap and easy to test, but it must judge a question by its words alone. "From whom do we buy the oil?" does not look like three searches.

## 3. Decision 2: ask what?

The tool's description is the best place to teach good queries, because the model reads it at the moment it needs it (lesson 8.3):

> Use names and nouns, one fact per search. If a page names a thing you need to know more about, search for that name.

**One fact per search**, because a mixed query brings pages that match a little of everything.

**Follow the names**, because that is what makes a chain work. The word "Kestrel" is not in the question.

The desk returns only two pages per search. If the agent can ask again, it does not need ten pages at once. Every page is also read again in all later steps (lesson 8.2).

## 4. Decision 3: is this enough?

The pages came back. Do they hold the answer? This check matters because of how models fail. [Joren and others](https://arxiv.org/abs/2411.06037) (2024) sorted RAG examples by whether the context held enough to answer. When it did not, large models often gave a wrong answer and did not say that they could not know. A page about the right machine makes the model feel informed.

So ask separately, in a call that has nothing else to do: *do these pages hold everything needed?* In that paper, a large model (Gemini 1.5 Pro) with one example in its prompt agreed with human labels 93% of the time. Do not expect that from a small one.

### What a check is worth

**By hand**, with example values. The first search finds the needed page 60% of the time. A check then looks at the result. It notices 70% of the misses, and the second search then finds the page half the time:

$$
0.6 + \underbrace{0.4}_{\text{missed}} \times \underbrace{0.7}_{\text{noticed}} \times \underbrace{0.5}_{\text{found now}} = 0.74
$$

The check makes the other mistake too. It doubts 20% of the good results and searches again for nothing. The average number of searches is

$$
1 + 0.6 \times 0.2 + 0.4 \times 0.7 = 1.4
$$

Now compare with the ways that have no check:

| Way | Page found | Searches |
|---|---|---|
| One search | 60% | 1.0 |
| Search, check, maybe search again | 74% | 1.4 |
| Always two searches | $0.6 + 0.4 \times 0.5 = 80\%$ | 2.0 |

Look at the last row. **Always searching twice finds more.** Of course it does: it also repairs the misses that the check overlooked. The check saves searches. It does not add finds. And it is not free, since each check is a model call that reads the pages.

So what can make the agent better than a fixed second search?

- **A better second query.** The check says *what* is missing, so the second search is more likely to work. If it finds the page 70% of the time and not 50%, we get $0.6 + 0.4 \times 0.7 \times 0.7 = 0.796$, about the same as two fixed searches, with fewer of them.
- **Questions that need no search, or three.** A fixed number is wrong for both.
- **Knowing that you do not know.** With one search, 40% of the answers rest on missing pages and nothing warns you. With the check, only $0.4 \times 0.3 = 12\%$ get past it at the first look. The others were noticed, so the system can say "not found".

An accuracy score alone does not show the third point, and it is often the most valuable one.

### Make the check prove it

A yes from the model is only text. Ask for evidence that code can test:

```python
def check(pages):
    ...                                                     # ask the model, read its JSON into `verdict`
    quotes = verdict.get("quotes")
    if verdict.get("enough") is True and isinstance(quotes, list) and quotes:
        plain = " ".join(words(pages))
        if all(isinstance(q, str) and words(q) and " ".join(words(q)) in plain for q in quotes):
            return "Check: these pages are enough. Answer now."
        return "Check: unclear, a quote is not in the pages. Read them again before you answer."
    return f"Check: not enough yet. Missing: {verdict.get('missing', 'unclear')}"
```

To say "enough", the model must copy the words that prove it, and code looks for them in the pages. An invented quote fails. This is the idea of lesson [7.9](../../07-llm-applications/beginner/09-answers-you-can-check.md), moved to a point where the system can still do something about it. It has the same gap: a real quote may still not answer the question.

## 5. Decision 4: stop

When nothing useful comes back, there are two explanations. The query was bad, or **the answer is not in the handbook**. Each failed search makes the second one more likely.

**By hand.** Before searching, we believe the answer is in the handbook with chance 0.7. If it is there, one search finds it with chance 0.6. (Examples.) After one failed search, two stories are left:

- it is there and we missed it: $0.7 \times 0.4 = 0.28$
- it is not there: $0.3$

So the chance that it is there falls to $0.28 / (0.28 + 0.3) = 0.48$. The next search finds it with chance $0.48 \times 0.6 = 0.29$. Go on in the same way:

| Failed so far | It is there | The next search finds it |
|---|---|---|
| 0 | 0.70 | 0.42 |
| 1 | 0.48 | 0.29 |
| 2 | 0.27 | 0.16 |
| 3 | 0.13 | 0.08 |

Say a right answer in place of "not found" is worth 5, and one more round costs 0.50 in money and waiting. Search while the chance times 5 is more than 0.50, so while the chance is above 0.1. That means at most three searches here. The fourth costs more than it brings.

The table assumes that each search is a fresh chance. It rarely is, and that leads to the most common failure.

### The same query in other words

"weight pressure washer", "pressure washer weight kg", "how heavy pressure washer", "pressure washer mass". The model believes that it tries something new. If four searches were independent with a chance of 0.5 each, at least one would succeed 94% of the time ($1 - 0.5^4$). But these are one search, run four times. The chance stays near 0.5, and here it is zero, because the handbook does not give the weight.

Comparing the *queries* does not catch this, since other words may mean the same or not. **Compare the results.** If a search returns no page that we have not seen, it was a repeat, whatever the words were.

## 6. Build it: the search desk

One `Desk` object serves one question. It holds a small BM25 (lesson 7.6), and it remembers:

```python
def search(self, query, k=2):
    if self.left <= 0 or self.empty >= self.max_empty:
        return f"The search desk is closed. Answer from the pages you have, or write {NOT_FOUND}."
    self.queries.append(query)
    ...                                     # collect the pages that are new and still fit the budget
    if not new:
        self.empty += 1
        return (f"Nothing new for {query!r}. Queries so far: {self.queries}. Other words for the same thing will "
                f"not help. Search for another name or fact, or write {NOT_FOUND}.")
    self.empty = 0
    reply = "\n".join(f"[{name}] {self.pages[name]}" for name in new)
    return reply + (f"\n\n{self.check(self.text())}" if self.check else "")
```

Three things matter here:

- **A budget in words.** `left` counts how much handbook text may still be shown. We count text and not searches, because text is what costs money.
- **A memory of past queries.** When a search brings nothing new, the reply lists what was tried and says what to do differently. This is an error text that shows how to repair the call (lesson 8.2).
- **A closed door.** After two searches in a row with nothing new, the desk stops working. A prompt that says "do not search too often" is a wish. This is a rule.

The agent itself is one line, the loop from 8.2:

```python
def agent(model, desk, question):
    return run_agent(model, desk.toolbox(), question, system=RULES)
```

**Who decides what?** The model picks the queries and may answer at any time. Code sets the budget, spots repeats, closes the desk and tests the quotes. Give the model the decisions that need reading. Keep those that need counting.

`RULES` asks for exactly `NOT FOUND` when a shop fact is missing, so code can recognise it and name a person to ask.

## 7. What the well-known methods really do

Three names are easy to mix up. They differ in *who* judges the search and *what had to be trained*.

**Self-RAG** ([Asai and others](https://arxiv.org/abs/2310.11511), 2023) **trains the answering model itself.** It learns to write special marks between its sentences. There are four kinds:

| Mark | Question it answers |
|---|---|
| Retrieve | Do I need a search now? |
| IsRel | Is this passage useful for the question? |
| IsSup | Does the passage support what I just wrote: fully, partly, or not? |
| IsUse | How useful is the whole answer, from 1 to 5? |

To get training data, the authors had GPT-4 label examples, trained a second model (the *critic*) on those labels, and let it put marks into a large set of texts. The answering model then learned from these texts. When it runs, the critic is not needed. You can also set how eager it is: search when the chance of the mark "yes, retrieve" is above a limit that you choose.

A prompt that asks a model to "reflect on relevance" may be useful, but it is not Self-RAG.

**Corrective RAG**, or CRAG ([Yan and others](https://arxiv.org/abs/2401.15884), 2024) **leaves the answering model alone and puts a small judge beside the search.** The judge gives each passage a score. Two limits turn the scores into one of three actions:

| Scores | Action |
|---|---|
| At least one is above the upper limit | *Correct*: cut the passages into strips, and keep the useful ones |
| All are below the lower limit | *Incorrect*: drop them, rewrite the question as keywords, search the web |
| Anything else | *Ambiguous*: do both |

With the last action, a judge that is not sure does not have to choose. In the paper's tests, the small judge was right 84.3% of the time on PopQA, a set of questions about facts. It had been trained on other questions from the same set. ChatGPT, asked by prompt, reached between 58.0% and 64.7%. So **a small model trained for one judgement can beat a large one that is only asked.** With one standard model, the share of right answers on that set went from 50.5 with plain RAG to 54.9 with CRAG.

One warning: "search the web" is not a harmless repair in a company. The web does not know your deposits, and its pages are text from strangers (lesson 8.19). Let your second source be another internal one, or a person.

**Search-R1** ([Jin and others](https://arxiv.org/abs/2503.09516), 2025) **trains the searching by trial and error**, with reinforcement learning. The model may search several times while it thinks, and gets a reward only if the final answer is right. One detail is worth keeping: the text that comes back from the search is left out of the training loss, because the model did not write it. Lesson 8.32 covers this kind of training.

Our own agent follows the idea of CRAG, a separate check, with a loop around it. It needs no training. Start there.

### Deep research: a report, not an answer

Oddwell's owner asks: "Should we start hiring out electric cement mixers?" No page holds the answer. It has to be put together from prices, noise rules, reviews and battery times, and handed over as a report with sources. An agent for this is called a **deep research agent**. It uses the same four decisions, with more order around them:

1. **Plan.** Split the question into parts that can be answered, for example "What does one cost?" and "How long does a battery last?". Show the plan to the person who asked. A wrong plan is cheap to repair now and costs the whole report later.
2. **Search each part**, with its own budget and its own stop rule from section 5. The parts are independent reading jobs, so several workers may take them ([lesson 8.28](../advanced/28-many-agents.md)).
3. **Write notes, not prose.** One line per fact: the claim, the exact quote, the address of the page, its date.
4. **Look for gaps** in the notes. Search again only for a part that is still open.
5. **Write from the notes only**, and link each claim to its note.
6. **Check each claim** against its quote. Mark what nobody could find.

![A plan that a person approves, three searchers that fill one store of notes, gaps that go back to the searchers, a writer that uses only the notes, and a check of every claim](../images/deep-research.svg)

The notes are the centre: what is not in the box cannot be in the report.

Why so much care at the end? **By hand:** a report makes 40 claims, and each is right with chance 0.95 (an example). On average $40 \times 0.05 = 2$ claims are wrong. If the errors were independent, all 40 would be right with chance $0.95^{40} = 13\%$. A report with a good score for each claim is still usually wrong somewhere, and its smooth text does not show where. The notes do.

Two traps are special to reports:

- **Five sources that are one.** Five shops repeat the same sentence from the maker's leaflet. That is one source. Ask of each page where *it* got the fact.
- **The tone of the source comes along.** The authors of [STORM](https://arxiv.org/abs/2402.14207) (2024), a system that researches a topic and then writes an article, had experienced Wikipedia editors look at the results. Two of the problems they named were bias carried over from the sources, and links between facts that have nothing to do with each other.

**How to test it.** A short question with one known answer is easy to grade. [BrowseComp](https://arxiv.org/abs/2504.12516) (2025) has 1,266 of them, all hard to find. Its authors say themselves that it leaves out long answers and unclear requests. [DeepResearch Bench](https://arxiv.org/abs/2506.11763) (2025) grades whole reports on 100 tasks, and scores the citations separately. For your own agent, start with the citations. Draw 30 claims at random, open the page behind each, and count: supported, not supported, page missing. It is dull work, and it finds invented support that a judge model may read past.

The web is full of text from strangers, so give this agent search and notes, and no tool that sends, books or pays ([8.36](../advanced/36-secure-designs.md)).

## 8. The lab

### Part 1: our code, with a scripted model

> Run it yourself: `python code/search_agent_lab.py`

The scripted cases follow the three-step chain, send the same wish in four wordings until the desk closes, check that no method gets past its budget, and give the check a real quote, an invented quote and no quote. This says nothing about how well a real model searches.

### Part 2: what do the extra searches buy?

> Run it yourself: `python code/search_agent_lab.py --real NAME`

This costs money on a paid service, so set a spending limit first. The ranges come from `repeats_lab.py` of lesson 8.7.

**Data.** An invented handbook of 24 short pages, and 16 questions: four that need no page, four that need one, four that need two, and four whose answer is not there. Several pages are traps. There are two engines with nearly the same name, two workshops and two stores.

**Methods.** All five get the same model and rules.

| Method | How it searches |
|---|---|
| No search | not at all |
| One search | once, and fills the whole budget |
| Two searches | half of the budget, one query written by the model, the other half |
| Agent | the loop with the desk |
| Agent + check | the same, and each result comes back with the check of section 4 |

**The same budget.** Each method may show the model at most 100 words of handbook text. Without this rule the agent would win simply by reading more. But an agent reads the same pages again at every step, so the lab also counts *all* words read and all calls. Report both.

**Score.** An answer is *right*, *wrong*, or *gave up*. For questions without an answer, `NOT FOUND` is right. The lab also counts how often all needed pages were shown. That separates a search that failed from a reader that failed.

How to read it:

| If you see | It means |
|---|---|
| The agent wins on two-page questions and ties on one-page ones | The chain was the problem. Send only such questions to the agent |
| One search does as well as the agent everywhere | Your library is small or your questions are simple. Keep one search |
| Two fixed searches equal the agent | The freedom bought nothing on this set. The fixed way is easier to test |
| The agent never searches for sums, the others are confused by the pages | Decision 1 works |
| The agent is *wrong* on questions with no answer | It does not stop. Read its queries |
| The check gives fewer wrong answers, but more "gave up" | It is too strict. Decide by the price of each error (lesson 7.9) |
| All pages were shown, and the answer is wrong | Searching is not the problem. Look at the reading |

**Do not decide from this set.** Sixteen questions over 24 pages can show you *how* a method fails, and one broad search already covers a large part of such a small library. To choose a method, take your own documents and at least 100 real questions. Count first how many need zero, one or two pages. If hardly any need two, keep the simple search.

Tune the prompts on other questions than the ones you report.

## 9. Where it breaks

**The first page is wrong, and the rest follows it.** The agent reads the page about the Kestrel 6 and not the Kestrel 4. Every later search is good, and the oil is wrong. A chain is only as good as its first link. Ask for the page names in the answer, so that a person can follow the path.

**It finds the answer by luck.** A search for "oil pressure washer buy" may bring the page about SAE 30 oil at once. The answer is right, but nothing shows that this is the oil for *that* engine. Other machines in the shop need SAE 40. The check should ask for a quote for each link, not only for the last one.

**It answers without searching.** The question sounds easy, and the model gives a usual deposit. Look for shop facts in runs with zero searches.

**It hides a bad search.** The agent needs four tries because the first ranking is poor. Fix the ranking first (lessons 7.6, 7.7, 7.8 and 7.13). That helps every method.

## Exercises

**1. By hand.** The check becomes stricter. It now notices 90% of the misses, but doubts 30% of the good results. The other numbers of section 4 stay. How often is the page found, and with how many searches? (Answer: $0.6 + 0.4 \times 0.9 \times 0.5 = 0.78$, and $1 + 0.6 \times 0.3 + 0.4 \times 0.9 = 1.54$ searches.)

**2. When to stop.** Use the table of section 5. A right answer is now worth 2, and a round still costs 0.50. How many searches are worth it? (Answer: the chance must be above $0.5 / 2 = 0.25$. The first (0.42) and the second (0.29) are, the third (0.16) is not. So two.)

**3. Which method is it?** (a) A small classifier scores the passages, and a low score starts a web search. (b) A model writes a mark that says "partly supported" after its own sentence. (c) A prompt says "think about whether the passages are relevant". (Answer: (a) corrective RAG, (b) Self-RAG, (c) neither. It is a prompt.)

**4. Harder.** The desk returns "nothing new" when the best two pages were both seen before, even if page three is new and useful. Change it to look further down the list. What do you gain and what do you lose? (Answer: a useful page in third place can now be found with a similar query. But each repeated query now brings a weaker page, so the budget fills with noise, and the repeat signal disappears. If you do it, set a lowest score for a page.)

## Check yourself

<details>
<summary>In the hand sum, two fixed searches found more than the check. Why use a check at all?</summary>

It uses fewer searches, it tells the next search what is missing, and it marks the cases where the system should say "not found". A fixed second search does none of that.
</details>

<details>
<summary>What is the difference between Self-RAG and corrective RAG?</summary>

In Self-RAG the answering model is trained to mark when to search and whether passages support it. In corrective RAG that model stays as it is, and a separate small judge scores the search results and starts a repair.
</details>

## Summary

- Agentic RAG turns search into a tool. The agent decides whether to search, what to ask, whether it is enough, and when to stop.
- A check saves searches and shows what is missing. By itself it does not find more than always searching twice.
- Every failed search makes it more likely that the answer is not there. Put a price on another try, and let code close the door.
- Catch repeats by their results, not by their words.
- Compare with one search and two fixed searches at the same budget, on questions that need 0, 1 and 2 pages and on some with no answer.

**Next: [8.14 When It Crashes Halfway](14-surviving-a-crash.md).** A search can be repeated without harm. A refund cannot.

## Further reading

- Asai and others, [*Self-RAG*](https://arxiv.org/abs/2310.11511) (2023). Table 1 lists the marks.
- Yan and others, [*Corrective Retrieval Augmented Generation*](https://arxiv.org/abs/2401.15884) (2024). Short, and close to what you can build.
