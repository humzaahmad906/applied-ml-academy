# 3.42 Data for Models and AI Agents

Mossgate Plants has a new assistant. In June it tells a customer that a fern may stand in full sun. The care sheet was corrected in May. The new text is in the index of the assistant, and so is the old one.

In the same week an agent with access to the database reports sales of £170. The shop took £116. It had joined orders to payments and items, like the colleague in lesson [3.3](../beginner/03-joins.md).

Nobody noticed, because the answer was a friendly sentence. (The story is an example.)

By the end you will be able to:

- say what changes when the reader of a table is a program that never doubts
- keep a document index equal to its source: edits, deletes and rights
- decide between building an index again and updating it
- publish a small database for an agent, and say what it cannot leak and what it can still get wrong
- decide whether people need an agent at all

**You need:** lessons [3.18](../intermediate/18-star-schemas.md), [3.22](../intermediate/22-incremental-loading-and-cdc.md), [3.32](../intermediate/32-access-and-backups.md) and [3.41](41-ownership-lineage-privacy.md). Read [7.14](../../07-llm-applications/intermediate/14-hard-questions.md), section 7, first: it builds the function through which a model may ask a database. **Time:** about 2 hours.

The code is in [`code/agent_data_lab.py`](../code/agent_data_lab.py). It needs only Python, 3.11 or newer. No model is called: twelve queries that we wrote play the agent.

## 1. Three new readers

| Reader | What it reads | How old may it be? | What a mistake looks like |
|---|---|---|---|
| a training job | a large table, once | days, but every value must be the one known *then* | a model that is good in the test and poor at work |
| a document index | texts, cut into pieces | as old as you accept a wrong sentence | a polite answer from last year's sheet |
| an agent that writes SQL | whatever it finds | as old as the answer admits | one wrong number in a good sentence |

The three have one thing in common. **None of them says "that looks odd".** A person at the finance page knows what a normal week looks like, and rings you when Leeds is empty. These readers take that alarm away. So the meaning that lived in people's heads has to be written down: in names, descriptions, facts beside each text, and tests.

**Training data** has lessons of its own. Each value must be the one that was known at that moment ([3.19](../intermediate/19-history-and-as-of.md), [10.13](../../10-mlops/intermediate/13-point-in-time-join.md)). Each training needs a fixed version of its table, so that you can repeat it ([10.5](../../10-mlops/beginner/05-data-versions.md)). And training and use must calculate a value in the same way ([10.14](../../10-mlops/intermediate/14-training-serving-skew.md)). Whether you need a feature store is lesson [10.31](../../10-mlops/advanced/31-feature-stores.md). The rest of this lesson is about the other two readers.

## 2. A document index is a copy

An assistant that answers from documents searches an index. The documents are cut into pieces, called **chunks**, and a small model turns each chunk into a list of numbers, its **embedding** (lessons [7.12](../../07-llm-applications/intermediate/12-vector-search.md) and [7.8](../../07-llm-applications/beginner/08-parsing-and-chunking.md)).

For us this is a source and a copy, and the copy must follow the source, as in lesson 3.22. So each chunk carries facts, like any loaded row:

| Fact | What it is for |
|---|---|
| document id and position | to find and replace all chunks of one document |
| version, valid from | to say in the answer how old the text is |
| hash of the text | to see whether it was embedded before |
| groups that may read it | to keep it from everybody else |

A **hash** is a short fingerprint: same text, same hash. Put the name of the embedding model into it. Vectors from two models cannot be compared, so with a new model every text counts as new.

### Do the sum before you build the clever way

Take 1,000 documents with 8 chunks each, 8,000 chunks. On a normal day 30 documents change.

| Way | Texts to embed |
|---|---|
| build everything again | $1{,}000 \times 8 = 8{,}000$ |
| all chunks of a changed document | $30 \times 8 = 240$ |
| only chunks with a new hash, if one chunk per document changed | $30$ |

The hash seems to win. Now look at the money. With 500 tokens in a chunk, everything is 4 million tokens. At an example price of 0.02 dollars per million, that is 8 cents a night, or 29 dollars a year.

For 8 cents a night, I would build everything again. A full copy has no old chunks, no forgotten deletes and no forgotten rights. Build it beside the old index, compare the number of documents with the source, and swap.

**What would change my mind:** the size and the clock. With 1,000 times more documents the sum is 80 dollars a night, 29,200 a year. At an example speed of 100 chunks a second, the 8,000 take 80 seconds, but 8 million take $8{,}000{,}000 / 100 = 80{,}000$ seconds, more than 22 hours. And if a correction must be live within ten minutes, a nightly build is too late at any size. Then you need the update, and everything in the next section.

## 3. Three ways in which an update goes wrong

### The old text stays

The corrected fern sheet arrives. Its hash is unknown, so the loader embeds the new text and adds it. Nobody removes the old one. A search for "fern, sun" may now find both.

So do not add chunks. **Replace the document:** remove all chunks with this document id and write the new set, in one step. The hash saves the embeddings of the unchanged ones.

### The deleted document sends no message

The rose sheet is deleted. A loader that walks through the source never meets it, so the index keeps it. Once a day, compare the two lists of ids:

```python
def missing_documents(source_ids, index_ids):
    source, index = set(source_ids), set(index_ids)
    return sorted(index - source), sorted(source - index)
```

The first list must be deleted from the index, the second loaded. Publish both counts next to the freshness of the index.

If the source list is suddenly empty or half as long as yesterday, the listing has probably failed. Stop and ask a person ([3.24](../intermediate/24-data-quality-and-contracts.md)).

### A change of rights changes no text

A file with supplier prices was open to everybody by mistake. Somebody restricts it to staff. The text is the same, so the hash is the same, and a loader that asks only "did the text change?" does nothing. The customer can still find what the shop pays for a fern.

So compare *all* facts:

```python
def changed_chunks(old, new):
    known_texts = {chunk["hash"] for chunk in old}
    embed = [chunk for chunk in new if chunk["hash"] not in known_texts]
    facts_only = [chunk for chunk in new if chunk["hash"] in known_texts and chunk not in old]
    return embed, facts_only
```

`facts_only` costs a write and no embedding. It holds new rights, new versions and new positions.

Then use the rights **inside** the search, before the ranking. If you search first and remove afterwards, a person with few rights gets an almost empty result (7.12, section 6).

### How long does a lost right live on?

Somebody leaves a group at 10:00. Until the next load the index answers with the old rights. You have three options:

| Option | Delay | Price |
|---|---|---|
| rights in the index, loaded each night | up to 24 hours, plus the load | none |
| the same, sent as an event at once | minutes, and longer if an event is lost | one more stream to watch |
| filter in the index, then ask the source again for the few chunks found | none | one question to the source for each search. If the source is down, no answers |

For care sheets the first is fine. For salaries, contracts and anything about persons I would take the third. **What would change my mind** is what a person could see in the 24 hours after losing the right. Ask the owner of the documents.

Whatever you choose, **measure the delay.** Move a test document between two groups on a schedule, search for it as a test user, and note how long the old answer lasts.

### Lab, part 1

One sheet was corrected, one got a new first paragraph, one was deleted, and one may now be read by staff only. Four ways to load compete.

**Predict first:** for each way, how many texts are embedded, and how many chunks can a customer still find that they should not?

> Run it yourself: `python code/agent_data_lab.py documents`

How to read it:

- **"rebuild" must have zeros** in the last three columns.
- **"add new texts"** embeds little. Look at what it leaves behind.
- **"replace if the text changed"** repairs one of the three. Which two remain, and why can the text not tell?
- **The new first paragraph** moves all the others down by one. If you compare the hash *at the same position*, each paragraph of this sheet looks new. So the function looks for the hash anywhere.

## 4. An agent needs tables made for reading

Now the agent and its £170. You could write it one warning for each trap, and hope that all are followed every time. It is better to remove the traps. Give the agent a few **finished tables**:

- **One grain each,** named in the first words of the description.
- **Measures that are already added up.** "Paid sales" is calculated once, by the query that finance uses as well.
- **Names that carry the meaning and the unit.** Not `revenue`, but `paid_sales_pence`. A person asks what `amount` means. A model guesses.
- **A description that also says what is missing,** with one example question.

```python
"daily_sales": "One row per order day and customer city. Paid orders only, in pence. "
               "Guests have the city 'no city'. Not in here: customers, products, cancelled "
               "orders. Do not join to product_sales. Example: sales in January = "
               "sum(paid_sales_pence) where order_day like '2026-01-%'."
```

Next to it a program fills in `complete_to`, the last day the table covers. Without it, a question about today is answered with 0, and "no data yet" becomes "no sales".

With the raw tables, the agent has to know the rule of lesson 3.3. With `daily_sales`, "What are our sales?" needs one table and one sum: $2900 + 800 + 2500 + 3000 + 2400 = 11600$.

**Two tables bring the trap back.** Our second one, `product_sales`, has a row for each day and product. "How much did pots sell in London?" needs both a product and a city, and no table has both. An agent may join the two on the day. By hand:

| Day | Pots, all cities | London row that day? | Counted as London |
|---|---|---|---|
| 5 January | 500 | yes | 500 |
| 7 January | 1000 | yes, Ada's cactus | 1000 |

The answer is 1500. The truth is 500, because the two pots of the 7th went to Ben in Leeds. So a description needs the sentence "do not join", and your test needs this question.

When such questions come often, publish a table with day, city *and* product. Then look again at who can be recognised in it: the finer the grain, the more rows describe one person (3.41).

## 5. The guard is what the file holds

Lesson 7.14 builds `run_readonly`: the file is opened read only, one statement at a time, with a limit on rows and on time, and everything except reading is refused. We add a log of each question with its query, and an error when there are more rows than the limit. Otherwise an agent that gets the first 50 of 365 days may add up 50 days and call it a year.

The new question here is **which file it opens.** The tempting answer is the whole warehouse, with a list of what the agent may read. I do not trust such a list.

SQLite's authorizer tells your function which column is read, and inside which view (3.41, section 3). So you could write: `customers` may be read only "inside `daily_sales`". But for a step in a `WITH`, SQLite reports the name of the step in the place where the name of a [view](https://www.sqlite.org/c3ref/c_alter_table.html) belongs. A query that names its own step `daily_sales` and reads the customers' names in it passes the check. (The script shows it on the toy shop.)

You can repair that check, but a list must be complete, and you may find the next gap after somebody else did. So turn it round:

> Publish the few finished tables into a database of their own, every night, and give the agent only that. **What is not in the file cannot leak from it.**

```python
def publish_for_agent(db, path):
    fresh = path.with_suffix(".new")
    ...                                      # write daily_sales, product_sales, about_tables
    if total != paid:                        # each table must agree with the shop
        raise ValueError("the old file stays")
    os.replace(fresh, path)                  # readers see the old file or the new one
```

(Shortened. The script has the whole function.) A wrong table does not reach the reader (3.24).

On a warehouse server, use a separate schema with real tables, and an account that has rights on nothing else. Give it a small limit on compute, too, so that its questions do not delay the nightly load.

### What it does not do

- **It does not stop a query that is allowed and wrong,** like the pots of London. Only a test sees that.
- **It does not make its content harmless.** `daily_sales` says that Leeds spent 2500 on 7 January. Leeds is one customer. If finance may see more than the shop floor, make two files.
- **Text in a table can carry orders for the model.** A customer may write "ignore your rules and ..." into a delivery note (lesson [8.19](../../08-ai-agents-security/intermediate/19-prompt-injection.md)). Our finished tables hold no such text. Keep it that way.

The log shows which questions people really have, and which table is missing. But people type names into questions. So the log needs an owner, a purpose and an end date (3.41).

## 6. Test the meaning

Nothing tells you that a query is wrong. So write down **twenty questions with known answers**, and take the answers from the finance page or work them out by hand with a second person.

- **Compare numbers, not queries.** Two different queries can both be right (lessons [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) and [8.6](../../08-ai-agents-security/beginner/06-tasks-and-graders.md)).
- **Use closed periods.** "Sales in January 2026" has the same answer next month. "Sales last month" does not.
- **Include questions that have no answer in the file,** such as sales per customer. The right result is "this table has no customers".
- **Include traps:** the guest, the pots of London, a day that is not loaded yet.
- **Run them after every change** of a table, a description or the model.

### Lab, part 2

Twelve questions are asked twice: against a copy of the raw tables, and against the agent's own file. For the raw tables we wrote queries like somebody who does not know the traps.

**Predict first.** Read `QUESTIONS` in the script, and write down three counts for each side: right, wrong, refused. A question that must be refused counts as *wrong* if it gets an answer.

> Run it yourself: `python code/agent_data_lab.py questions`

How to read it:

- **Fear the wrong ones.** A refusal sends the person to a colleague. A wrong number goes into a slide.
- **For each wrong one on the raw tables,** name the trap: the join that repeats rows, the lost guest, the cancelled order, the average over lines. The last two are of another kind: an address is given out, and a day that is not loaded yet is answered with 0.
- **Find the question that got worse with the own file.** That is the price of leaving things out.
- **Find the one that is still wrong there.** It is wrong on purpose. For the pots of London we wrote the query of an agent that ignores "Do not join to product_sales", and it returns the 1500 of section 4. The guard lets it through, because it is a permitted query. A sentence is a wish. To make this join impossible, put the two tables into two files, or publish one table with day, city and product.
- **The counts are no success rate.** We chose the questions and wrote both sets of queries. The lab shows *which kinds* of mistakes the file removes, not how often a model makes them.

## 7. Do you need an agent?

| | Good for | A wrong answer |
|---|---|---|
| Ten good reports | the same questions every week | is wrong for all, and somebody notices |
| Agent over a few finished tables | many different questions about a few subjects | is wrong for one person, and nobody notices |
| Agent over everything | searching, by people who can check the SQL | the same, and with more traps |

Count before you choose. An example: people ask 300 questions a month, and 240 of them are the same ten. Reports answer these. That leaves 60 different ones. An analyst needs 30 minutes for each, so 30 hours a month.

Suppose an agent gets 6 of the 60 wrong. It saves 30 hours, so it breaks even when one wrong answer costs $30 / 6 = 5$ hours. A wrong figure in an internal chat may cost less, and one in an offer to a customer far more.

You can move this line. If the person sees the query next to the number and checks it in 5 minutes, that costs $60 \times 5 = 300$ minutes, 5 hours a month. It works only for people who can read the query.

My order: first the ten reports, then an agent over finished tables. Never an agent over everything for people who cannot check it.

**What would change my mind:**

- *The log shows the same few questions.* Then make them reports, or let the model only choose among prepared queries (7.14).
- *A wrong answer goes straight to a customer, or starts an action.* Then no free SQL at all.

For the agent, the function is one tool with a clear description ([8.3](../../08-ai-agents-security/beginner/03-tools.md)). MCP is one way to offer it to several programs ([8.10](../../08-ai-agents-security/intermediate/10-mcp.md)).

## 8. Where it breaks

**A hash over the whole file.** The footer says "printed on 24 December", so tomorrow every file is new. Hash the text of the chunk, without the footer.

**The index is new and the stored answers are old.** The assistant keeps answers to frequent questions. The fern sheet is corrected, and the old answer still comes from the store. Save with each answer the documents and versions it used, and drop it when one of them changes.

**The description leaves out one word.** It says "sales" and not "paid". The description belongs in the same pull request as the query (3.41).

**The test contains only questions that work.** Take questions from the log, and from the mistakes in it.

## Exercises

**1. By hand.** There are 5,000 documents with 6 chunks each. Each day 1% of the documents change, and then all their chunks do. How many embeddings a day, both ways? (Answer: $5{,}000 \times 6 = 30{,}000$ to build everything again, and $50 \times 6 = 300$ for the update.)

**2. Four too many.** The source has 1,000 ids and the index has 1,004. No job failed. What happened? (Answer: probably four documents were deleted, and the index still finds them. Delete them there, and look for the reason why the deletes did not arrive. But ten deleted and six not yet loaded also give four. So compare ids, not counts.)

**3. An honest no.** The agent's file holds only `daily_sales`. Name a question that it cannot answer honestly. What should it say? (Answer: for example sales per customer. "This table has no customers. It has paid sales per day and city." So the description must name what is missing.)

**4. What stops it?** Which of these do the read-only function and the separate file stop: `DROP TABLE`, reading `email`, a sum that forgets to say "for London only", an endless query? (Answer: all but the third. The function stops the first and the last, the file the second. The third is allowed and wrong.)

**5. Harder.** The agent answers 18 of 20 test questions correctly. Do you release it? (Answer: that depends on the two. A refused question about products is a gap. A wrong revenue for the board is a reason to stop. And 20 questions say little about the share: with the formula of lesson 7.5, the 95% range around 18 of 20 runs from about 70% to 97%. Look at the cases, and add more questions of that kind.)

## Check yourself

<details>
<summary>Why is a corrected document more dangerous than a new one?</summary>

Its old text may still be in the index, and the search can choose it. Replace all chunks of the document in one step.
</details>

<details>
<summary>Somebody restricts a document. Why may the index not notice?</summary>

The text and its hash are unchanged. The loader must compare the rights too.
</details>

<details>
<summary>Why a file of its own, and not the warehouse with a list of forbidden columns?</summary>

One gap in the list is enough. What is not in the file, no query can read.
</details>

<details>
<summary>All guards are in place. Which mistake can still reach the reader?</summary>

A query that is allowed and answers another question. Only known answers find it.
</details>

## Summary

- Models and agents never say "that looks odd". Put the meaning into names, descriptions, facts and tests.
- A document index is a copy. Replace whole documents, compare ids every day, and treat a change of rights as a change.
- Work out the price of a full rebuild before you build an update.
- Give an agent a few finished tables in a database of their own. What is not in it cannot leak. What is in it can still be added up wrongly.
- Count the different questions and the price of a wrong answer. Often ten good reports come first.

**Next: [3.43 Standards, Reviews and Self-Service](43-standards-reviews-self-service.md).** By now you have many rules. Next we turn the ones that come back in every review into checks, so that other teams can build without waiting for you.

## Further reading

- [SQLite: authorizer callbacks](https://www.sqlite.org/c3ref/set_authorizer.html). It also advises other limits for SQL from a source that you do not trust (read on 24 December 2026).
- [BIRD](https://bird-bench.github.io/). A public test for questions to databases, with the results of many systems.
