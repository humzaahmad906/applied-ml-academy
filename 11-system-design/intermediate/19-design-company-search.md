# 11.19 Design Case: Search over a Company's Documents

A new colleague in sales types "parental leave" into the company's search. The page stays empty. The leave policy is in the index, every employee may read it, and nothing is broken in the logs.

A week later the opposite happens. Somebody who moved out of the legal team asks about a supplier, and the answer quotes a contract they lost access to yesterday.

Both problems come from the same place: who may read what. Here, permissions shape the design more than the language model does.

By the end you will be able to:

- size an index for ten million documents, on paper
- show why filtering after the search gives empty pages, and work out how bad it is
- choose between one filtered index and one index for each department
- make a removed permission take effect at once, even when the index is late
- change the embedding model without a day of bad results

**You need:** lessons [7.12](../../07-llm-applications/intermediate/12-vector-search.md), [7.13](../../07-llm-applications/intermediate/13-hybrid-and-reranking.md), [11.4](../beginner/04-sums-on-paper.md) and [11.7](../beginner/07-when-parts-fail.md). **Time:** about 2 hours.

The sums and simulations are in [`code/company_search_case.py`](../code/company_search_case.py). The case is invented. Loads, prices and speeds are example values unless a source is given.

## 1. The request

> "Nobody finds anything here. We have documents in the wiki, on shared drives and in the contract system. We want one box where staff ask a question and get an answer with links. It must respect permissions, of course."

The last sentence sounds like a detail. It is the hardest requirement in the request.

## 2. Questions and assumed answers

| We ask | Assumed answer | Why it matters |
|---|---|---|
| How many documents, how long? | 10 million, about 8 pieces each | Sets the memory |
| How many change? | 1% a day, including permission changes | Sets the indexing work |
| Who asks, how often? | 5,000 staff, 10 questions each on a working day | Sets machines and the model bill |
| Where do permissions live? | In each source system, by group, with exceptions for single people | Decides the options |
| How fast must a removed permission work? | At the next question | Rules out a nightly copy as the only guard |
| How fast must a new document appear? | Within 15 minutes | Allows a queue |
| How long may an answer take? | First words within 3 seconds | Allows reranking |
| May we say that a hidden document exists? | No | Changes the error messages |

**Out of scope:** questions about numbers in databases, and any action on a document. The system reads and never writes.

Note the two speed rules. A new document that shows up ten minutes late is a small annoyance. A removed permission that works ten minutes late is a leak. We will need two mechanisms.

## 3. The sums

**Pieces and memory.** Ten million documents of 8 pieces are 80 million pieces. With 768 numbers each:

- at 4 bytes a number: $80{,}000{,}000 \times 768 \times 4 = 245.8$ GB
- at 1 byte a number: $61.4$ GB

One byte loses some precision, so the full vectors stay on disk to check the shortlist again. HNSW links take about 128 bytes a piece (both from lesson 7.12): $80{,}000{,}000 \times 128 = 10.2$ GB. In memory we need $61.4 + 10.2 = 71.7$ GB (added before rounding).

Take a machine with 128 GB and fill it to 70%, which is 89.6 GB. One copy fits on one machine. We want a second copy for the day the first machine dies, so **2 machines**.

**Questions.** $5{,}000 \times 10 = 50{,}000$ a day. They fall in 8 hours, so 1.7 a second, and 5.2 a second if the busiest hour has three times the average. That is very little. The machines are there to *hold* the index, not to be fast.

**Changes.** 1% of 10 million is 100,000 documents, or 800,000 pieces a day. That is 9.3 a second.

**Building it all.** If one GPU embeds 2,000 pieces a second (example), 80 million take 40,000 seconds, or 11.1 hours.

But first the documents must be *read* from the source systems. Suppose the contract system and the wiki together let us fetch 50 documents a second (example). The first load then takes $10{,}000{,}000 / 50 = 200{,}000$ seconds, or 2.3 days. The embedding model is not the slow part. Ask the owners of the source systems for their limits in the first week.

**Money.** Two index machines at an example \$1 an hour: $2 \times 730 = 1{,}460$ dollars a month.

For the answers, say the model reads 8 pieces of 400 tokens plus 600 tokens of rules and question: 3,800 tokens. It writes 300. With the prices for Claude Sonnet 5.6 in lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md), \$2 and \$10 per million tokens:

$$
\frac{3{,}800 \times 2 + 300 \times 10}{1{,}000{,}000} = 0.0106 \text{ dollars}
$$

With 21 working days there are 1,050,000 questions a month, so \$11,130. That is over seven times the index machines. If the budget is tight, send fewer pieces, or use a smaller model for easy questions (lesson [11.17](17-routing.md)).

## 4. Why filtering afterwards fails

The simplest way to respect permissions is this: search everything, take the best 10 pieces, remove those the user may not see.

Suppose a user may read 5% of the pieces, scattered at random. Each of the 10 results is forbidden with chance 0.95. All 10 are forbidden with chance

$$
0.95^{10} = 0.599
$$

**Six questions out of ten give an empty page**, although allowed pieces exist. This is the colleague from the start of the lesson.

### Can we just take more?

Take $m$ pieces instead of 10. On average $0.05\,m$ remain, so 200 seem enough to keep 10. But that is only the average. The number that remains varies with a standard deviation of $\sqrt{m \times 0.05 \times 0.95}$. For $m = 200$ this is 3.1, so a list of 7 is quite normal.

To be nearly sure, ask that the average minus two standard deviations is still 10:

$$
0.05\,m - 2\sqrt{0.0475\,m} = 10
$$

Write $s = \sqrt{m}$. This is $0.05 s^2 - 0.436 s - 10 = 0$, which gives $s = 19.16$ and $m = 367.01$, so 368 pieces.

Now take an apprentice who may read 0.1%. Even for the average we need 10,000 pieces. No single $m$ is good for everyone, and people with the least access are served worst. Your test account, which can read everything, will never show the problem.

### Real access is not random

Real access comes in blocks: sales reads sales documents. That changes the picture in both directions.

- A salesperson asks about **sales**. Most top results are sales documents, so the filter removes little.
- The same salesperson asks about **the leave policy**. The best 100 pieces may all belong to HR drafts they cannot open. The one public policy is number 140, so the page is empty.

In the second case the misses are not independent. If the first result is forbidden, the next one probably is too. So $0.95^m$ is far too hopeful there.

### Filter inside the search

Give the search the list of allowed groups, and let it count only allowed pieces towards its 10. There are three cases:

- **Few allowed pieces:** skip the vector index and compare all of them. Someone with access to 40,000 pieces needs $40{,}000 \times 768 = 30.7$ MB read. That is quick, and exact.
- **Many allowed pieces:** walk the HNSW map and skip forbidden pieces while walking.
- **In between:** too many pieces to compare them all, and so many forbidden ones on the map that the walk gets lost. [Qdrant's documentation](https://qdrant.tech/documentation/concepts/indexing/) describes this case (read on 23 December 2026). Its answer is to add extra links between pieces that share a filter value, and those are only built if the filter field was indexed *before* the vectors.

## 5. Two options

**Option A: one index, filtered inside.** Every piece carries the groups that may read it. A question carries the groups of its user.

**Option B: one index for each department.** The user's question goes only to the indexes they may use, and the results are merged.

Lesson 7.12 recommends separate indexes when each *customer* has their own data. But customers never share documents, and departments do. Suppose a document belongs to 1.5 departments on average (example). Every shared document must be stored in each index, so 80 million pieces become 120 million, and 71.7 GB become 107.5 GB. That no longer fits in the 89.6 GB of one machine: 4 machines instead of 2.

| | A: one index, filter inside | B: one index per department |
|---|---|---|
| Memory for one copy | 71.7 GB | 107.5 GB with our overlap |
| Machines with a second copy | 2 | 4 |
| Document shared with one extra person | one more label | no good place for it |
| User in four departments | one search | four searches, then a merge |
| Keyword scores | comparable | not comparable: "rare word" is counted per index |
| Bug in the filter | can show anything | can show only the indexes that were opened |
| Hard part | settings for users with little access | copies that drift apart |

BM25 weighs a word by how rare it is (lesson [7.6](../../07-llm-applications/beginner/06-keyword-search-bm25.md)). "Clause" is common in the legal index and rare in the sales index, so the same match scores differently. You would have to merge by rank, as in lesson 7.13.

## 6. The choice

**We choose A**, with one exception. The deciding facts are the assumed answers: documents are shared between departments, and there are exceptions for single people. Option B has no place for "this file, and also Ana".

The exception: a small set of documents where a filter bug would be a disaster, such as personnel files and merger plans. They get their own index, or stay out of the search.

### Labels: groups, not people

What do we write on each piece? Suppose we list the people. A page for all staff then carries 5,000 names. And when one person leaves a team that owns 100,000 documents, 800,000 pieces need a new label.

So we store **groups**, and look up the user's groups when they ask. When a person leaves the team, their next question carries one group less, and nothing in the index changes. A single-person exception becomes a small group with one member.

This handles changes to *people*. The other kind is a change to a *document*: a contract is moved from "all staff" to "legal". That one does need new labels on its 8 pieces, and it arrives through the queue, some minutes late.

### Two checks, for two reasons

So the index can be late. How late, in a real product? [Microsoft's page on document-level access](https://learn.microsoft.com/en-us/azure/search/search-document-level-access-overview) describes a roughly daily automatic refresh for permission lists on one kind of storage, and says plainly that a refresh "doesn't provide immediate revocation" (read on 23 December 2026). With a daily refresh, a permission removed at a random moment stays open for 12 hours on average, and 24 at worst.

The answer is a second check. After ranking, and **before the model reads anything**, ask the source system about each remaining piece: may this user read this document *now*?

![The path of a question: a filter inside the search, then a check at the source before the model](../images/company-search-gates.svg)

- **The filter in the index is for finding.** Without it, pages are empty. It may be a little late.
- **The check at the source is for safety.** It must never be late, and it sees only a short list, so it is cheap.

How cheap? We check 20 candidates and pass on the first 8 that are allowed. At peak that is $20 \times 5.2 = 104$ checks a second.

Errors remain. A label that is **too wide** lets a forbidden piece into the candidates, and the second check removes it. A label that is **too narrow** hides a document the user may read, and nobody finds out. So once a day, compare the labels of a random sample of documents with the source, and count both kinds.

### Why not let the model keep the secret?

You could pass everything to the model with a note: "do not mention documents the user cannot see." But a model can be talked out of a rule (lesson 8.19 (Prompt injection against your own agent)). Text that never reaches it cannot be leaked by it. Permissions belong in code.

### The time budget

First words are due within 3 seconds. These are allowances, to be tested later:

| Step | Milliseconds |
|---|---|
| Look up the user's groups | 50 |
| Embed the question | 50 |
| Vector and keyword search, side by side | 150 |
| Rerank | 200 |
| Check 20 documents at the source | 100 |
| Model reads and writes the first word | 1,500 |
| **Sum** | **2,050** |

This leaves 950 ms for a slow day.

## 7. Changes: late, twice, in the wrong order

Each change in a source system puts a message in a queue: document, version, new text or new groups. A worker cuts, embeds and labels, and writes to the index. Queues deliver some messages twice and some out of order (lesson 9.16 (Queues, events and functions)).

By hand: version 3 says "legal only". Version 4 deletes it. Version 3 was slow to embed, and arrives after version 4.

| Rule | After version 4 | After the late version 3 |
|---|---|---|
| Last to arrive wins | gone | **back in the index** |
| Highest version wins, no memory of deletions | gone | **back in the index** |
| Highest version wins, deletion kept as a marker | marker with version 4 | marker with version 4 |

In the middle row, the record is really gone, so there is no version 4 left to compare with. A deletion must leave a marker behind, at least as long as a message can stay in the queue.

```python
def apply_newest(index, change):
    document, version, groups = change
    if document not in index or version > index[document][0]:
        index[document] = (version, groups)          # groups=None is a deletion marker
```

A deleted document must also leave *everywhere*: vector index, keyword index, stored text, saved answers. Give all its records the same document id.

### Changing the embedding model

Vectors from two models cannot be compared: number 17 of one has nothing to do with number 17 of the other. So you cannot replace pieces one by one.

Build the new index **beside** the old one:

1. **Send every change to both** from now on. The full build takes 11.1 hours, and meanwhile $800{,}000 \times 11.1 / 24 \approx 370{,}000$ pieces change.
2. **Fill the new index** from the stored text, not from the source systems. The version rule above protects newer changes from the slower full copy.
3. **Compare** both on your fixed set of questions (lesson [7.15](../../07-llm-applications/intermediate/15-testing-rag.md)), with permissions switched on.
4. **Switch** by changing one setting that says which index answers. Questions must be embedded with the matching model, so model and index change together, in the same setting.
5. **Keep the old index** and keep updating it until you are sure. Going back is then one setting too.

The price is memory. Meanwhile you hold two indexes with two copies each: 4 machines instead of 2, or \$1,460 a month more.

## 8. When parts fail

| What fails | What users see | What the system does | Who acts |
|---|---|---|---|
| Permission check does not answer | "Search is not available right now" | Shows **nothing** | On-call for search, then the owner of the source |
| One index machine | Nothing changes | The second copy answers | On-call, same day |
| Indexing falls behind | Results, with "last updated at 09:40" | Queue grows; alarm on the age of the oldest message | Indexing team |
| Language model | A list of documents, no written answer | Skips the last step | On-call |
| Labels wrong after a bad release | Missing results, or many pieces refused by check 2 | Alarm on the share refused | Search team, roll back |

**Permission check down: show nothing.** Elsewhere a worse answer beats no answer. Here a guess can leak a contract. This is called **failing closed**. It has a price: search is now down whenever the permission service is down. If both work 99.9% of the time and fail independently, together they work $0.999^2 = 99.8\%$. Tell the client now, so that nobody "fixes" it at night by switching the check off.

**Model down: show the documents.** For many questions the right link is all the user wanted. Build this page early. It is your first useful version.

## 9. When one search is not enough

Somebody asks: "Which of our supplier contracts end before June, and who signed them?" No single passage holds the answer.

**What is missing.** One search gives the model 8 pieces. This question needs a list of contracts, then a look into each one. So the model must search, read, and decide what to search next. That is an agent with one tool, our search (lesson [8.2](../../08-ai-agents-security/beginner/02-the-agent-loop.md)).

**What stays.** Both permission checks, in every round. The tool never gets more rights than the person who asks (lesson [8.22](../../08-ai-agents-security/intermediate/22-whose-key-is-it.md)), and the model never sees a login.

**What is new.** Four parts:

1. **A loop.** After reading, the model may search again.
2. **A limit** on steps and dollars, counted in code.
3. **A store of steps**, so that the work goes on after a crash (lesson [8.14](../../08-ai-agents-security/intermediate/14-surviving-a-crash.md)).
4. **A gate for tools.** It lets through only reading, with this user's rights. If the agent ever writes, a person approves first (lesson [8.21](../../08-ai-agents-security/intermediate/21-permissions-and-approval.md)).

![The company search with a loop from the model back to the search, a limit on the loop, a store of steps and a gate around the search tool](../images/company-agent.svg)

Compare it with the drawing in section 6: no box was removed, and the four parts with a badge are what makes it an agent.

**The time, by hand.** One round of embedding, search, reranking and checking takes $50 + 150 + 200 + 100 = 500$ ms. The model needs 1,500 ms, so a round is 2,000 ms. With one look-up of the groups, four rounds take

$$
50 + 4 \times 2{,}000 = 8{,}050 \text{ ms}
$$

We promised 3 seconds. So this becomes a second button, "look deeper", that shows its steps. It is not the new default.

**The load.** If one question in ten takes four rounds, the average is $0.9 \times 1 + 0.1 \times 4 = 1.3$ rounds. The source must then answer $104 \times 1.3 \approx 135$ checks a second.

**How it breaks.** Text in a document can give the agent orders (lesson [8.19](../../08-ai-agents-security/intermediate/19-prompt-injection.md)). It can only read what this user may read, which keeps the damage small, but the answer page must not load images or links that such a text put there. And the tokens grow with the square of the steps ([lesson 11.17](17-routing.md), section 6).

**When not.** If the logs show few questions of this kind, make a report or a table of contracts. That is cheaper and exact. Lesson [8.26](../../08-ai-agents-security/advanced/26-from-wish-to-agent-design.md) shows how to decide.

## 10. What would change the decision

- **Departments share almost nothing, by law.** The overlap falls towards 1.0 and exceptions disappear. Option B then costs no extra memory, and a filter bug can show less. Choose B.
- **The source systems cannot answer 104 checks a second.** Keep a fresh copy of the permissions beside the search, fed by its own fast queue. "At the next question" becomes "within a minute", and the client must agree in writing.
- **Staff mostly type exact names and numbers.** Start with keyword search and permissions alone.

## 11. The experiment

> Run it yourself: `python code/company_search_case.py`

**What is compared.** There are 40,000 made-up pieces from 20 departments, each with its own subject. Every user may see one twentieth, in three situations: scattered at random; one whole department, with a question about it; one whole department, with a question about another. For each, we take 10, 100 or 400 and filter afterwards, or filter inside.

**How it stays honest.** All methods get the same questions, and the search is exact. So a difference comes from the filter, not from an index setting. Five seeds show how much the result moves.

**How to read it.**

- *Scattered access, take 10:* the share of empty lists should be near the 0.599 we worked out. If not, look for a bug.
- *Own subject:* if filtering afterwards does nearly as well, that explains why the bug survives a demo.
- *Other subject:* compare taking 400 here with taking 400 under scattered access. If many lists are still empty, taking more is no repair.
- *Filter inside shows 10 every time.* It returns the closest pieces the user *may* see, and they can be about something else. You still need the rule for "I found nothing" from lesson [7.9](../../07-llm-applications/beginner/09-answers-you-can-check.md).

The last part delivers changes late and twice, and counts wrong records under two rules. "Highest version wins" must give zero for every seed.

**What it cannot tell you.** Real subjects are messier, and speed is not measured. Before launch, repeat the test on your own index with the real groups of 50 employees, chosen from those with the *least* access.

## 12. Where it breaks

- **Saved answers.** A cache that knows only the question will show one person's answer to another. Put the user's groups and the index version in the key (lesson [7.20](../../07-llm-applications/intermediate/20-keeping-it-healthy.md)). Check the cited documents at the source before you show a saved answer.
- **Old chats.** An answer from March quotes a contract the user lost in April. Check again when a chat is opened, or delete chats after a fixed time.
- **Hints.** "3 results were hidden" tells the user that something exists. Hidden must look exactly like absent.
- **Files shared by mistake.** Search makes them findable. Before launch, list the documents open to everyone and let their owners look.

## Exercises

**1. Size it.** A second company has 20 million documents of 5 pieces, with 1,024 numbers each. How much memory do the vectors need at 4 bytes and at 1 byte, and with links? (Answer: 100 million pieces. 409.6 GB, 102.4 GB, and $102.4 + 12.8 = 115.2$ GB with links.)

**2. Empty pages.** A user may see 2% of pieces at random. You take 50 and filter. How often is the page empty, and how many must you take to keep 10 on average? (Answer: $0.98^{50} = 0.364$, so 36%. $10 / 0.02 = 500$.)

**3. Catching up.** The indexing worker is down for 6 hours. How long does it need to catch up if embedding is the limit (2,000 pieces a second), and if reading from the source is (50 documents a second)? (Answer: 25,000 documents, or 200,000 pieces, are waiting, and new ones keep coming. Embedding: $200{,}000 / (2{,}000 - 9.3) \approx 100$ seconds. Reading: $25{,}000 / (50 - 1.16) \approx 512$ seconds.)

**4. Which check catches it?** (a) A person leaves the legal group. (b) A contract is moved from "all staff" to "legal", and the queue is 20 minutes behind. (c) A policy is opened to all staff, and its message was lost. (Answer: (a) Check 1, because groups are looked up at each question. (b) Check 2. (c) Neither. The document stays hidden from people who may read it, and only the daily comparison finds it.)

## Check yourself

<details>
<summary>The index already filters by group. Why check again at the source?</summary>

Labels in the index arrive through a queue and can be late. The source knows the permission now.
</details>

<details>
<summary>Why must a deletion leave a marker?</summary>

An older message can arrive after it. Without the marker there is no version to compare with, and the old document comes back.
</details>

## Summary

- Memory, not traffic, sets the number of index machines here. The model costs more than the index.
- Taking 10 and then filtering leaves 60% of pages empty for a user who may see 5% at random. When access comes in blocks, taking more may not help.
- Filter inside the search to find things. Check at the source to be safe. The second check comes before the model.
- Label pieces with groups, and look up people at question time.
- Permission check down: show nothing. Model down: show the documents.
- An agent adds a loop around the search. The two checks stay, and limits on steps and money are new.

**Next: [11.20 Design Case: Ten Million Pages a Day](20-design-document-pipeline.md).** There, the largest bill is not for machines.

## Further reading

- [Qdrant: Indexing](https://qdrant.tech/documentation/concepts/indexing/), the section on the filterable HNSW index.
- [Microsoft: Document-level access control](https://learn.microsoft.com/en-us/azure/search/search-document-level-access-overview), the section on permission freshness.
