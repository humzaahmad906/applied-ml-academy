# 11.12 Design Case: Product Search

A shop has 20 million products. A customer types `SM-7741-B`, the code printed on the back of a broken part. The shop sells that part. The search page shows phone cases.

The team had just replaced its old keyword search with a "smart" one that compares meanings. It is better at "warm jacket for a rainy trip". It is worse at a code, because a code has no meaning to compare.

The usual reaction is to add more: both searches, then a large model to sort the results. Each addition costs machines and time, and can fail. In this lesson we design the whole system on paper and make every part earn its place.

By the end you will be able to:

- turn a load into memory, machines and dollars for a search system
- split 300 ms between the parts, and say what happens when one part is late
- compare a cheap and an expensive design in one table
- find a third design between the two, and say which facts would change your choice

**You need:** lessons [11.4](../beginner/04-sums-on-paper.md), [11.6](../beginner/06-caches.md) and [11.10](10-two-stage-ranking.md), and [7.13](../../07-llm-applications/intermediate/13-hybrid-and-reranking.md) for hybrid search. **Time:** about 2 hours.

The sums are in [`code/search_case.py`](../code/search_case.py). The shop is an example. So are the machine speeds and prices, unless a link says otherwise. The design follows the eight parts of [lesson 11.1](../beginner/01-from-request-to-design.md).

## 1. The request

> "Our search is embarrassing. People type exactly what they want and get rubbish. We want search that understands them, like the big shops have. It must not get slower. Can you have it before the holiday season?"

First we need to find out what "rubbish" means.

## 2. Questions and assumed answers

| Question | Assumed answer | Why it matters |
|---|---|---|
| Which searches fail today? | Codes, spelling mistakes, and long descriptions | Three different problems with three different repairs |
| What is a good result? | The customer orders something they do not send back | A click is not the goal |
| How fast? | First results within 300 ms, for 99 of 100 searches | Sets how much work we may do |
| What changes, and how often? | Text rarely. Price and stock all day | Two kinds of data, two paths |
| May a price on the page be old? | Never. The *order* may be a few minutes old | Prices are read live |
| Are results personal? | No, not in the first version | Decides if results can be stored and shared |
| What must never happen? | An empty page during the holiday season | Sets the failure plan |

**Out of scope:** advertising places and search by photo.

## 3. The load

- **20 million products**, each with a title, a description, a category, a price and a stock count.
- **5,000 searches a second at peak.** We take the peak as three times the average, so about 1,667 a second on average, or 4.38 billion in a month of 730 hours.
- **Stored results answer 60% of searches.** Many people type "phone case". We keep the list of product numbers for such a search and use it again.

That 60% is a guess, and you can check it before you build anything. Take one day of old searches, play them in order through a simulated cache as in lesson 11.6, and count the hits. Almost every number below depends on it.

After the stored results, $5000 \times 0.4 = 2000$ searches a second need real work. We call these **fresh** searches.

## 4. The sums

### Memory

A small embedding model such as [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) turns a text into 384 numbers. At 4 bytes a number:

$$
20{,}000{,}000 \times 384 \times 4 = 30.7 \text{ GB}
$$

Rounded to 1 byte a number, it is 7.7 GB. The HNSW index from [lesson 7.12](../../07-llm-applications/intermediate/12-vector-search.md) adds links: with $M = 16$, up to 32 links of 4 bytes on the lowest level, 128 bytes a product:

$$
20{,}000{,}000 \times 128 = 2.56 \text{ GB}
$$

Together about 10.2 GB, so one ordinary machine holds all of it, and memory is not the problem here. This has to be in memory. The [Elasticsearch guide](https://www.elastic.co/docs/deploy-manage/production-guidance/optimize-performance/approximate-knn-search) warns that once the data no longer fits, searches read from disk and "latency climbs sharply" (checked 23 December 2026). The exact 4-byte vectors can stay on disk, for a second look at the best few.

### The expensive part

A cross-encoder reads the search and one product together (lesson 7.13), so each pair is a full run of the model. Rerank 50 products for every search:

$$
5000 \times 50 = 250{,}000 \text{ pairs a second}
$$

Say your load test shows 5,000 pairs a second on one GPU. That is 50 GPUs with no room. With stored results, 2,000 fresh searches make 100,000 pairs a second, or 20 GPUs.

Those are still GPUs at 100% use, and lesson 11.5 showed what waiting does there. With `machines` from lesson 11.4, 60% use and one spare:

| | Pairs a second | At 60% use | With a spare | Dollars a month at \$2 an hour |
|---|---|---|---|---|
| Nothing stored | 250,000 | 83.3, so 84 | 85 | \$124,100 |
| 60% stored | 100,000 | 33.3, so 34 | 35 | \$51,100 |

This is the cost of personal results. If every customer gets their own order, no list can be shared, the stored share falls towards zero, and 35 GPUs become 85. A personal touch can come later, as a cheap last step on a shared list.

### The cheap parts

The speeds are examples. Every processor machine costs \$1 an hour, or \$730 a month.

| Part | Work at peak | One machine does | Machines |
|---|---|---|---|
| Keyword search | 2,000 searches | 250 | 13.3, so 14, plus a spare: 15 |
| Vector search | 2,000 searches | 500 | 6.7, so 7, plus a spare: 8 |
| Small ranking model, 200 products each | 400,000 products | 100,000 | 6.7, so 7, plus a spare: 8 |

The small ranking model is made of boosted trees (lesson 4.10, Gradient boosting). It scores a product from a few dozen prepared numbers: the BM25 score, whether the brand matches, sales last week, the share of orders sent back. At 100,000 products a second it needs 10 millionths of a second per product. The cross-encoder needs 200.

## 5. How the small ranking model learns

A small model can be a good ranker if it is trained for the right goal. We care about the **order** of the products, so train on pairs. Take one search, a better product $i$ and a worse one $j$, with scores $s_i$ and $s_j$. The loss is

$$
L = \ln\left(1 + e^{-(s_i - s_j)}\right)
$$

If the better product is ahead by 1, the loss is $\ln(1 + e^{-1}) = 0.31$. If it is behind by 1, the loss is $\ln(1 + e) = 1.31$.

But this loss cares as much about places 9 and 10 as about places 1 and 2. Customers do not. Use the weights of nDCG from [lesson 7.6](../../07-llm-applications/beginner/06-keyword-search-bm25.md), where place $r$ is worth $1/\log_2(r+1)$. Swapping one good and one bad product changes the sum by:

- places 1 and 2: $1 - 0.631 = 0.369$
- places 9 and 10: $0.301 - 0.289 = 0.012$

The first mistake is 31 times worse. **LambdaMART** multiplies the push from each pair by exactly this change, and fits boosted trees to the pushes. [Burges (2010)](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/) explains it step by step. In LightGBM it is the objective [`lambdarank`](https://lightgbm.readthedocs.io/en/latest/Parameters.html), and you pass the number of products in each search as `group`.

The training pairs come from what people did, and people click what is on top. Correct for that as in [lesson 11.11](11-learning-from-clicks.md), or the model learns to copy the old search.

## 6. Two options, and a third

**Design A.** Keyword search finds 200 products. The small ranking model sorts them. No GPU.

**Design B.** Keyword and vector search run side by side. Their lists are fused by place (lesson 7.13), and a cross-encoder sorts the top 50.

| | A: keyword, small model | B: keyword, vectors, cross-encoder |
|---|---|---|
| Processor machines | $15 + 8 = 23$ | $15 + 8 = 23$ |
| GPUs | 0 | 35 |
| Dollars a month | \$16,790 | \$67,890 |
| Exact codes | Strong, if codes are kept whole | Fusion can push the right one down |
| "Warm jacket for a rainy trip" | Weak when the product says "waterproof parka" | Strong |
| Uses sales, returns, stock | Yes, as inputs | Not by itself. Needs one more step |
| New things to run | One model file | An embedding model, a vector index, a GPU group |
| Way back | Easy | Easy, if A still runs |

### Is B worth it?

B costs \$51,100 a month more. If the shop earns \$5 on an average order, B must bring $51{,}100 / 5 = 10{,}220$ extra orders a month. Out of 4.38 billion searches, that is **one extra order in about 430,000 searches.**

So the GPUs are cheap next to the traffic.

But an effect as small as this is far too small to see in a normal test (lesson 4.28, Designing an A/B test). So ask whether B brings a gain large enough to measure, and large enough to pay for the people who will look after it. They are not in this table. [Lesson 11.21](21-unit-cost.md) adds them.

### Design C: send only the hard ones

Both designs treat all searches alike. But for "phone case" or a code, keyword search is good enough. The long descriptions are where it fails.

So C is A plus a second path. If keyword search finds few products, or none that contains all the words, the search goes on to vectors and the cross-encoder. Say that is 30% of the fresh searches, or 600 a second:

- vector search: a machine does 300 at 60% use, so $600 / 300 = 2$, plus a spare: 3
- pairs: $600 \times 50 = 30{,}000$ a second, 10 GPUs at 60% use, plus a spare: 11

| | A | C | B |
|---|---|---|---|
| Processor machines | 23 | 26 | 23 |
| GPUs | 0 | 11 | 35 |
| Dollars a month | \$16,790 | \$35,040 | \$67,890 |

C has a weakness that is not in the table: the rule that decides which searches are hard can be wrong. A search with 400 matches, all bad, never reaches the second path. We must measure those too.

## 7. The choice

**Build A first, then add the second path of C, and let an A/B test decide on B.**

1. **Codes and spelling.** Look for an exact match on the cleaned code first. Correct spelling with the words of past searches. This needs no GPU and repairs two of the three complaints.
2. **Design A**, live before the holidays. It is also the fallback of everything that comes later, so we need it anyway.
3. **The second path**, after the holidays, for the searches where A is weak.
4. **B for a share of the traffic.** If it beats C by more than the pass mark, buy the GPUs.

We give up something: this season, long descriptions will still work badly. We tell the client now, in writing.

### The time budget

This is the budget for a search with every step, as in design B. It covers everything the customer waits for:

![The path of one search, with the time each part may take](../images/search-budget.svg)

| Step | Limit |
|---|---|
| Network, there and back | 60 ms |
| Receive and check the request | 10 ms |
| Look for a stored result | 5 ms |
| Fix spelling, embed the search | 20 ms |
| Keyword and vector search, side by side | 50 ms |
| Fuse, then apply price and stock | 15 ms |
| Rerank 50 products | 60 ms |
| Build the page with live prices | 30 ms |
| Reserve | 50 ms |
| **Total** | **300 ms** |

Three points about this table:

- **The limit is not the working time.** Fifty pairs at 5,000 a second take 10 ms on a free GPU. The other 50 ms are for waiting in line.
- **Each limit is enforced.** At 60 ms the page stops waiting for the reranker and uses the order it has.
- **Design C has less room.** Its vector search waits for the keyword result, so each gets 25 ms. If a load test says that is too tight, start both at once for every fresh search. Then we need 8 vector machines and not 3, for \$3,650 a month more.

### Prices take another road

Say 2 million products change price or stock in a day. That is 23 a second on average, which sounds easy. But a sale starts at midnight, and 2 million changes in 10 minutes are 3,333 a second.

In many search engines a small change is not small. For Elasticsearch, a partial update saves network trips, but ["the document must still be reindexed"](https://www.elastic.co/docs/api/doc/elasticsearch/operation/operation-update) (checked 23 December 2026). A new price rewrites the title and the description too.

So we split the data:

- **Text and vectors** go in the search index. They change when a product changes.
- **Price and stock** live in a fast store, looked up by product number. The page always shows the price from here.
- **A copy of the price** is in the index too, so that "under \$50" can filter *during* the search. It may be a few minutes old.

The store has the last word. If the live price is \$52, the product is dropped. For a page of 24, fetch 30. If 5% of the copies are wrong, 1.5 of the 30 fall out on average, and the page is still full.

Stored results hold product numbers only, never prices. Their key is the cleaned search text, the country, the language, the filters, and the version of the ranking.

## 8. The failure plan

| What fails | What the customer sees | What the system does | Who acts |
|---|---|---|---|
| Reranker slow or down | Slightly worse order | After 60 ms, use the order from before. After repeated failures, stop calling it for a while | Search team, next working hour |
| Vector search down | Descriptions work worse | Keyword results only | Search team, next working hour |
| Keyword search down | Category pages with popular products | Serve stored results even if old | On-call person, now |
| Index update stuck | New products missing | Alarm on the age of the newest product in the index | On-call person, now |
| Live price store down | Results without a buy button | Never show the copied price as the real one | On-call person, now |
| A code finds nothing | "No exact match", then close codes, labelled | Log the search | Catalogue team, weekly |

### The one that breaks the sums

The stored results are lost, for example after a restart. All 5,000 searches are now fresh. Check each part.

**Keyword search.** 15 machines at 250 each carry 3,750 at most. We need 5,000. It falls over, and it is the fallback of everything else.

**The GPUs of design B.** 35 of them can do 175,000 pairs a second at full use, and 250,000 arrive. This part can shrink its work. At 60% use they do 105,000 pairs a second, which is $105{,}000 / 5000 = 21$ products a search. So the list drops from 50 to 21, and nobody gets an error.

Keyword search has nothing to shrink, so we size it for the bad day: $5000 / 150 = 33.3$, so 34, plus a spare: 35 machines in place of 15. The 20 extra machines cost \$14,600 a month. We pay it, because the client said "never an empty page". That brings design C to $35{,}040 + 14{,}600 = \$49{,}640$.

The small model is short as well: 5,000 searches of 200 products are 1,000,000 a second, and 8 machines do at most 800,000. It can drop to 90 products a search, or 450,000 a second.

The rule is general: **find the part that everything falls back on, and size that one without its helpers.**

## 9. What would change the decision

| If we learn that | Then |
|---|---|
| The log replay gives 30% stored, not 60% | Fresh searches grow by three quarters. B gets much more expensive, C stays affordable |
| Nearly all failing searches are codes and spelling | Stop after step 2. No vectors |
| B beats C clearly in the A/B test | Buy B. The sum in section 6 says the machines pay back easily |
| The shop has 200,000 products and 50 searches a second | One search engine with both searches built in, and one spare. This lesson is too much |

> Run it yourself: `cd 11-system-design/code && python search_case.py`

The script repeats the sums, then moves one guess at a time. Look for the guess with the widest range of cost, and measure that one first.

## 10. Test the results

**Offline.** Amazon published the [Shopping Queries Dataset](https://github.com/amazon-science/esci-data): real searches with up to 40 products each. People marked every product as Exact, Substitute, Complement or Irrelevant. [The paper](https://arxiv.org/abs/2206.06588) scores them with nDCG and gives them gains of 1, 0.1, 0.01 and 0 (both checked 23 December 2026).

Work one out. A search returns a substitute first and the exact product second. The sum is $0.1 + 0.631 = 0.731$. The best order gives $1 + 0.1 \times 0.631 = 1.063$. So nDCG is $0.731 / 1.063 = 0.69$.

Use it to compare A and B before you have labels of your own. Train the small model on the training part only.

**Report by group.** Split your own test searches into codes, brand and type, long descriptions, and spelling mistakes. Fix the pass mark in advance: "better on descriptions, and not worse on codes by more than 0.01". Give a paired range for each group ([lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).

**Online.** Compare orders kept per customer. Watch searches with no result, searches repeated in other words, and time at the 99th percentile.

**How to read it:**

- *B wins on descriptions and ties on codes.* Then ask how much of the gain C already catches.
- *B wins offline but not online.* The judges like products that customers do not buy, perhaps for their price. Do not buy the GPUs yet.
- *A wins or ties everywhere.* Keep A.
- *C is clearly behind B.* The rule for hard searches misses too many. Repair the rule before you pay for B.

## 11. Where it breaks

**1. Codes cut into pieces.** A tokenizer turns `SM-7741-B` into `sm`, `7741` and `b`, and each part matches other products. Index the code whole, in one clean form: capital letters, no dashes, no spaces. Clean the typed text with the same function.

**2. Fusion hides the only right answer.** With RRF and $k = 60$, a product that is first in one list and missing from the other loses to one at place 61 in both (lesson 7.13). For a code, that is the normal case. This is why exact codes get their own step, before any fusion.

**3. The model learns that sold-out products are bad.** A product out of stock for a month has no orders. If the training data does not record the stock, the model blames the product.

**4. New products never appear.** No sales, so a low place, so no sales. The small random share of lesson 11.11 breaks this circle.

## Exercises

**1. Larger vectors.** A new model gives 768 numbers. How much memory for 20 million products at 1 byte a number, with the links? (Answer: $15.36 + 2.56 = 17.9$ GB. Still one machine.)

**2. A shorter list.** Design B reranks 20 products and not 50. How many GPUs, and what do they cost a month? (Answer: $2000 \times 20 = 40{,}000$ pairs a second. Divided by 3,000 that is 13.3, so 14, plus a spare: 15. At \$1,460 each, \$21,900.)

**3. A new budget.** The client now wants 200 ms. Network, request, stored results and page take the same 105 ms. Which steps do you cut? (One answer: 95 ms are left. Embed 15, search 35, fuse and filter 10, reserve 35. The cross-encoder is gone, and the small model has to fit in the fuse step: 200 products at 10 millionths of a second are 2 ms.)

## Check yourself

<details>
<summary>B needs one extra order in 430,000 searches. Why not simply buy it?</summary>

That is only the break-even for the machines. It leaves out the people, the risk to code searches and the date. An A/B test must show a real gain.
</details>

<details>
<summary>Why is keyword search sized for 5,000 searches when only 2,000 normally reach it?</summary>

Because every other part falls back on it. If the stored results vanish, all 5,000 arrive at once, and it cannot make its work smaller.
</details>

## Summary

- Ask what "bad results" means. Codes, spelling and descriptions need different repairs, and only one of them needs a large model.
- Twenty million vectors fit on one machine. Reranking is what costs: 35 GPUs with 60% of results stored, 85 without.
- A small ranking model trained on pairs, with the top places weighted most, is a serious rival.
- Compare the extra cost with the traffic. Here the machines pay back with a tiny gain, so quality, risk and people decide.
- Sending only hard searches to the large model costs about half as much.
- Give each step a time limit with a fallback, and size the last fallback as if nothing else worked.

**Next: [11.13 Design Case: Payment Fraud, and Why Ads Need True Probabilities](13-design-fraud.md).** In search, only the order of the scores matters. When a score decides whether to block someone's payment, the number itself has to be true.

## Further reading

- Reddy et al., [Shopping Queries Dataset](https://arxiv.org/abs/2206.06588) (2022). How the products were judged, and three tasks to try.
- Burges, [From RankNet to LambdaRank to LambdaMART](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/) (2010). The full derivation of section 5.
