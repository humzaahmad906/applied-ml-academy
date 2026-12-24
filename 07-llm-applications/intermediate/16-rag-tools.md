# 7.16 RAG Tools at Work

Here is a whole RAG system in one line of a popular framework:

```python
answer = VectorStoreIndex.from_documents(docs).as_query_engine().query("Can I return an opened box?")
```

What size are the chunks? How many reach the model? What does the prompt say? Somebody chose an answer to each question, and it was not you.

You have now built every one of these parts by hand, so you can judge a tool by **what it hides**.

By the end you will be able to:

- say when plain NumPy or SQLite is enough, and when you need a vector database
- compute MaxSim, the score behind ColBERT, by hand
- find the defaults a framework chose, and print the prompt it really sends
- compare two tools fairly with the tests from lesson 7.15

**You need:** lessons [7.12](12-vector-search.md), [7.13](13-hybrid-and-reranking.md), [7.9](../beginner/09-answers-you-can-check.md) and [7.15](15-testing-rag.md). **Time:** about 2 hours with the lab.

The code is [`code/rag_tools_lab.py`](../code/rag_tools_lab.py). **Its experiments have not been run**, so this lesson gives no results from them. Every fact about a tool comes from its own documentation or source code, checked on 23 December 2026. These tools change fast, so check again.

## 1. What does a vector database add?

In lesson 7.7, search was one line: multiply a matrix by a vector and sort. A real product also has to:

1. **Keep the data** when the program stops.
2. **Store more than vectors**: the text, the source, the date, who may read it.
3. **Filter** on those fields.
4. **Update and delete** while other people search.
5. **Search faster** than one comparison per vector.

A vector database does all five. The first four are often the better reason.

### Work out the size first

Take a shop with 2,000 help pages, cut into about 10 chunks each. That is 20,000 chunks. The model `all-MiniLM-L6-v2` gives 384 numbers for each, at 4 bytes per number:

$$
20{,}000 \times 384 \times 4 = 30{,}720{,}000 \text{ bytes} \approx 31 \text{ MB}
$$

That fits in the memory of any laptop. In lesson 7.12, exact search over 50,000 vectors of 128 numbers took 1.2 ms, and this is only about 20% more work. **This shop does not need a vector index.**

Now take one million chunks, and count everything:

| Part | Sum for one chunk | Bytes |
|---|---|---|
| Vector | $384 \times 4$ | 1,536 |
| HNSW links on level 0 with $M = 16$ (lesson 7.12) | $2 \times 16 \times 4$ | 128 |
| Text (example: 800 letters) | $800 \times 1$ | 800 |
| Source, date, permissions (example) | | 200 |
| **Total** | | **2,664** |

One million of these is about 2.7 GB, plus the database's own overhead. With a model that gives 1,536 numbers, it becomes 7.3 GB.

### When plain tools are enough

**NumPy** is enough when the vectors fit in memory, one program does the searching, and the data changes rarely.

**SQLite** adds the first four points of our list. It is a database in a single file, and [Python includes it](https://docs.python.org/3/library/sqlite3.html). Store each vector as raw bytes:

```python
db.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, team INTEGER, text TEXT, vector BLOB)")
db.execute("INSERT INTO chunks VALUES (?, ?, ?, ?)", (1, 7, text, v.astype("float32").tobytes()))

rows = db.execute("SELECT id, vector FROM chunks WHERE team = ?", (7,)).fetchall()
X = np.stack([np.frombuffer(blob, "float32") for _, blob in rows])     # then X @ question, as always
```

The filter runs **before** the comparison, so the filter bug of lesson 7.12 cannot happen. (`np.stack` fails on an empty list, so handle the case where no row matches.)

You have outgrown this when one of these is true: exact search is too slow *when you measure it*, several servers must write at the same time, or the data no longer fits on one machine.

## 2. Three databases, and why each one

### pgvector: you already have Postgres

[pgvector](https://github.com/pgvector/pgvector) is an extension that adds a vector type to Postgres:

```sql
CREATE EXTENSION vector;
CREATE TABLE chunks (id bigserial PRIMARY KEY, team int, body text, embedding vector(384));
CREATE INDEX ON chunks (team);
CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);

SELECT id, body FROM chunks WHERE team = 7 ORDER BY embedding <=> $1 LIMIT 5;
```

`<=>` is cosine *distance*, so small is good. `$1` is the question's vector.

- **Why choose it.** The vectors sit next to your other data. You can delete a customer and all their chunks in one transaction.
- **What to know.** Without the HNSW index, search is exact. A `vector` index takes at most 2,000 numbers per vector. The half-precision type `halfvec` takes 4,000.
- **Filters.** With an HNSW index, the filter is applied to what the index returns. An *iterative scan* keeps searching until there are enough results. Version 1.0.0, released on 8 December 2026, switches it on by default for HNSW. In 0.8 you had to switch it on yourself. The scan still stops after about 20,000 rows by default, so a very narrow filter can come back short.

### Qdrant: search is a service of its own

[Qdrant](https://qdrant.tech/documentation/) is a separate server, with an Apache 2.0 licence. It stores **points**: an id, a vector, and a **payload**, which is a small JSON object.

- **Why choose it.** With an index on a payload field, Qdrant adds links to the HNSW graph, so a filtered walk does not get stuck. When a filter leaves very little, it compares exactly.
- **What to know.** The payload index must exist **before** you load the data. Otherwise you have to rebuild the graph to get the extra links.
- **Deletes.** A deleted point is only marked. A background job rebuilds a part of the collection once enough of it is deleted (the docs show 20% as the example value).
- **The cost.** One more server to run.

### Chroma: a quick start, and a good lesson in hiding

[Chroma](https://docs.trychroma.com/) runs inside your Python program, also with an Apache 2.0 licence. You can hand it plain text:

```python
import chromadb
box = chromadb.PersistentClient(path="shop_db").get_or_create_collection("help")
box.add(ids=["a", "b"], documents=["Items can be returned within 30 days.", "Delivery takes three days."],
        metadatas=[{"team": 7}, {"team": 2}])
box.query(query_texts=["How long can I wait?"], n_results=1, where={"team": 7})
```

Where is the embedding model? You did not name one, so Chroma picked `all-MiniLM-L6-v2` and downloads it for you. Its distance is `l2` unless you set another. For vectors of length 1 this gives the same order as cosine. For others it may not.

The model was made for English. If your documents are in Arabic, nothing warns you. Chroma is pleasant for a prototype, and it shows the point of this lesson: **a default is a decision. Find out who made it.**

### How to choose

| Your situation | Start with |
|---|---|
| Fits in memory, few changes | NumPy or SQLite |
| You already run Postgres | pgvector |
| Heavy filtering, and a team that can run a server | Qdrant |
| A prototype this afternoon | Chroma, with a model you name |

Do not choose from a speed chart made by a seller. Run your own questions, with your own filters.

## 3. Late interaction: keep every token

So far, one vector had to stand for everything a passage says. A cross-encoder reads both texts together, but nothing can be prepared in advance. [ColBERT](https://arxiv.org/abs/2004.12832) (2020) sits between the two:

| | Prepared in advance | How question and passage meet |
|---|---|---|
| Bi-encoder | one vector per passage | one dot product |
| **Late interaction** | **one vector per token** | **each question token looks for its best match** |
| Cross-encoder | nothing | a full model run for every pair |

![A bi-encoder, late interaction and a cross-encoder side by side, from question and passage up to the score](../images/three-ways-to-meet.svg)

The indigo squares can be made before anyone asks; the cross-encoder has none.

### MaxSim

For each token in the question, find the most similar token in the passage. Add up those best scores:

$$
S(q, d) = \sum_{i=1}^{N} \max_{j=1}^{M} \; q_i \cdot d_j
$$

Here $q_i$ is the vector of question token $i$, and $d_j$ is the vector of passage token $j$. All have length 1, so each dot product is a cosine.

**By hand.** Take vectors of three numbers. Read them as "battery", "warranty" and "something else". The question is "battery warranty":

$$
q_1 = (1, 0, 0) \qquad q_2 = (0, 1, 0)
$$

Passage A names both things exactly, and has two tokens about something else. Passage B has two tokens that are each a bit of both:

- A: $(1,0,0)$, $(0,1,0)$, $(0,0,1)$, $(0,0,1)$
- B: $(0.8, 0.6, 0)$, $(0.6, 0.8, 0)$

| | Best match for $q_1$ | Best match for $q_2$ | MaxSim |
|---|---|---|---|
| A | 1.0 | 1.0 | **2.0** |
| B | 0.8 | 0.8 | 1.6 |

A wins. Its two extra tokens cost it nothing, because no question token picked them.

Now squeeze each text into one vector by taking the average. The question becomes $(0.5, 0.5, 0)$. A becomes $(0.25, 0.25, 0.5)$, and B becomes $(0.7, 0.7, 0)$.

- Question and B point the same way, so their cosine is **1.0**.
- Question and A: the dot product is $0.25$. The lengths are $\sqrt{0.5} = 0.707$ and $\sqrt{0.375} = 0.612$. The cosine is $0.25 / 0.433 = $ **0.58**.

Now B wins. The average mixed A's exact matches with its other content. This is a toy, and a trained model loses less than a plain average. But the more a passage says, the more one vector has to leave out.

### The code

```python
def maxsim(question, passage):
    return float((question @ passage.T).max(axis=1).sum())
```

`question @ passage.T` is a table with one row per question token and one column per passage token. Take the largest value in each row and add them.

**A weakness you can see in the formula.** Add a token to a passage, and each maximum stays the same or rises. So a longer passage has more chances to match, and MaxSim has no length correction like the one in BM25. Compare passages of similar length.

### What it costs to store

Take one million passages with 150 token vectors each (an example). ColBERT uses 128 numbers per token, and its authors stored them at 2 bytes each:

| Method | Sum for one passage | One million passages |
|---|---|---|
| One vector of 384 numbers | $384 \times 4 = 1{,}536$ bytes | 1.5 GB |
| Token vectors | $150 \times 128 \times 2 = 38{,}400$ bytes | 38.4 GB |
| Token vectors, compressed to 36 bytes | $150 \times 36 = 5{,}400$ bytes | 5.4 GB |

That is 25 times more storage, or 3.5 times with compression. The 36 bytes come from [ColBERTv2](https://arxiv.org/abs/2112.01488) (2021). It stores the nearest of many typical vectors, plus a rough note of the difference.

### When is it worth it?

You do not need a special index to try it. Use it as a **reranker**: take a shortlist of 100 from cheap search, and compute MaxSim for those. With 32 question tokens and 150 passage tokens, that is $100 \times 32 \times 150 = 480{,}000$ short dot products. The model runs only once, on the question.

Try it when questions hold several exact conditions, or when a cross-encoder is too slow. Skip it when hybrid search with a cross-encoder already meets your time limit. The same trick works on pictures of pages, see lesson [7-NEW-3](NEW-3-searching-pages-as-pictures.md).

[PyLate](https://github.com/lightonai/pylate) (MIT licence) loads and trains such models. Qdrant can store several vectors per point and compare them with `max_sim`.

## 4. Frameworks: the same pipeline, three times

First, ours, with parts you already have:

```python
pieces = chunk(text, size=200)
found = [pieces[i] for i, _ in store.search(embed(question), k=5)]
prompt = build_prompt(question, found)
```

### LangChain

[LangChain](https://docs.langchain.com/oss/python/langchain/rag) gives you parts, and you connect them:

```python
pieces = RecursiveCharacterTextSplitter().split_documents([Document(page_content=text)])
store = InMemoryVectorStore(HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"))
store.add_documents(pieces)
found = store.similarity_search(question)

prompt = ChatPromptTemplate.from_template(
    "Answer using only the passages below.\n\n{passages}\n\nQuestion: {question}")
message = prompt.invoke({"passages": "\n\n".join(d.page_content for d in found), "question": question})
```

You write the prompt yourself here. The chunk size and the number of results are still hidden.

Be careful with newer tutorials. LangChain's RAG page now builds an *agent*, where the model decides when to search. That is a different system, and course 8 covers it.

### LlamaIndex

[LlamaIndex](https://docs.llamaindex.ai/en/stable/) does more for you:

```python
index = VectorStoreIndex.from_documents([Document(text=text)], embed_model=embed_model)
answer = index.as_query_engine(llm=llm).query(question)
```

This does every step, up to calling the model. If you leave out `embed_model`, it uses OpenAI's embedding service, so your documents leave your machine.

### What they chose for you

These values come from the source code of LangChain and LlamaIndex:

| Setting | LangChain | LlamaIndex | Our labs |
|---|---|---|---|
| Chunk size | 4,000 **characters** | 1,024 **tokens** | 200 tokens |
| Overlap | 200 characters | 200 tokens | 0 |
| Results sent | 4 | 2 | 5 |
| Prompt | you write it | written for you | `build_prompt` |

Look at the units. Then combine two defaults that each look sensible. LlamaIndex cuts chunks of up to 1,024 tokens. The [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) of `all-MiniLM-L6-v2` says that text longer than 256 word pieces is cut off. The two libraries count tokens in slightly different ways, but roughly:

$$
\frac{256}{1024} = 25\%
$$

**For a full chunk, about three quarters of the text never reaches the embedding.** It is stored, but search cannot find it. The mistake is in the gap between two reasonable tools.

### Print the real prompt

A template is not enough, because the passages are missing. There are two better ways.

**1. Put a fake model at the end.** LlamaIndex has a mock model that keeps the last messages it was given. Our `llamaindex_prompt` uses it, and calls no real model. In LangChain, print the filled prompt: `message.to_string()`.

**2. Log the request where it leaves your program.** This works with every framework, and shows everything. Remove private data before you store it.

What do you find? For chat models, LlamaIndex adds a system message with rules. The first one says:

> Never directly reference the given context in your answer.

In [lesson 7.9](../beginner/09-answers-you-can-check.md) we asked for the opposite: a passage number after every answer, so that the user can check it. If you add "cite your sources" to your question, the model has two orders that disagree, and you see only one. The default also gives no exact sentence for a refusal, so `refused` from 7.9 has nothing fixed to look for. And if the passages do not fit into one prompt, the default mode ("compact") calls the model again to refine the answer.

> Run it yourself: `python code/rag_tools_lab.py --parts prompts` (downloads a small embedding model, calls no language model)

### When to use one, and when not

**Use one** when you need many connectors (Notion, Slack, SharePoint), when you will throw the code away, or when your team can read its source.

**Write it yourself** when the pipeline is the three steps above, when you must explain every word that is sent, or when fighting a default costs more than writing the function.

A good middle way is to take *parts*, such as a file reader, and keep the prompt and the main loop in your own code. Name every setting, even when you agree with the default, so that an upgrade cannot change it silently.

## 5. The lab: a fair comparison of two stores

To swap tools without touching the rest, we write one small interface:

```python
add(ids, vectors, payloads)     # an id that exists is replaced
search(vector, k, where)        # [(id, cosine), ...], best first
delete(ids)                     # an unknown id is ignored
```

`NumpyStore` filters first, then compares exactly, so its answers are the reference. `QdrantStore` is a thin adapter: each method makes one kind of Qdrant call.

### First, one contract for both

`contract(store)` is a list of small facts that must hold for any store: a filter returns two results if two exist, a replaced id loses its old payload, a deleted id is gone, and a score is a cosine even if the vector was not length 1.

> Run it yourself: `python code/rag_tools_lab.py --parts toy`

This needs only NumPy, and also checks the hand sums of section 3. With `qdrant-client` installed, it tests that adapter too.

### Then, the same questions

> Run it yourself: `python code/rag_tools_lab.py path/to/cranfield-trec-dataset --parts stores`

**The trap.** Without a server address, the Qdrant client runs a small copy inside Python, meant for tests and demos. It compares exactly, without an index. So that run checks your *adapter*, not Qdrant's speed or recall. For those, start a server:

```bash
docker run -p 6333:6333 qdrant/qdrant:latest
python code/rag_tools_lab.py path/to/cranfield-trec-dataset --parts stores --url http://localhost:6333
```

There is a second trap. Qdrant builds the graph only when there is enough data, and the default limit is 10,000 KB or more. Our 1,400 papers need $1{,}400 \times 384 \times 4 / 1024 = 2{,}100$ KB. With default settings we would test exact search and praise the index for it. So the script lowers the limits, waits, and prints how many vectors are in the index. **Read that line first.**

- **Data:** the 1,400 papers and 225 questions of Cranfield, embedded once. Both stores get the same vectors.
- **Filters:** none, one that keeps half the papers, and one that keeps 2%. The tags are random.
- **Scores:** recall@10 against exact search, the number of questions with too few results, nDCG@10 with a bootstrap range, and the time for each question.
- **The gate:** `gate` from lesson 7.15 with `max_drop=0.01`.

How to read it:

- **Recall is 1 and nDCG does not move.** Now choose on time, cost and work, not on quality.
- **Recall is below 1, and nDCG hardly moves.** The missed papers were mostly not relevant.
- **Recall is fine without a filter and poor with the 2% filter.** This is the filter problem of lesson 7.12. Check that the payload index was made before the data.
- **NumPy is faster.** That is possible at this size, because a server call has to cross the network. Do not expect the same at a larger size.

### One vector against MaxSim

> Run it yourself: `python code/rag_tools_lab.py path/to/cranfield-trec-dataset --parts late`

BM25 makes one shortlist of 50 papers per question. MiniLM sorts it with one vector, and ColBERTv2 sorts it with `maxsim`. If the range of the difference includes zero, you have not shown that the extra storage buys anything here. If it is above zero, remember that two *different models* were compared, not only two ways to score.

## 6. Where it breaks

**1. A chunk size nobody chose.** A team keeps the default, and search misses facts at the end of long sections. A reranker does not help, because those facts were never in a vector. *Defence:* write down size, overlap, unit and number of results. Count the chunks that are longer than the embedder's limit.

**2. A new embedding model with old vectors.** You upgrade the model and embed only the new documents. Take two texts and two models, in two dimensions:

| | "returns" | "shipping" |
|---|---|---|
| Old model | $(1, 0)$ | $(0, 1)$ |
| New model | $(0, 1)$ | $(1, 0)$ |

Each model is fine alone. Now the question "returns" arrives as $(0, 1)$ from the new model. Among the old vectors, its best match is "shipping", with a cosine of 1.0. The search is confident and wrong.

If the vectors had different lengths, the database would refuse. But `all-MiniLM-L6-v2` and [`bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) both give 384 numbers. No error appears. *Defence:* put the model and the chunk size in the collection's name, as `collection_name` does. Build the new collection next to the old one, test it, then switch. Qdrant has *aliases* for this: a second name that you can move from one collection to another in one step.

**3. An upgrade that changes the prompt.** You update a framework to fix a bug, and one sentence in its default prompt changes too. Your code is the same, and the answers are not. *Defence:* pin exact versions. Save the full prompt for one fixed question in a file, and let a test compare it on every upgrade.
If they differ, read the change, then run the gate from lesson 7.15. Databases do this too: pgvector 1.0 changed how HNSW and IVF searches behave by default.

## Exercises

**1. By hand.** You have 300,000 chunks and a model with 1,024 numbers. How much memory do the vectors need at 4 bytes per number? And at 2? (Answer: $300{,}000 \times 4{,}096 = 1.23$ GB, and half of that, 0.61 GB.)

**2. By hand.** The question tokens are $(1, 0)$ and $(0, 1)$. Passage C has the tokens $(0.6, 0.8)$ and $(1, 0)$. Passage D has only $(0, 1)$. Compute both MaxSim scores. Then add the token $(1, 0)$ to D. (Answer: C scores $1 + 0.8 = 1.8$ and D scores $0 + 1 = 1$. With the extra token, D scores 2 and wins.)

**3. Harder.** Write `SqliteStore` with the same three methods, and make it pass `contract`. (Hint: use `INSERT OR REPLACE`, scale the vectors to length 1 when you add them, and return an empty list when no row matches.)

## Check yourself

<details>
<summary>Your recall test says that a new database matches exact search perfectly. What do you check before you believe it?</summary>

That an index was used at all. A local test mode, or a collection below the size limit, compares exactly. Then recall is 1 by design.
</details>

<details>
<summary>Why can MaxSim prepare its work in advance, when a cross-encoder cannot?</summary>

In late interaction, the passage goes through the model without the question. Its token vectors can be stored. A cross-encoder reads both texts together, so it must run again for each pair.
</details>

## Summary

- Work out the size first. Tens of thousands of chunks fit in memory.
- Choose pgvector to keep vectors beside your data, Qdrant for filtered search as a service, and Chroma for a quick start.
- MaxSim adds up the best match for each question token. It keeps detail that one vector loses, and pays for it in storage.
- Find each default: chunk size and unit, overlap, number of results, embedding model, prompt.
- Print and save the prompt that is really sent. Compare it at every upgrade.
- Test tools behind one small interface, on the same questions, with your filters on.

**Next: [7.17 Project 2: Document Assistant](17-project-document-assistant.md).** In the project you put search, citations and the gate together in one system, on a library that is too large to read.

## Further reading

- Khattab and Zaharia, [*ColBERT*](https://arxiv.org/abs/2004.12832) (2020). Late interaction and MaxSim.
- Santhanam et al., [*ColBERTv2*](https://arxiv.org/abs/2112.01488) (2021). How to make the token vectors small.
- Qdrant, [*Indexing*](https://qdrant.tech/documentation/concepts/indexing/). Why a graph needs extra links when you filter.
