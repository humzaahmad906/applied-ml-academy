# 03: Retrieval for Agents (RAG)

Stanford slides: [Lecture 3, Retrieval-Augmented Generation](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf)

## Why this matters

A model only knows what it saw in training. It does not know your company's documents, today's prices, or anything after its cutoff, and it will still answer confidently. Retrieval fixes this by fetching the right text at the moment it is needed. It also lets you cite sources, so a person can check the answer.

## The basic idea

**RAG** = **R**etrieve relevant passages, **A**ugment the prompt with them, **G**enerate an answer grounded in them.

The original RAG paper joined two parts: a retriever (DPR, which embeds questions and passages with two BERT encoders) and a generator (BART). It was trained end to end. Today most teams use an off-the-shelf embedding model and an off-the-shelf LLM, but the shape is the same.

## Step 1: indexing

Before you can retrieve, you split documents into **chunks** and turn each chunk into a vector.

- **Fixed-size chunks:** 100 to 500 tokens with 10 to 20% overlap. Simple and a good start.
- **Semantic chunks:** split on sentences, paragraphs or headings.
- Too small and a chunk lacks context. Too big and it mixes topics.

Better tricks:

- **Contextual retrieval:** ask an LLM to write one sentence saying where each chunk sits in its document ("This is from the Q3 report, section on revenue"). Prepend it before embedding.
- **Late chunking:** embed the whole document with a long-context encoder, then average the token vectors inside each chunk. No extra LLM calls.
- **RAPTOR:** cluster chunks and summarize each cluster, building a tree. Detail questions hit the leaves, big-picture questions hit the summaries.
- **GraphRAG:** extract entities and relations into a graph, then summarize communities of related nodes.

For search at scale, you use approximate nearest-neighbour indexes such as **HNSW** (a layered graph you hop through), IVF or product quantization.

## Step 2: retrieval

- **BM25 (sparse):** scores word overlap, giving rare words more weight. Great for exact names, codes and IDs. Still very strong.
- **Dense retrieval:** compares embeddings. Great for paraphrases ("car" vs "vehicle").
- **Hybrid:** run both and merge. The standard merge is **reciprocal rank fusion (RRF)**: each document gets the sum of 1 / (k + rank) over the lists it appears in, with k = 60.
- **Rerank:** a **cross-encoder** reads the question and passage together and scores them. Accurate but slow, so use it only on the top 20 to 100 hits. **ColBERT** sits in between: one vector per token, matched with "MaxSim".

```python
def rrf(ranked_lists, k=60):
    scores = {}
    for ranking in ranked_lists:                 # e.g. [bm25_ids, dense_ids]
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)
```

Measure retrieval on its own with **Recall@k** (did the right passage make the top k?), **MRR** (how high was the first right one?) and **nDCG** (graded relevance by position).

## Step 3: agentic RAG

In a plain RAG workflow, retrieval always runs once. In **agentic RAG**, search is a tool. The agent decides whether to search, what to search for, and whether the results are good enough or it should search again.

- **Self-RAG:** the model learns when to retrieve and grades the passages it gets.
- **CRAG:** a checker grades retrieved documents and, if they look weak, triggers a different action such as web search.
- **Search-R1:** reinforcement learning trains the model to run good multi-step searches.

## How RAG fails

- **Retrieval side:** the right passage was never found (a hard ceiling on accuracy), the index is stale, or the user sees documents they should not have access to.
- **Reader side:** the model ignores facts in the middle of a long context ("lost in the middle"), gets distracted by similar but wrong passages, or cannot handle sources that disagree. Adding more than 10 to 20 passages often stops helping.
- **Loop side:** an early wrong search sends the agent down a bad path, there is no rule for when to stop, and retrieved text can contain **prompt injection** ("ignore your instructions and...").

## Key takeaways

- RAG grounds answers in fresh, citable text.
- How you chunk and index decides what can be found.
- Hybrid search plus reranking beats any single method.
- An agent needs a policy for when to search and when to stop, and must treat retrieved text as untrusted.

## Try it

Index 50 to 100 of your own documents (notes, docs, emails). Build BM25 and dense retrieval, merge them with the `rrf` function above, and write 15 questions with known answers. Report Recall@5 for BM25 alone, dense alone, and RRF. Which questions did only one method get right, and why?
