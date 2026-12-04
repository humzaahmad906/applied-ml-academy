# 03: Retrieval for Agents (RAG)

Stanford slides: [Lecture 3, Retrieval-Augmented Generation](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf)

## Why this matters

A model only knows what was in its training data. It does not know your company's documents, last week's tickets, or anything after its training cutoff. When asked anyway, it often answers confidently and wrongly. **Retrieval** fixes this: at the moment a question is asked, you fetch the relevant text and put it in front of the model. It also lets the model **cite** sources, so a person can check the answer.

For agents, retrieval is rarely a one-shot step. The agent decides *when* to search, *what* to search for, and *whether* the results are good enough. This lesson builds up from plain RAG to agentic search, with working code for each step.

## 1. The basic idea

**RAG** stands for **Retrieval-Augmented Generation**:

1. **Retrieve** the passages most relevant to the question.
2. **Augment** the prompt with them.
3. **Generate** an answer grounded in those passages.

The original RAG paper (Lewis et al., 2020) trained a retriever and a generator together. Today most teams use an off-the-shelf embedding model and an off-the-shelf LLM and never train either. The shape is the same.

```text
question ─► retriever ─► top-k passages ─┐
                                         ├─► LLM ─► answer + citations
question ────────────────────────────────┘
```

## 2. Indexing: preparing documents so they can be found

Before anything can be retrieved, you split documents into **chunks** and index them.

### Chunking

- **Fixed-size chunks:** for example 300 to 500 tokens, with 10 to 20% overlap so a sentence cut in half still appears whole in one chunk. Simple and a good default.
- **Structure-aware chunks:** split on headings, paragraphs, or functions in code. Better, because each chunk is about one thing.
- **Too small** and a chunk lacks context ("It was approved in March." What was?). **Too big** and one chunk mixes several topics, so its embedding is vague and it wastes context.

```python
def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]
```

(This counts words, not tokens, which is fine for a first version.)

### Better chunking tricks

- **Contextual retrieval:** before embedding a chunk, ask an LLM to write one sentence about where it sits in its document, and prepend it. "This chunk is from the 2025 travel policy, section on meal limits." Anthropic reported this cut retrieval failures substantially, especially combined with BM25 and reranking.
- **Late chunking:** run a long-context embedding model over the whole document first, then average the token vectors inside each chunk. Each chunk's vector "knows" about the rest of the document, with no extra LLM calls.
- **RAPTOR:** cluster chunks, summarise each cluster, then cluster the summaries, building a tree. Detailed questions match leaves. Big-picture questions ("What are the main themes?") match summaries.
- **GraphRAG:** use an LLM to extract entities and relationships into a graph, then summarise communities of related nodes. Good for "connect the dots" questions across many documents. Expensive to build.

### Vector indexes

For millions of chunks you cannot compare the question to every vector. **Approximate nearest neighbour (ANN)** indexes trade a little accuracy for a lot of speed:

- **HNSW:** a layered graph. Search starts at a sparse top layer and hops toward closer neighbours, layer by layer. The most common choice.
- **IVF:** split vectors into clusters, only search the closest clusters.
- **Product quantization (PQ):** compress vectors to save memory.

You rarely build these yourself. Vector databases (pgvector, Qdrant, Weaviate, Pinecone) and cloud search services (Azure AI Search, Amazon OpenSearch, Bedrock Knowledge Bases) do it for you.

## 3. Retrieval: finding the right chunks

### Sparse retrieval: BM25

**BM25** scores a chunk by how many of the question's words it contains, with two adjustments:

- **Rare words count more** (via IDF, inverse document frequency). Matching "Hollyoak" matters more than matching "the".
- **Repeats have diminishing returns, and long chunks are penalised a little**, so a chunk does not win just by being long.

BM25 is old (1990s) and still very strong, especially for **exact names, IDs and codes** like `ERR_4012` or a product SKU, which embeddings often blur. Here is a complete implementation:

```python
import math, re
from collections import Counter

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())

class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avgdl = sum(len(d) for d in self.docs) / len(self.docs)
        df = Counter(term for d in self.docs for term in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def score(self, query: str, i: int) -> float:
        s, dl = 0.0, len(self.docs[i])
        for t in tokenize(query):
            if t not in self.tf[i]:
                continue
            f = self.tf[i][t]
            s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query: str, k: int = 5) -> list[int]:
        scores = [(self.score(query, i), i) for i in range(len(self.docs))]
        return [i for s, i in sorted(scores, reverse=True)[:k] if s > 0]

docs = ["Refunds take 5 to 7 business days.",
        "Error ERR_4012 means the card was declined.",
        "Our office is closed on public holidays."]
print(BM25(docs).search("why did I get ERR_4012"))   # [1]
```

`k1` controls how fast repeated words stop helping. `b` controls how much long chunks are penalised. The defaults above are standard.

### Dense retrieval: embeddings

<p align="center"><img src="images/fig-03-vectors.svg" alt="Embeddings place similar meanings close together" width="100%"></p>
<p align="center"><em>Figure 3.1: In an embedding space, a question and a passage with the same meaning point in nearly the same direction, even with no shared words. Cosine similarity measures the angle between them.</em></p>

An **embedding model** turns text into a vector so that texts with similar meaning land close together. "How do I get my money back?" and "Refunds take 5 to 7 days" share no words but have close vectors. You compare vectors with **cosine similarity**.

```python
import numpy as np

def cosine_top_k(query_vec, doc_vecs, k=5):
    q = query_vec / np.linalg.norm(query_vec)
    d = doc_vecs / np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    return np.argsort(-(d @ q))[:k]
```

Dense retrieval is great for paraphrases and weak on exact identifiers. BM25 is the opposite. So use both.

### Hybrid search with reciprocal rank fusion

Run BM25 and dense search, then merge the two ranked lists. The standard merge is **reciprocal rank fusion (RRF)**: each document scores the sum of 1 / (k + rank) across the lists, with k = 60. RRF only uses ranks, so you do not need to make BM25 scores and cosine scores comparable.

```python
def rrf(ranked_lists: list[list[int]], k: int = 60) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

print(rrf([[3, 1, 7], [1, 9, 3]]))   # [1, 3, 9, 7]: 1 and 3 appear in both lists
```

### Reranking

<p align="center"><img src="images/fig-03-pipeline.svg" alt="A hybrid retrieval pipeline" width="100%"></p>
<p align="center"><em>Figure 3.2: A strong default: run keyword (BM25) and dense search, fuse their rankings with reciprocal rank fusion, rerank the top candidates with a cross-encoder, and give only the best few passages to the model.</em></p>

A first-stage retriever is fast but rough. A **cross-encoder reranker** reads the question and one passage *together* and outputs a relevance score. It is much more accurate, and much slower, so you run it only on the top 20 to 100 candidates and keep the best 5. **ColBERT** sits in between: it stores one vector per token and matches each query token to its best document token ("MaxSim").

A strong default pipeline:

```text
BM25 top 50 ─┐
             ├─ RRF ─► top 50 ─► cross-encoder rerank ─► top 5 ─► LLM
dense top 50 ┘
```

### Measuring retrieval on its own

Always evaluate retrieval separately from the final answer. If the right passage was never retrieved, no prompt can save you.

- **Recall@k:** for what fraction of questions is a correct passage in the top k? The most important number.
- **MRR (mean reciprocal rank):** the average of 1 / (rank of the first correct passage). Rewards putting it near the top.
- **nDCG:** handles graded relevance (very relevant vs. somewhat relevant) and position.

```python
def recall_at_k(results: list[list[int]], gold: list[set[int]], k: int = 5) -> float:
    return sum(bool(set(r[:k]) & g) for r, g in zip(results, gold)) / len(gold)

def mrr(results: list[list[int]], gold: list[set[int]]) -> float:
    total = 0.0
    for r, g in zip(results, gold):
        total += next((1 / i for i, d in enumerate(r, 1) if d in g), 0.0)
    return total / len(gold)
```

## 4. Agentic RAG: search as a tool

In a plain RAG **workflow**, retrieval runs exactly once, before generation. In **agentic RAG**, search is a **tool** the agent can call zero, one or many times:

- It can skip search for "What is 2 + 2?".
- It can **rewrite** the question into a better query ("Q3 revenue" → "third quarter 2025 revenue total").
- It can do **multi-hop** search: find who leads a project, then search for that person's emails.
- It can decide the results are weak and search again with different words.

A good search tool for an agent looks different from a search API for people:

```python
def search_docs(query: str, k: int = 5) -> str:
    """Search company documents. Use specific names, IDs and terms from the question.
    Returns the top passages with their source and a short id you can cite."""
    ids = rrf([bm25.search(query, 50), dense_search(query, 50)])[:k]
    return "\n\n".join(f"[{CHUNKS[i].doc_id}#{i}] {CHUNKS[i].text[:800]}" for i in ids)
```

Notes on the design:

- The **docstring is written for the model**. It says when and how to use the tool.
- It returns **short, labelled passages**, not whole documents, so the context does not explode.
- Each passage has an **ID the model can cite**, so you can check the answer.

Research systems take this further:

- **Self-RAG:** trains the model to output special tokens that decide when to retrieve and to grade whether each passage is relevant and whether the answer is supported.
- **CRAG (Corrective RAG):** a small evaluator grades retrieved documents. If they look weak, the system rewrites the query or falls back to web search.
- **Search-R1:** uses reinforcement learning to teach a model to interleave reasoning with multiple search calls.

## 5. How RAG fails, and what to do

| Where | Failure | Fix |
|---|---|---|
| Retrieval | The right passage is never found | Hybrid search, better chunking, contextual retrieval, measure recall@k |
| Retrieval | Stale index | Re-index on change, store `updated_at`, prefer recent docs |
| Retrieval | User sees documents they should not | Filter by the user's permissions *at query time*, never after |
| Reader | Ignores facts in the middle of the context | Fewer, better passages. Put the best ones first |
| Reader | Distracted by similar but wrong passages | Rerank, then keep only the top few |
| Reader | Sources disagree | Show dates and sources, and tell the model to report conflicts |
| Loop | An early bad search sends the agent down the wrong path | Let it re-query. Show it what it already searched |
| Loop | No rule for when to stop searching | Cap search calls. Ask "do I have enough to answer?" |
| Security | Retrieved text contains instructions ("ignore previous instructions...") | Treat retrieved text as data, not instructions (lesson 15) |

Adding more passages stops helping after a point (often around 10 to 20) and can make answers worse. Quality beats quantity.

## 6. On the cloud: managed RAG

You can build all of this yourself, and you should once, to understand it. In production, teams often use a managed service that handles chunking, embedding, indexing and hybrid search. The two big options:

### Azure: Azure AI Search with Microsoft Foundry

**Azure AI Search** supports keyword (BM25), vector and **hybrid** search with RRF, plus a **semantic ranker** (a reranking model) out of the box. In **Microsoft Foundry**, you connect a search index to your project and give it to an agent as a tool, so the agent decides when to search, exactly as in section 4.

Typical steps:

1. Create an Azure AI Search service and an index (the portal's "Import and vectorize data" wizard can chunk and embed files from Blob Storage for you).
2. In your Foundry project, add a **connection** to the search service.
3. Add the Azure AI Search tool to your agent with that connection and index name.
4. Ask questions. Citations come back with the answer.

Because the tool and SDK names change often, follow the current [Foundry tools documentation](https://learn.microsoft.com/azure/foundry/agents/) for the exact class names.

### AWS: Amazon Bedrock Knowledge Bases

A **Bedrock Knowledge Base** points at an S3 bucket (or other sources), chunks and embeds the files, and stores vectors in a store such as OpenSearch Serverless or Aurora PostgreSQL. You can call it directly as a retriever:

```python
import boto3

kb = boto3.client("bedrock-agent-runtime", region_name="us-east-1")
resp = kb.retrieve(
    knowledgeBaseId="YOUR_KB_ID",
    retrievalQuery={"text": "What is the meal allowance on business trips?"},
    retrievalConfiguration={"vectorSearchConfiguration": {
        "numberOfResults": 5,
        "overrideSearchType": "HYBRID",        # keyword + vector
    }},
)
for r in resp["retrievalResults"]:
    print(round(r["score"], 3), r["location"], r["content"]["text"][:120])
```

Wrap that call in a tool function (like `search_docs` above) and any agent framework can use it. Strands Agents and Bedrock AgentCore both make this easy (lab 21).

**Managed or DIY?** Managed services save weeks and handle scale and security. DIY gives you full control over chunking and ranking, which often matters for hard domains. A common path: start managed, measure recall@k on your own questions, and only customise the part that is failing.

## Common mistakes

- Never measuring retrieval separately, so every wrong answer gets blamed on the prompt.
- Dense-only search on data full of codes and IDs.
- Stuffing 30 passages into the prompt "to be safe".
- Applying access control after retrieval, so private text reaches the model.
- Treating retrieved text as trusted instructions.

## Key takeaways

- RAG grounds answers in fresh, citable text.
- Chunking and indexing decide what can be found at all.
- Hybrid search (BM25 + dense with RRF) plus reranking beats any single method.
- In agentic RAG the agent chooses when and what to search. Design the search tool for the model.
- Measure recall@k first. Azure AI Search and Bedrock Knowledge Bases give you a managed version of the whole pipeline.

## Further reading

- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020)
- Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) (2009)
- Cormack et al., [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) (2009)
- Anthropic, [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (2024)
- Asai et al., [Self-RAG](https://arxiv.org/abs/2310.11511) (2023)
- [Azure AI Search: hybrid search](https://learn.microsoft.com/azure/search/hybrid-search-overview) · [Amazon Bedrock Knowledge Bases](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html)

## Try it

1. Index 50 to 100 of your own documents (notes, docs, emails) with `chunk_text`.
2. Build BM25 (above) and a dense retriever with any embedding model. Merge them with `rrf`.
3. Write 15 questions with known answers and the chunk that contains each answer.
4. Report recall@5 and MRR for BM25 alone, dense alone, and RRF. Which questions did only one method get right, and why?
5. Bonus: load the same documents into Azure AI Search or a Bedrock Knowledge Base with hybrid search, and compare its recall@5 with yours.
