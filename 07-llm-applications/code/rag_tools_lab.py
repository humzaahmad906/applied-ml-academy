"""Not run yet: no experiment in this file has been run, so lesson 7.16 states no results from it.

One small interface for vector stores, MaxSim from scratch, and a look at the prompts that frameworks write.

python code/rag_tools_lab.py --parts toy                                    # numpy only: the hand sums and the contract test
python code/rag_tools_lab.py path/to/cranfield-trec-dataset --parts stores  # NumPy against Qdrant (add --url for a server)
python code/rag_tools_lab.py path/to/cranfield-trec-dataset --parts late    # one vector per paper against MaxSim
python code/rag_tools_lab.py --parts prompts                                # print what LangChain and LlamaIndex send

uv pip install numpy sentence-transformers qdrant-client                  # stores
uv pip install pylate                                                     # late, best in its own environment
uv pip install langchain-core langchain-text-splitters langchain-huggingface llama-index-core \
    llama-index-embeddings-huggingface                                 # prompts, best in its own environment
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
LATE_MODEL = "colbert-ir/colbertv2.0"
SHORTLIST = 50


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# ---------- 1. Late interaction ----------
def maxsim(question, passage):
    """Both are (tokens, numbers) with rows of length 1. Best match for each question token, then the sum."""
    return float((question @ passage.T).max(axis=1).sum())


def rank_by_maxsim(question, passages):
    """Positions in passages, best first."""
    scores = np.array([maxsim(question, p) for p in passages])
    return np.argsort(-scores, kind="stable").tolist()


def storage_gb(passages, vectors_each, bytes_per_vector):
    return passages * vectors_each * bytes_per_vector / 1e9


# ---------- 2. One interface, two stores ----------
# add(ids, vectors, payloads)   an id that exists is replaced
# search(vector, k, where)      [(id, cosine), ...], best first; where is {"field": value} and every field must match
# delete(ids)                   an id that does not exist is ignored
class NumpyStore:
    def __init__(self):
        self.rows, self.ids, self.X = {}, [], None

    def add(self, ids, vectors, payloads):
        for i, v, p in zip(ids, unit(vectors), payloads, strict=True):
            self.rows[int(i)] = (v, dict(p))
        self.X = None                                       # the matrix is out of date now

    def delete(self, ids):
        for i in ids:
            self.rows.pop(int(i), None)
        self.X = None

    def search(self, vector, k=10, where=None):
        if not self.rows:
            return []
        if self.X is None:
            self.ids = list(self.rows)
            self.X = np.stack([v for v, _ in self.rows.values()])
        allowed = np.array([all(f in p and p[f] == value for f, value in (where or {}).items())
                            for _, p in self.rows.values()])
        kept = np.flatnonzero(allowed)                      # filter first, so k results survive if k exist
        scores = self.X[kept] @ unit(vector)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.ids[kept[j]], float(scores[j])) for j in order]


class QdrantStore:
    """The same three methods on Qdrant. Without a url it runs inside Python, which is exact and has no index."""

    def __init__(self, size, name="lab", url=None, filter_fields=()):
        from qdrant_client import QdrantClient, models
        self.models, self.name = models, name
        self.client = QdrantClient(url=url) if url else QdrantClient(":memory:")
        if self.client.collection_exists(name):
            raise ValueError(f"collection {name!r} already exists; pick another --collection, or delete it yourself")
        self.client.create_collection(
            name, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE),
            # Low limits, only so that a small lab collection gets an HNSW index at all.
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, full_scan_threshold=10),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=100, default_segment_number=1))
        if url:
            for field in filter_fields:                     # before the data, so the graph gets its extra links
                self.client.create_payload_index(name, field, field_schema=models.PayloadSchemaType.INTEGER)

    def add(self, ids, vectors, payloads):
        points = [self.models.PointStruct(id=int(i), vector=np.asarray(v, float).tolist(), payload=dict(p))
                  for i, v, p in zip(ids, vectors, payloads, strict=True)]
        for start in range(0, len(points), 256):
            self.client.upsert(self.name, points[start:start + 256], wait=True)

    def delete(self, ids):
        self.client.delete(self.name, points_selector=self.models.PointIdsList(points=[int(i) for i in ids]), wait=True)

    def search(self, vector, k=10, where=None):
        m = self.models
        rules = [m.FieldCondition(key=f, match=m.MatchValue(value=v)) for f, v in (where or {}).items()]
        hits = self.client.query_points(self.name, query=np.asarray(vector, float).tolist(), limit=k,
                                        query_filter=m.Filter(must=rules) if rules else None, with_payload=False)
        return [(int(p.id), float(p.score)) for p in hits.points]

    def wait_for_index(self, seconds=120):
        """The server builds its index in the background. Returns how many vectors are in it."""
        end = time.time() + seconds
        while time.time() < end:
            info = self.client.get_collection(self.name)
            if info.status == self.models.CollectionStatus.GREEN and info.indexed_vectors_count:
                return info.indexed_vectors_count
            time.sleep(1)
        raise TimeoutError("the index was not ready in time, so this would not test the index")


def contract(store):
    """What every store must do. Start with an empty store that takes vectors of 2 numbers."""
    store.add([1, 2, 3], [[1, 0], [0.8, 0.6], [0, 1]], [{"team": 1}, {"team": 2}, {"team": 2}])
    assert [i for i, _ in store.search([1, 0], 3)] == [1, 2, 3]
    assert abs(store.search([1, 0], 3)[1][1] - 0.8) < 1e-5            # the score is a cosine
    assert [i for i, _ in store.search([1, 0], 2, {"team": 2})] == [2, 3]   # two allowed, two returned
    assert store.search([1, 0], 2, {"team": 9}) == []
    store.add([1], [[0, 5]], [{"team": 2}])                           # replace, and a vector that is not length 1
    assert [i for i, _ in store.search([1, 0], 3)][0] == 2
    assert store.search([1, 0], 3, {"team": 1}) == []                 # the old payload is gone too
    store.delete([2, 77])
    assert 2 not in [i for i, _ in store.search([1, 0], 3)]


def collection_name(base, model, chunk_size, version):
    """A changed model or chunk size gives a new name, so old and new vectors cannot mix."""
    return re.sub(r"[^a-zA-Z0-9]+", "-", f"{base} {model} {chunk_size} v{version}").strip("-").lower()


# ---------- 3. Compare the stores with the tests of lesson 7.15 ----------
def embedder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDER)
    return lambda texts: model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def compare_stores(data, url, collection):
    from bm25_lab import bootstrap_diff, load, ndcg_at_k
    from hybrid_lab import show_time, timed
    from rag_eval_lab import gate
    docs, queries, relevant = load(data)
    encode, ids = embedder(), list(docs)
    X, Q = encode(list(docs.values())), encode(list(queries.values()))
    groups = np.random.default_rng(0).permutation(len(ids))
    payloads = [{"half": int(g % 2), "group": int(g % 50)} for g in groups]      # made-up tags: keep 50% or 2%
    stores = {"numpy": NumpyStore(),
              "qdrant": QdrantStore(X.shape[1], collection, url, filter_fields=("half", "group"))}
    for store in stores.values():
        store.add(ids, X, payloads)
    if url:
        print(f"{stores['qdrant'].wait_for_index()} of {len(ids)} vectors are in the Qdrant index")
    else:
        print("Qdrant runs inside Python: exact search, no index. This checks the adapter, not the database.")
    for where in (None, {"half": 0}, {"group": 0}):
        print(f"\nfilter: {where}")
        ranked = {}
        for name, store in stores.items():
            hits, ms = timed(lambda q: store.search(q, 10, where), list(Q))
            ranked[name] = [[i for i, _ in h] for h in hits]
            show_time(name, ms)
        exact, other = ranked["numpy"], ranked["qdrant"]
        same = [len(set(a) & set(b)) / len(a) for a, b in zip(exact, other)]
        print(f"   recall@10 against exact search {np.mean(same):.3f}, "
              f"questions with too few results {sum(len(b) < len(a) for a, b in zip(exact, other))}")
        if where is None:                                   # the relevance labels ignore our made-up tags
            old, new = (np.array([ndcg_at_k(r, relevant[q]) for q, r in zip(queries, ranked[n])]) for n in stores)
            diff, lo, hi = bootstrap_diff(old, new)
            print(f"   nDCG@10 {old.mean():.3f} to {new.mean():.3f}, difference {diff:+.3f} ({lo:+.3f} to {hi:+.3f}), "
                  f"gate with max_drop 0.01: {'ship' if gate(old, new, max_drop=0.01) else 'BLOCK'}")


def compare_late(data):
    """Both methods sort the same BM25 shortlist, so only the scoring differs."""
    from bm25_lab import BM25, bootstrap_diff, load, ndcg_at_k
    from pylate import models
    docs, queries, relevant = load(data)
    bm25, encode = BM25(docs), embedder()
    shortlists = [[d for d, _ in bm25.search(q, SHORTLIST)] for q in queries.values()]
    single_q, single_d = encode(list(queries.values())), dict(zip(docs, encode(list(docs.values()))))
    late = models.ColBERT(model_name_or_path=LATE_MODEL)
    print(f"the late model keeps at most {late.document_length} tokens of a paper")
    late_q = late.encode(list(queries.values()), is_query=True, show_progress_bar=False)
    late_d = dict(zip(docs, late.encode(list(docs.values()), is_query=False, show_progress_bar=False)))
    print(f"{np.mean([len(v) for v in late_d.values()]):.0f} vectors per paper on average")
    scores = {"BM25": [], "one vector": [], "MaxSim": []}
    for i, (qid, short) in enumerate(zip(queries, shortlists)):
        order = np.argsort([-float(single_d[d] @ single_q[i]) for d in short], kind="stable")
        lists = {"BM25": short, "one vector": [short[j] for j in order],
                 "MaxSim": [short[j] for j in rank_by_maxsim(late_q[i], [late_d[d] for d in short])]}
        for name, ranking in lists.items():
            scores[name].append(ndcg_at_k(ranking, relevant[qid]))
    scores = {name: np.array(s) for name, s in scores.items()}
    for name, s in scores.items():
        print(f"{name:<12} nDCG@10 {s.mean():.3f}")
    diff, lo, hi = bootstrap_diff(scores["one vector"], scores["MaxSim"])
    print(f"MaxSim minus one vector: {diff:+.3f} (95% range {lo:+.3f} to {hi:+.3f})")


# ---------- 4. What do the frameworks really send? ----------
PASSAGES = ["Items can be returned within 30 days of delivery.", "Delivery takes three working days.",
            "Gift cards cannot be returned."]


def langchain_prompt(texts, question):
    from langchain_core.documents import Document
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    pieces = RecursiveCharacterTextSplitter().split_documents([Document(page_content=t) for t in texts])
    store = InMemoryVectorStore(HuggingFaceEmbeddings(model_name=EMBEDDER))
    store.add_documents(pieces)
    found = store.similarity_search(question)
    prompt = ChatPromptTemplate.from_template(
        "Answer using only the passages below.\n\n{passages}\n\nQuestion: {question}")
    return prompt.invoke({"passages": "\n\n".join(d.page_content for d in found), "question": question}).to_string()


def llamaindex_prompt(texts, question):
    from llama_index.core import Document, VectorStoreIndex
    from llama_index.core.llms.mock import MockLLMWithChatMemoryOfLastCall
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    spy = MockLLMWithChatMemoryOfLastCall(is_chat_model=True)          # keeps the messages, calls no real model
    index = VectorStoreIndex.from_documents([Document(text=t) for t in texts],
                                            embed_model=HuggingFaceEmbedding(model_name=EMBEDDER))
    index.as_query_engine(llm=spy).query(question)
    return "\n\n".join(f"{m.role.value}: {m.content}" for m in spy.last_chat_messages)


def toy():
    question = np.array([[1, 0, 0], [0, 1, 0]], dtype=float)
    a = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], dtype=float)
    b = np.array([[0.8, 0.6, 0], [0.6, 0.8, 0]])
    for name, passage in (("A", a), ("B", b)):
        print(f"{name}: MaxSim {maxsim(question, passage):.2f}, "
              f"one average vector {float(unit(question.mean(0)) @ unit(passage.mean(0))):.2f}")
    print(f"1M passages: one vector {storage_gb(1e6, 1, 384 * 4):.2f} GB, "
          f"token vectors {storage_gb(1e6, 150, 256):.1f} GB, compressed {storage_gb(1e6, 150, 36):.1f} GB")
    contract(NumpyStore())
    print("NumpyStore keeps the contract")
    try:
        import qdrant_client  # noqa: F401
    except ImportError:
        print("qdrant-client is not installed, so its adapter was not checked")
        return
    contract(QdrantStore(2))
    print("QdrantStore keeps the contract")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", type=Path)
    ap.add_argument("--parts", nargs="+", default=["toy"], choices=["toy", "stores", "late", "prompts"])
    ap.add_argument("--url", help="a Qdrant server, for example http://localhost:6333")
    ap.add_argument("--collection", help="name of the new collection")
    args = ap.parse_args()
    if {"stores", "late"} & set(args.parts) and not args.data:
        ap.error("this part needs the path to the Cranfield folder")
    if "toy" in args.parts:
        toy()
    if "stores" in args.parts:
        compare_stores(args.data, args.url, args.collection or collection_name("cranfield", EMBEDDER, "whole", 1))
    if "late" in args.parts:
        compare_late(args.data)
    if "prompts" in args.parts:
        for build in (langchain_prompt, llamaindex_prompt):
            print(f"\n===== {build.__name__} =====\n{build(PASSAGES, 'How long can I wait before I return an item?')}")


if __name__ == "__main__":
    main()
