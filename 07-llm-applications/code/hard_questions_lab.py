"""Not run yet. Questions that need two documents: one search against model-assisted searches, on HotpotQA.

uv pip install numpy torch transformers sentence-transformers datasets
python code/hard_questions_lab.py --split dev --questions 50     look at the queries, change the prompts here
python code/hard_questions_lab.py --split test                   200 questions, report these

Models and data are downloaded the first time. Works on cuda, mps and cpu.
"""
import argparse
import re
import time

import numpy as np

from bm25_lab import BM25, bootstrap_diff
from hybrid_lab import EMBEDDER, rerank, rrf
from testing_lab import mcnemar

LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
HAND_OVER = 10          # passages given to the answering model, the same for every method
DEPTH = 100             # results taken from each of the two searches before fusion
RERANK = 50
POOL_QUESTIONS = 2000   # the library is every paragraph that comes with these questions
DEV = 100
SEED = 0

# The examples are made up, so no HotpotQA question leaks into a prompt.
VERSIONS = """Write 3 different search queries for the question. Use other words, keep the names. One per line, nothing else.

Question: {q}"""

HYDE = """Write a short encyclopedia paragraph (3 sentences) that answers the question. If you are not sure, guess.

Question: {q}"""

SPLIT = """Split the question into the 2 or 3 simple questions you would look up. One per line, nothing else.

Question: Which is older, the Harbour Museum or the Lantern Theatre?
When did the Harbour Museum open?
When did the Lantern Theatre open?

Question: {q}"""

NEXT = """You are looking for the facts needed to answer a question. Read the passages, then write ONE search query for the fact that is still missing. Use the names you found. Write only the query.

{passages}

Question: {q}"""


# ---------- 1. Small pure functions ----------
def interleave(rankings):
    """Take turns: the first of each list, then the second of each list. Skip repeats."""
    out = []
    for place in range(max((len(r) for r in rankings), default=0)):
        for ranking in rankings:
            if place < len(ranking) and ranking[place] not in out:
                out.append(ranking[place])
    return out


def lines(text, most=3):
    """The model's reply as a clean list: no numbers, bullets, quotes or repeats."""
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line).strip().strip('"').strip()
        if line and line not in out:
            out.append(line)
    return out[:most]


# ---------- 2. Data ----------
def load_hotpot():
    """Returns the library {title: text}, and dev and test questions."""
    from datasets import load_dataset
    data = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rows = data.shuffle(seed=SEED).select(range(POOL_QUESTIONS))
    library, questions = {}, []
    for row in rows:
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"]):
            library.setdefault(title, f"{title}. {''.join(sentences)}")
        questions.append({"q": row["question"], "type": row["type"], "need": set(row["supporting_facts"]["title"])})
    dev = questions[:DEV]
    # Two questions about the same paragraph are near copies, so they may not sit on both sides.
    seen = set().union(*(x["need"] for x in dev))
    test = [x for x in questions[DEV:] if not x["need"] & seen]
    return library, dev, test


# ---------- 3. One search: BM25 and embeddings, joined with RRF as in lesson 7.13 ----------
class Search:
    def __init__(self, library):
        from sentence_transformers import SentenceTransformer
        self.library, self.titles = library, list(library)
        self.bm25 = BM25(library)
        self.model = SentenceTransformer(EMBEDDER)
        self.vectors = self.encode(list(library.values()))
        self.count = 0

    def encode(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def __call__(self, text):
        self.count += 1
        words = [title for title, _ in self.bm25.search(text, DEPTH)]
        order = np.argsort(-(self.vectors @ self.encode([text])[0]), kind="stable")[:DEPTH]
        return rrf([words, [self.titles[i] for i in order]])


# ---------- 4. The language model ----------
class LLM:
    def __init__(self, name=LLM_NAME):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(self.device).eval()
        self.calls = self.read = self.written = 0

    def __call__(self, prompt, max_new=120):
        x = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                         tokenize=True, return_dict=True, return_tensors="pt").to(self.device)
        n = x["input_ids"].shape[1]
        # Always the most likely token, and no penalty for repeating a name from the question.
        y = self.model.generate(**x, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.0,
                                temperature=None, top_p=None, top_k=None)[0, n:]
        self.calls, self.read, self.written = self.calls + 1, self.read + n, self.written + len(y)
        return self.tok.decode(y, skip_special_tokens=True).strip()


# ---------- 5. The methods. Each takes a question and returns (titles best first, texts it searched for) ----------
def build_methods(search, llm):
    def one(q):
        return search(q), []

    def reranked(q):
        short = search(q)[:RERANK]
        return [short[i] for i in rerank(q, [search.library[t] for t in short])], []

    def versions(q):
        extra = lines(llm(VERSIONS.format(q=q)))
        return rrf([search(t) for t in [q, *extra]]), extra            # same need: agreement is good

    def hyde(q):
        guess = llm(HYDE.format(q=q))
        return search(f"{q} {guess}"), [guess]

    def split(q):
        parts = lines(llm(SPLIT.format(q=q)))
        return interleave([search(t) for t in [q, *parts]]), parts     # different needs: take turns

    def follow_up(q):
        first = search(q)
        passages = "\n\n".join(search.library[t] for t in first[:3])
        query = lines(llm(NEXT.format(q=q, passages=passages)), most=1)
        return interleave([first, *(search(t) for t in query)]), query

    return {"one search": one, "one search, reranked": reranked, "several versions": versions,
            "HyDE": hyde, "split first": split, "search, read, search": follow_up}


# ---------- 6. Run and compare ----------
def main():
    args = argparse.ArgumentParser()
    args.add_argument("--split", choices=["dev", "test"], default="dev")
    args.add_argument("--questions", type=int, default=200)
    args = args.parse_args()

    library, dev, test = load_hotpot()
    chosen = (dev if args.split == "dev" else test)[:args.questions]
    kinds = np.array([x["type"] for x in chosen])
    print(f"{len(library)} paragraphs, {len(chosen)} {args.split} questions: "
          + ", ".join(f"{(kinds == k).sum()} {k}" for k in sorted(set(kinds))))

    search, llm = Search(library), LLM()
    both, one_only = {}, {}
    for name, method in build_methods(search, llm).items():
        method(chosen[0]["q"])                                         # warm-up, not counted
        llm.calls = llm.read = llm.written = search.count = 0
        got, seconds, samples = [], [], []
        for x in chosen:
            start = time.perf_counter()
            titles, texts = method(x["q"])
            seconds.append(time.perf_counter() - start)
            got.append(len(x["need"] & set(titles[:HAND_OVER])) / len(x["need"]))
            samples.append(texts)
        got, n = np.array(got), len(chosen)
        both[name], one_only[name] = got == 1, (got > 0) & (got < 1)
        print(f"\n{name}")
        print(f"   all needed paragraphs in the top {HAND_OVER}: {both[name].mean():.3f}   "
              f"only some: {one_only[name].mean():.3f}   none: {(got == 0).mean():.3f}")
        print("   by type: " + "  ".join(f"{k} {both[name][kinds == k].mean():.3f}" for k in sorted(set(kinds))))
        print(f"   per question: {search.count / n:.1f} searches, {llm.calls / n:.1f} model calls, "
              f"{llm.read / n:.0f} tokens read, {llm.written / n:.0f} written, "
              f"median {np.median(seconds):.2f} s, 95th percentile {np.percentile(seconds, 95):.2f} s")
        for x, texts in list(zip(chosen, samples))[:2]:
            if texts:
                print(f"   e.g. {x['q']}\n        -> " + " | ".join(texts))

    print("\n--- Against the two baselines that need no language model")
    for base in ("one search", "one search, reranked"):
        for name in both:
            if name in ("one search", base):
                continue
            old, new = both[base], both[name]
            d, lo, hi = bootstrap_diff(old.astype(float), new.astype(float))
            lost, won = int((old & ~new).sum()), int((new & ~old).sum())
            print(f"{name} against {base}: {d:+.3f} (95% interval {lo:+.3f} to {hi:+.3f}), "
                  f"won {won}, lost {lost}, McNemar p = {mcnemar(lost, won):.3f}")


if __name__ == "__main__":
    main()
