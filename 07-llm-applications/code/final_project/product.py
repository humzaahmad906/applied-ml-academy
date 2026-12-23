"""Not run yet. The product: search, answer, check, log. Everything clever is imported from the course labs.

Nothing here is a command. Use project.py.
"""
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # the labs live in the parent folder

from answers_lab import build_prompt, check_citations, is_right, load_squad, refused, split_by_article
from bm25_lab import BM25
from hybrid_lab import build_searches, rerank, rrf
from testing_lab import wilson

SEED = 28                       # not the seed of lessons 7.10 and 7.11, so the split is a new one
PER_KIND_DEV, PER_KIND_TEST = 50, 100
K = 5                           # passages sent to the model
RERANK_DEPTH = 20

# The bar. Change it to fit your product BEFORE the first run, commit it, then leave it alone.
BAR = {"right_low": 0.60,       # low end of the range, questions with an answer
       "made_up_high": 0.20,    # high end of the range, questions with no answer
       "cited_low": 0.80,       # low end of the range, answers whose citations pass the check
       "p95_seconds": 5.0,
       "dollars_per_1000": 1.00}


# ---------- 1. Data ----------
def load_data(path):
    """Passages with ids, the id of each passage, and two sets of questions that share no article."""
    questions, paragraphs = load_squad(path, seed=SEED)
    docs = dict(enumerate(sorted({p for ps in paragraphs.values() for p in ps})))
    ids = {text: i for i, text in docs.items()}
    dev, test = split_by_article(questions, PER_KIND_DEV, PER_KIND_TEST, seed=SEED)
    return docs, ids, dev, test


# ---------- 2. Search: text in, ids out, best first ----------
def make_searches(docs, names=("bm25", "hybrid", "rerank")):
    """bm25 needs no download. hybrid and rerank download the two small models of lesson 7.8."""
    bm25 = BM25(docs)
    searches = {"bm25": lambda text: [d for d, _ in bm25.search(text, K)]}
    if set(names) - {"bm25"}:
        parts = build_searches(docs)

        def fused(text):
            return rrf([[d for d, _ in parts[name](text)] for name in ("BM25", "MiniLM")])

        def reranked(text):
            pool = fused(text)[:RERANK_DEPTH]
            return [pool[i] for i in rerank(text, [docs[d] for d in pool])][:K]
        searches["hybrid"] = lambda text: fused(text)[:K]
        searches["rerank"] = reranked
    return {name: searches[name] for name in names}


# ---------- 3. One question through the whole product ----------
def answer(question, search, docs, reader, extra=""):
    start = time.perf_counter()
    found = search(question)
    passages = [docs[d] for d in found]
    prompt = build_prompt(question, passages, extra=extra)
    text = reader.ask([prompt])[0][0]
    seconds = time.perf_counter() - start
    return {"question": question, "found": found, "answer": text, "refused": refused(text),
            "cited": check_citations(text, passages)["ok"], "seconds": seconds,
            "read": len(reader.tok(prompt)["input_ids"]), "written": len(reader.tok(text)["input_ids"])}


def run(questions, search, docs, ids, reader, extra=""):
    """One row per question. `passed` is the one mark that the comparisons use."""
    reader.ask(["Say hello."])                                  # warm-up, so the first time is not special
    rows = []
    for q in questions:
        row = answer(q["question"], search, docs, reader, extra)
        row["answerable"], row["expected"] = q["answerable"], q["answers"]
        row["hit"] = q["answerable"] and ids[q["context"]] in row["found"]
        row["right"] = q["answerable"] and not row["refused"] and is_right(row["answer"], q["answers"])
        row["passed"] = (row["right"] and row["cited"]) if q["answerable"] else row["refused"]
        rows.append(row)
    return rows


# ---------- 4. Reading the rows ----------
def share(flags):
    """(share, low, high, count), or None when there is nothing to count."""
    if not flags:
        return None
    low, high = wilson(sum(flags), len(flags))
    return sum(flags) / len(flags), max(0.0, low), min(1.0, high), len(flags)


def summary(rows):
    real, empty = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
    given = [r for r in rows if not r["refused"]]
    return {"found by search": share([r["hit"] for r in real]),
            "right": share([r["right"] for r in real]),
            "needless refusal": share([r["refused"] for r in real]),
            "made up": share([not r["refused"] for r in empty]),
            "citations pass": share([r["cited"] for r in given]),
            "passed": share([r["passed"] for r in rows])}


def where(row):
    """Put a failed question in one box. The box says which part to work on."""
    if row["passed"]:
        return "passed"
    if not row["answerable"]:
        return "behaviour"                                      # answered when it should have refused
    return "behaviour" if row["hit"] else "search"


def tune_or_not(rows, prompts_tried, examples, meets_bar):
    """The rule of section 6. Returns the decision and the reason."""
    boxes = Counter(where(r) for r in rows)
    failed = boxes["search"] + boxes["behaviour"]
    if meets_bar:
        return "do not tune", "the prompt already meets the bar on the development questions"
    if failed and boxes["search"] / failed > 1 / 3:
        return "fix search", f"search caused {boxes['search']} of {failed} failures"
    if prompts_tried < 3:
        return "fix the prompt", f"{prompts_tried} of 3 prompts tried"
    if boxes["behaviour"] / len(rows) < 0.10:
        return "do not tune", "tuning could fix less than 10 questions in 100"
    if examples < 500:
        return "collect examples", f"{examples} of 500 checked examples"
    return "tune", f"behaviour caused {boxes['behaviour']} of {failed} failures"


def release_gate(rows, must_pass_ok, dollars_per_1000):
    """Every line must be True. There is no average that lets one line pay for another."""
    s = summary(rows)
    return {"right": s["right"][1] >= BAR["right_low"],
            "made up": s["made up"][2] <= BAR["made_up_high"],
            "citations": s["citations pass"] is not None and s["citations pass"][1] >= BAR["cited_low"],
            "must-pass list": bool(must_pass_ok) and all(must_pass_ok),
            "speed": float(np.percentile([r["seconds"] for r in rows], 95)) <= BAR["p95_seconds"],
            "cost": dollars_per_1000 <= BAR["dollars_per_1000"]}
