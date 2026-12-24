"""Not run yet. A document assistant: search, rerank, decide, answer with citations, or say "I don't know".

python code/project_assistant/assistant.py my_docs "How many days do I have to return an item?"

my_docs is a folder of .md and .txt files. Three small models are downloaded the first time.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                        # the lab files live one folder up

from answers_lab import REFUSAL, Reader, build_prompt, check_citations, refused  # noqa: E402
from bm25_lab import BM25  # noqa: E402
from chunking_lab import chunk  # noqa: E402
from hybrid_lab import EMBEDDER, rerank, rrf, vector_search  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SIZE, OVERLAP = 200, 0                                      # tokens in a chunk, the winner in lesson 7.8
FETCH, SHORT, KEEP = 50, 20, 5                              # from each search, to the reranker, to the model
SETTINGS = HERE / "settings.json"                           # written by evaluate.py

CAN_ANSWER = """Passages:

{passages}

Question: {question}

Do the passages contain the answer to this question? Reply with only Yes or No."""


def load_folder(folder):
    """name -> text. Every document starts with a heading, so every chunk can say where it came from."""
    docs = {}
    for path in sorted(p for p in Path(folder).rglob("*") if p.suffix in (".md", ".txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            docs[str(path.relative_to(folder))] = text if text.startswith("#") else f"# {path.stem}\n\n{text}"
    if not docs:
        raise SystemExit(f"no .md or .txt files with text in {folder}")
    return docs


class Library:
    """The documents, cut into chunks. simple() needs no model, full() uses two."""
    def __init__(self, docs, vectors=True):
        pairs = [(name, piece) for name, text in docs.items() for piece in chunk(text, SIZE, OVERLAP)]
        # a chunk that is only a heading holds no answer
        pairs = [(n, p) for n, p in pairs if any(x.strip() and not x.startswith("#") for x in p.split("\n"))]
        self.sources, self.texts = [n for n, _ in pairs], [p for _, p in pairs]
        self.bm25 = BM25(dict(enumerate(self.texts)))
        if vectors:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(EMBEDDER)

            def encode(batch):
                return model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
            self.vectors = vector_search(range(len(self.texts)), encode(self.texts), lambda text: encode([text])[0])

    def simple(self, question):
        return [i for i, _ in self.bm25.search(question, KEEP)]

    def full(self, question):
        by_words = [i for i, _ in self.bm25.search(question, FETCH)]
        by_meaning = [i for i, _ in self.vectors(question)[:FETCH]]
        short = rrf([by_words, by_meaning])[:SHORT]
        order = rerank(question, [self.texts[i] for i in short])
        return [short[j] for j in order[:KEEP]]


def draft(library, search, reader, questions):
    """For each question: the passages, the model's answer, and how sure it is that the passages are enough."""
    found = [search(q) for q in questions]
    passages = [[library.texts[i] for i in ids] for ids in found]
    scores = reader.yes_score([CAN_ANSWER.format(passages="\n\n".join(p), question=q)
                               for p, q in zip(passages, questions)], size=4)
    answers = reader.ask([build_prompt(q, p) for q, p in zip(questions, passages)], size=4)
    return [{"question": q, "passages": p, "sources": [library.sources[i] for i in ids], "score": s, "answer": a}
            for q, p, ids, s, (a, _) in zip(questions, passages, found, scores, answers)]


def decide(row, cutoff):
    """The text the user sees. A score below the cut-off, or no passage at all, means a refusal."""
    if not row["passages"] or row["score"] < cutoff or refused(row["answer"]):
        return REFUSAL
    return row["answer"]


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    cutoff = json.loads(SETTINGS.read_text())["cutoff"] if SETTINGS.exists() else 0.0
    library = Library(load_folder(sys.argv[1]))
    row = draft(library, library.full, Reader(name=MODEL), [sys.argv[2]])[0]
    text = decide(row, cutoff)
    print(text)
    if text == REFUSAL:
        return
    check = check_citations(text, row["passages"])
    for n in sorted({n for s in check["sentences"] for n in s["cited"] if 1 <= n <= len(row["passages"])}):
        print(f"\n[{n}] {row['sources'][n - 1]}\n{row['passages'][n - 1]}")
    if not check["ok"]:
        print("\nWarning: the citations did not pass the check. Read the source before you use this answer.")


if __name__ == "__main__":
    main()
