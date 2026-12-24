"""Score ready-made embedding models on the same 225 questions.

uv pip install sentence-transformers
python code/pretrained_compare.py cranfield-trec-dataset sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5

For the tiny WordLlama model: uv pip install wordllama "tokenizers<0.22", then use the name "wordllama".
"""
import sys
import time
from pathlib import Path

import numpy as np

from bm25_lab import load
from embeddings_lab import score_rows, show, unit

# Some models expect a fixed sentence in front of every question. Check the model card.
QUESTION_PREFIX = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "}


def get_encoder(name):
    if name == "wordllama":
        from wordllama import WordLlama
        model = WordLlama.load()
        return lambda texts: np.nan_to_num(model.embed(texts))
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name)

    def encode(texts):
        lengths = [len(ids) for ids in model.tokenizer(texts, truncation=False)["input_ids"]]
        cut = sum(n > model.max_seq_length for n in lengths)
        print(f"   {cut} of {len(texts)} texts are longer than {model.max_seq_length} tokens and get cut")
        return model.encode(texts, batch_size=64, convert_to_numpy=True)
    return encode


def main():
    docs, queries, relevant = load(Path(sys.argv[1]))
    ids = np.array(list(docs))
    for name in sys.argv[2:]:
        print(name)
        encode, start = get_encoder(name), time.perf_counter()
        D = unit(encode(list(docs.values())))
        Q = unit(encode([QUESTION_PREFIX.get(name, "") + q for q in queries.values()]))
        print(f"   {D.shape[1]} numbers per text, {time.perf_counter() - start:.1f} s")
        show(name.split("/")[-1], score_rows(Q @ D.T, ids, queries, relevant))


if __name__ == "__main__":
    main()
