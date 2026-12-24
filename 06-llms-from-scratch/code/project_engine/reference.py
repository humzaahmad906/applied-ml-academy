"""Given, project 3: the slow server that is always right. On 24 December 2026 it was run with random weights.

It answers one request after the other with `generate` of lesson 6.12, always taking the best token.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kv_cache_lab import generate  # noqa: E402


def cut_at_end(tokens, end_id):
    """Keep everything up to and including the first end marker."""
    return tokens[:tokens.index(end_id) + 1] if end_id in tokens else tokens


def serve_one_by_one(model, requests, end_id=None):
    """({id: tokens}, calls). The first call reads the prompt and gives the first token, so there is one call per
    new token. Calls after the end marker are not counted, because a fair server would stop there."""
    texts = {r["id"]: cut_at_end(generate(model, r["prompt_ids"], r["max_new"], temperature=0), end_id)
             for r in requests}
    return texts, sum(len(t) for t in texts.values())
