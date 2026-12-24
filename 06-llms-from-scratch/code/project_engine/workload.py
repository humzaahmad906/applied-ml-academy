"""Given, project 3: 32 requests that arrive over time. On 24 December 2026 the version with random token ids was
run. The version with validation stories needs the data step of project 1 and was tried only on a made-up file.

make_requests("steady")   32 requests, two per engine step, and blocks for all of them
make_requests("tight")    the same requests, and too few blocks
"""
import logging
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_story_model.story_model import DATA, VOCAB  # noqa: E402

log = logging.getLogger(__name__)

BLOCK_SIZE = 16
TOKEN_BUDGET = 128                               # most tokens in one call of the model
POOL = {"steady": 448, "tight": 48}              # blocks. 32 requests of at most 14 blocks need at most 448
N_REQUESTS, PER_STEP = 32, 2
END = VOCAB - 1                                  # <|endoftext|>: the tokenizer of project 1 gives it the last id


def make_requests(kind, seed=0, data=DATA):
    """A list of dicts: id, arrive_step, prompt_ids, max_new. The kind changes the pool, not the requests."""
    if kind not in POOL:
        raise ValueError(f"unknown workload {kind!r}, choose from {sorted(POOL)}")
    draw = random.Random(seed)
    sizes = [(draw.randint(20, 120), draw.randint(20, 100)) for _ in range(N_REQUESTS)]
    prompts = story_prompts([p for p, _ in sizes], Path(data) / "val.npy")
    if prompts is None:
        log.warning("no validation ids in %s: the prompts are random token ids", data)
        opening = [draw.randrange(END) for _ in range(40)]          # every fourth prompt starts with these
        prompts = [((opening if i % 4 == 0 else []) + [draw.randrange(END) for _ in range(p)])[:p]
                   for i, (p, _) in enumerate(sizes)]
    return [{"id": i, "arrive_step": i // PER_STEP, "prompt_ids": prompt, "max_new": new}
            for i, (prompt, (_, new)) in enumerate(zip(prompts, sizes))]


def story_prompts(lengths, path):
    """The beginning of one story per request, starting with the end marker of the story before it."""
    if not path.exists():
        return None
    ids = np.load(path)
    starts = np.flatnonzero(ids == END)
    stories = iter([ids[a:b].tolist() for a, b in zip(starts, starts[1:])])
    prompts = []
    for length in lengths:
        story = next((s for s in stories if len(s) >= length), None)
        if story is None:
            raise SystemExit(f"{path} has too few stories of {length} tokens")
        prompts.append(story[:length])
    return prompts
