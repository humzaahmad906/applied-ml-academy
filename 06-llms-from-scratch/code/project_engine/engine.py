"""Project 3: this file is yours. It starts as an engine that is right and slow: one request at a time.

python code/project_engine/check.py same --workload steady    # passes from the first minute
python code/project_engine/check.py work                      # fails until you batch

Rewrite `step`, and add the methods that you need. Keep the names of the class, its arguments, `add`, `step`, `run`
and the keys of `stats`, and keep calling `forward_batch` by this name: check.py watches it.
"""
import time
from collections import deque
from dataclasses import dataclass

from model_runner import FilledPool, PagedKV, forward_batch
from paging_lab import OutOfBlocks, Sequence  # noqa: F401  you need OutOfBlocks for rules 3 and 4


@dataclass(eq=False)
class Running:
    request: dict
    tokens: list[int]            # the prompt and everything written so far
    seq: Sequence                # its block table. seq.length counts the tokens that have a place in a block
    fed: int                     # tokens whose keys and values are in the cache. The model still has to read the rest


class Engine:
    def __init__(self, model, n_blocks, block_size=16, token_budget=128, end_id=None):
        self.model, self.token_budget, self.end_id = model, token_budget, end_id
        self.pool = FilledPool(n_blocks, block_size)
        self.kv = PagedKV(model.cfg, n_blocks, block_size, device=next(model.parameters()).device)
        self.waiting = deque()                    # (request, tokens so far), oldest first
        self.running = []                         # Running, oldest first
        self.stats = {"model_calls": 0, "engine_steps": 0, "max_blocks": 0, "preemptions": 0,
                      "tokens_found": 0, "seconds": 0.0}

    def add(self, request):
        """Put a request in the queue."""
        if len(request["prompt_ids"]) + request["max_new"] - 1 > self.model.cfg.ctx:
            raise ValueError(f"request {request['id']} does not fit in the context")
        self.waiting.append((request, list(request["prompt_ids"])))

    def step(self):
        """One call of the model, at most. Returns [(request id, new tokens)] of the requests that finished.

        The rules to build, in this order:

        1. Decode first. Every running request that has read its whole text gets one token of the budget.
        2. Chunked prefill. The rest of the budget reads prompts, oldest request first, in pieces if needed.
           Never put more than token_budget tokens in one call.
        3. Admission. While budget is left, take the oldest waiting request. pool.start raises OutOfBlocks
           if there is no room: then it stays first in the queue, and nobody overtakes it.
        4. Preemption. pool.append raises OutOfBlocks when a writer needs a block and none is free. Then the newest
           running request gives its blocks back and returns to the front of the queue with its tokens so far.
           Try again. If the newest is the one that needs the block, it leaves itself. If it is also the only one
           running, the pool is too small for this workload: raise an error that says so.
        5. Finish at max_new tokens or at end_id. Give the blocks back in the same step.

        Two rules of the parts, which the lines below follow already:
        - pool.start returns how many tokens it found in blocks that are filled. Start reading after them. Other
          requests may be reading those blocks, so never write there.
        - Call pool.written only after forward_batch.
        """
        if not self.running:
            if not self.waiting:
                return []
            request, tokens = self.waiting[0]
            seq, found = self.pool.start(tokens)
            self.waiting.popleft()
            self.stats["tokens_found"] += found
            self.running.append(Running(request, tokens, seq, found))

        r = self.running[0]
        if r.seq.length < len(r.tokens):          # the token written last has no place in a block yet
            self.pool.append(r.seq, r.tokens[-1])
        batch = [(r, len(r.tokens) - r.fed)]      # (who, how many tokens to read now)
        return self._call_model(batch)

    def _call_model(self, batch):
        """Given. Run the batch, note what is in the cache now, and write one token where a text was read to its end."""
        self.stats["max_blocks"] = max(self.stats["max_blocks"], self.pool.used())
        items = [(r.tokens[r.fed:r.fed + n], r.fed, r.seq.table) for r, n in batch]
        scores = forward_batch(self.model, items, self.kv)
        self.stats["model_calls"] += 1
        finished = []
        for (r, n), best in zip(batch, scores.argmax(-1).tolist()):
            r.fed += n
            self.pool.written(r.seq, r.fed)
            if r.fed < len(r.tokens):             # a piece of a prompt: its last score predicts a token we know
                continue
            r.tokens.append(best)
            new = r.tokens[len(r.request["prompt_ids"]):]
            if len(new) == r.request["max_new"] or best == self.end_id:
                self.pool.finish(r.seq)
                self.running.remove(r)
                finished.append((r.request["id"], new))
        return finished

    def run(self, requests):
        """Given. Serve all requests, each from its arrival step on. Returns ({id: new tokens}, stats)."""
        coming, texts = deque(sorted(requests, key=lambda r: r["arrive_step"])), {}
        started = time.perf_counter()
        while coming or self.waiting or self.running:
            while coming and coming[0]["arrive_step"] <= self.stats["engine_steps"]:
                self.add(coming.popleft())
            busy, calls = bool(self.waiting or self.running), self.stats["model_calls"]
            texts |= dict(self.step())
            if busy and self.stats["model_calls"] == calls:
                raise RuntimeError(f"step {self.stats['engine_steps']} did nothing, but {len(self.waiting)} requests "
                                   f"wait and {len(self.running)} run. {self.pool.used()} blocks are held")
            self.stats["engine_steps"] += 1
        self.stats["seconds"] = time.perf_counter() - started
        return texts, self.stats
