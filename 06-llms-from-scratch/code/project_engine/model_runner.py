"""Given, project 3: the model side of the engine. On 24 December 2026 `check` was run on a laptop CPU with random
weights. It has not been run on a GPU or with a trained model.

python code/project_engine/check.py runner

PagedKV        the tensors of all cache blocks
FilledPool     the block tables of lesson 6.29, with one rule more: only blocks with real numbers can be found
forward_batch  one call of the model for the new tokens of many requests
"""
import logging
import math
import random
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from block_lab import Config, rotate  # noqa: E402
from open_model_lab import sharp_model  # noqa: E402
from paging_lab import BlockPool  # noqa: E402

log = logging.getLogger(__name__)


class PagedKV:
    """Keys and values of every layer, cut into blocks. A block table says which blocks belong to a request."""

    def __init__(self, cfg, n_blocks, block_size, dtype=torch.float32, device="cpu"):
        shape = (cfg.n_layers, n_blocks, cfg.n_kv_heads, block_size, cfg.d_head)
        self.block_size = block_size
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)

    def write(self, layer, table, start, k, v):
        """k, v [n_kv_heads, T, d_head] of the positions start .. start + T - 1."""
        where = torch.arange(start, start + k.shape[1])
        blocks = torch.tensor(table)[where // self.block_size].to(self.k.device)
        places = (where % self.block_size).to(self.k.device)
        self.k[layer, blocks, :, places] = k.transpose(0, 1).to(self.k.dtype)
        self.v[layer, blocks, :, places] = v.transpose(0, 1).to(self.v.dtype)

    def read(self, layer, table, length):
        """(k, v), each [n_kv_heads, length, d_head], in the order of the text."""
        blocks = torch.tensor(table[:-(-length // self.block_size)], device=self.k.device)
        return tuple(x[layer, blocks].transpose(0, 1).flatten(1, 2)[:, :length] for x in (self.k, self.v))


class FilledPool(BlockPool):
    """BlockPool lets others find a block as soon as its tokens are listed in a table. In lesson 6.29 that was the
    same moment as filling it. In an engine the tensors come later, sometimes many steps later. So here a full block
    can be found only after `written` has said that its keys and values are there."""

    def _write(self, seq, mark):
        super()._write(seq, mark)
        block = seq.table[-1]
        if self.key[block] is not None:               # just entered by the line above: take it back
            del self.cached[self.key[block]]
            self.key[block] = None

    def written(self, seq, upto):
        """Call this after the model has written the first `upto` tokens of the sequence."""
        for block in seq.table[:upto // self.size]:
            mark = self.slots[block][-1]
            if self.key[block] is None and mark not in self.cached:
                self.cached[mark], self.key[block] = block, mark


@torch.no_grad()
def forward_batch(model, items, kv):
    """Run the new tokens of many requests in one call.

    items is a list of (new_ids, start, table): the new tokens, the number of tokens already in the cache, and the
    block table, which must have room for the new ones. Returns [len(items), vocab]: the scores that follow the
    last new token of each item.

    Norms, projections and feed-forward run on all tokens together. Attention runs item by item, because every
    item has its own keys, values and length.
    """
    cfg, device = model.cfg, next(model.parameters()).device
    for ids, start, table in items:
        end = start + len(ids)
        if not ids or end > cfg.ctx or end > len(table) * kv.block_size:
            raise ValueError(f"cannot run {len(ids)} tokens from position {start}: context {cfg.ctx}, "
                             f"room for {len(table) * kv.block_size} in the block table")
    sizes = [len(ids) for ids, _, _ in items]
    positions = torch.cat([torch.arange(s, s + n) for (_, s, _), n in zip(items, sizes)]).to(device)
    x = model.embed(torch.tensor([t for ids, _, _ in items for t in ids], device=device))        # [N, d_model]
    if cfg.pos == "learned":
        x = x + model.pos(positions)

    for layer, block in enumerate(model.blocks):
        h, attn = block.attn_norm(x), block.attn
        q, k, v = (f(h).view(len(h), -1, cfg.d_head).transpose(0, 1) for f in (attn.q, attn.k, attn.v))
        if cfg.pos == "rope":
            cos, sin = model.cos[positions], model.sin[positions]
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        parts = list(zip(items, q.split(sizes, 1), k.split(sizes, 1), v.split(sizes, 1)))
        for (_, start, table), _, k1, v1 in parts:
            kv.write(layer, table, start, k1, v1)
        y = torch.cat([attend(cfg, q1, *kv.read(layer, table, start + len(ids)))
                       for (ids, start, table), q1, _, _ in parts])
        x = x + attn.out(y)
        x = x + block.ffn(block.ffn_norm(x))

    last = torch.tensor(sizes, device=device).cumsum(0) - 1
    return model.head(model.final_norm(x[last]))


def attend(cfg, q, k, v):
    """One request: q [n_heads, T, d_head] looks at k, v [n_kv_heads, total, d_head]. Returns [T, d_model]."""
    T, total = q.shape[1], k.shape[1]
    repeat = cfg.n_heads // cfg.n_kv_heads
    k, v = (x.to(q.dtype).repeat_interleave(repeat, dim=0) for x in (k, v))
    allowed = torch.ones(T, total, dtype=torch.bool, device=q.device).tril(total - T)
    if cfg.fused_attention:
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    else:
        scores = q @ k.transpose(-1, -2) / math.sqrt(cfg.d_head)
        y = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1) @ v
    return y.transpose(0, 1).reshape(T, -1)


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


@torch.no_grad()
def check(limit=1e-4):
    """Requests of different lengths, in blocks that lie anywhere, against TinyLM on each text alone."""
    size, draw = 4, random.Random(0)
    base = Config(vocab_size=300, n_layers=3, d_model=64, n_heads=4, n_kv_heads=4, ctx=64)
    modern = replace(base, norm="rms", ffn="swiglu", pos="rope", n_kv_heads=2)
    for cfg in (base, modern):
        for fused in (False, True):
            model = sharp_model(replace(cfg, fused_attention=fused))
            texts = [[draw.randrange(300) for _ in range(draw.randint(5, 60))] for _ in range(6)]
            kv, free = PagedKV(model.cfg, 100, size), draw.sample(range(100), 100)
            tables = [[free.pop() for _ in range(-(-len(t) // size))] for t in texts]
            done, worst = [0] * len(texts), 0.0
            while any(d < len(t) for d, t in zip(done, texts)):
                chosen = [i for i, t in enumerate(texts) if done[i] < len(t) and draw.random() < 0.7]
                if not chosen:
                    continue
                news = [texts[i][done[i]:done[i] + draw.choice((1, 3, 17))] for i in chosen]
                scores = forward_batch(model, [(new, done[i], tables[i]) for i, new in zip(chosen, news)], kv)
                for i, new, got in zip(chosen, news, scores):
                    done[i] += len(new)
                    want = model(torch.tensor([texts[i][:done[i]]]))[0][0, -1]
                    worst = max(worst, (got - want).abs().max().item())
            require(worst < limit, f"forward_batch equals TinyLM: {cfg.pos}, {cfg.n_kv_heads} key-value heads, "
                                   f"fused {fused}")

    pool, text = FilledPool(8, size), list(range(9))
    first, _ = pool.start(text)
    second, found = pool.start(text)
    require(found == 0, "a block without numbers cannot be found")
    pool.written(first, 6)
    third, found = pool.start(text)
    require(found == 4 and third.table[0] == first.table[0], "after 6 written tokens, one block of 4 can be found")
