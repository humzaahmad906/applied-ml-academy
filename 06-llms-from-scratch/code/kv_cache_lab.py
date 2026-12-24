"""Lesson 6.12, the KV cache. This script has not been run as a whole yet.

    python code/kv_cache_lab.py check    # cached and uncached must agree, random weights
    python code/kv_cache_lab.py          # times both for growing answers, random weights
"""
import argparse
import statistics
import time

import torch

from sampling_lab import sample_next


@torch.no_grad()
def generate(model, prompt_ids, max_new, use_cache=True, seed=0, **sampling):
    """New ids only. The last new token is never fed back, so it needs no position."""
    if not prompt_ids:
        raise ValueError("the prompt needs at least one token")
    if len(prompt_ids) + max_new - 1 > model.cfg.ctx:
        raise ValueError(f"prompt and answer do not fit in a context of {model.cfg.ctx}")
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    ids = list(prompt_ids)
    cache = [] if use_cache else None
    fed = 0                                            # tokens already in the cache
    was_training = model.training
    model.eval()
    for _ in range(max_new):
        new = torch.tensor([ids[fed:]], device=device)
        logits, cache = model(new, cache=cache, start_pos=fed)
        if use_cache:
            fed = len(ids)
        ids.append(sample_next(logits[0, -1], history=ids, generator=generator, **sampling))
    model.train(was_training)
    return ids[len(prompt_ids):]


def kv_bytes_per_token(n_layers: int, n_kv_heads: int, d_head: int, bytes_per_value: int) -> int:
    return 2 * n_layers * n_kv_heads * d_head * bytes_per_value


def positions_processed(prompt: int, new: int, use_cache: bool) -> int:
    """How many token positions go through the model to write `new` tokens."""
    if use_cache:
        return prompt + new - 1
    return new * prompt + new * (new - 1) // 2


class FixedLayerCache:
    """One layer's cache in memory that is reserved once and filled in place."""

    def __init__(self, batch, n_kv_heads, max_len, d_head, dtype=torch.float32, device="cpu"):
        shape = (batch, n_kv_heads, max_len, d_head)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.used = 0

    def update(self, k, v):
        end = self.used + k.shape[2]
        if end > self.k.shape[2]:
            raise ValueError("the cache is full")
        self.k[:, :, self.used:end] = k
        self.v[:, :, self.used:end] = v
        self.used = end
        return self.k[:, :, :end], self.v[:, :, :end]


@torch.no_grad()
def largest_logit_gap(model, ids, pieces):
    """Feed ids in pieces with a cache, and compare with one uncached pass."""
    device = next(model.parameters()).device
    full, _ = model(torch.tensor([ids], device=device))
    cache, start, parts = [], 0, []
    for size in pieces:
        x = torch.tensor([ids[start:start + size]], device=device)
        logits, cache = model(x, cache=cache, start_pos=start)
        parts.append(logits)
        start += size
    assert start == len(ids)
    return (torch.cat(parts, dim=1) - full).abs().max().item()


def check():
    from block_lab import Config, TinyLM
    assert kv_bytes_per_token(6, 8, 32, 2) == 6144
    for prompt, new in ((10, 200), (3, 1), (1, 5)):
        assert positions_processed(prompt, new, False) == sum(prompt + i for i in range(new))

    size = dict(vocab_size=64, n_layers=2, d_model=32, n_heads=4, ctx=64)
    modern = dict(norm="rms", ffn="swiglu", pos="rope")
    ids = torch.randint(0, 64, (40,), generator=torch.Generator().manual_seed(1)).tolist()
    for extra in (dict(n_kv_heads=4), dict(n_kv_heads=4, **modern), dict(n_kv_heads=2, **modern)):
        for fused in (False, True):
            torch.manual_seed(0)
            model = TinyLM(Config(**size, **extra, fused_attention=fused)).eval()
            assert largest_logit_gap(model, ids, [1] * 40) < 1e-4     # one by one
            assert largest_logit_gap(model, ids, [10, 7, 1, 22]) < 1e-4   # in pieces
            for sampling in (dict(temperature=0), dict(top_p=0.9)):
                with_cache = generate(model, ids[:10], 30, True, seed=3, **sampling)
                assert with_cache == generate(model, ids[:10], 30, False, seed=3, **sampling)

    fixed, k, v = FixedLayerCache(1, 2, 6, 4), torch.randn(1, 2, 5, 4), torch.randn(1, 2, 5, 4)
    for first, last in ((0, 3), (3, 4), (4, 5)):
        got_k, got_v = fixed.update(k[:, :, first:last], v[:, :, first:last])
    assert torch.equal(got_k, k) and torch.equal(got_v, v)
    print("all checks passed")


def seconds_for(model, prompt, new, use_cache):
    # sample_next copies the logits to the CPU, so the clock waits for the GPU.
    started = time.perf_counter()
    generate(model, prompt, new, use_cache, temperature=0)
    return time.perf_counter() - started


def main():
    from block_lab import Config, TinyLM
    from train_lab import pick_device
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["check", "lab"], default="lab")
    parser.add_argument("--device", default=None)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.mode == "check":
        return check()

    torch.manual_seed(0)
    model = TinyLM(Config(fused_attention=True)).to(args.device or pick_device()).eval()
    prompt = torch.randint(0, 4096, (8,)).tolist()
    for use_cache in (True, False):                    # warm-up, not counted
        seconds_for(model, prompt, 16, use_cache)

    print("middle time in seconds (lowest to highest)")
    for new in (15, 30, 60, 120, 240):
        line = f"{new:4d} new"
        middle = {}
        for use_cache in (True, False):
            times = [seconds_for(model, prompt, new, use_cache) for _ in range(args.repeats)]
            middle[use_cache] = statistics.median(times)
            line += (f" | {'cache' if use_cache else 'no cache'} {middle[use_cache]:.3f} "
                     f"({min(times):.3f} to {max(times):.3f})")
        work = positions_processed(8, new, False) / positions_processed(8, new, True)
        print(line + f" | time ratio {middle[False] / middle[True]:.1f}, work ratio {work:.1f}")


if __name__ == "__main__":
    main()
