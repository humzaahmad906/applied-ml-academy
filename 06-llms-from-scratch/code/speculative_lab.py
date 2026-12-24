"""Lesson 6.30: speculative decoding. The lab in this file has not been run on trained models yet.

    python code/speculative_lab.py check
    python code/speculative_lab.py train --layers 2 --out runs/draft.pt      # the draft
    python code/speculative_lab.py train --layers 6 --out runs/target.pt     # only if you have no target
    python code/speculative_lab.py lab --target runs/target.pt --draft runs/draft.pt

The data and the tokenizer of lessons 6.3 and 6.10 are read from data/ in the course folder.

Other lessons import speculative_generate from here.
"""
import argparse
import logging
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)
END = "<|endoftext|>"


# ------------------------------------------------------------------ the accept rule

def probabilities(logits, temperature):
    """Logits [..., V] -> probabilities. Temperature 0 puts everything on the best token."""
    logits = logits.float().cpu()
    if temperature == 0:
        return F.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    return (logits / temperature).softmax(-1)


def draw(p, rng):
    return torch.multinomial(p, 1, generator=rng).item()


def residual(p, q):
    """What the target wants and the draft did not offer enough of."""
    left = (p - q).clamp(min=0)
    return left / left.sum() if left.sum() > 0 else p


def verify(p, q, drafted, rng):
    """p [k + 1, V] from the target, q [k, V] from the draft -> (accepted count, one more token)."""
    for i, token in enumerate(drafted):
        if torch.rand(1, generator=rng).item() * q[i, token] >= p[i, token]:
            return i, draw(residual(p[i], q[i]), rng)
    return len(drafted), draw(p[len(drafted)], rng)


# ------------------------------------------------------------------------- the loop

class CachedModel:
    """A model with a KV cache that can forget its last tokens."""

    def __init__(self, model):
        self.model, self.cache, self.seen = model, [], 0
        weight = next(model.parameters(), None)
        self.device = "cpu" if weight is None else weight.device

    def read(self, ids):
        """Feed the tokens it has not seen yet. Returns one row of logits for each of them."""
        new = torch.tensor([ids[self.seen:]], device=self.device)
        logits, self.cache = self.model(new, cache=self.cache, start_pos=self.seen)
        self.seen = len(ids)
        return logits[0]

    def forget(self, keep):
        if keep < self.seen:
            self.cache = [(k[:, :, :keep], v[:, :, :keep]) for k, v in self.cache]
            self.seen = keep


@torch.no_grad()
def speculative_generate(target, draft, prompt_ids, k, max_new, temperature=1.0, seed=0):
    """Returns (new ids, {"proposed", "accepted", "target_calls"}). k = 0 is plain decoding."""
    if not prompt_ids:
        raise ValueError("the prompt needs at least one token")
    rng = torch.Generator().manual_seed(seed)
    big, small = CachedModel(target), CachedModel(draft)
    ids, end = list(prompt_ids), len(prompt_ids) + max_new
    stats = {"proposed": 0, "accepted": 0, "target_calls": 0}
    while len(ids) < end:
        length = len(ids)
        drafted, q = [], []
        for _ in range(min(k, end - length - 1)):                 # leave room for the extra token
            q.append(probabilities(small.read(ids + drafted)[-1], temperature))
            drafted.append(draw(q[-1], rng))
        rows = big.read(ids + drafted)[-(len(drafted) + 1):]      # one call checks all of them
        p = probabilities(rows, temperature)
        accepted, extra = verify(p, q and torch.stack(q), drafted, rng)
        ids += drafted[:accepted] + [extra]
        big.forget(length + accepted)
        small.forget(length + accepted)
        stats["proposed"] += len(drafted)
        stats["accepted"] += accepted
        stats["target_calls"] += 1
    return ids[len(prompt_ids):], stats


# ------------------------------------------------------------------- multi-token prediction

class MTPModule(nn.Module):
    """One extra block that predicts the token after next, in the style of DeepSeek-V3."""

    def __init__(self, cfg):
        super().__init__()
        from block_lab import Block, RMSNorm
        self.norm_hidden = RMSNorm(cfg.d_model)
        self.norm_token = RMSNorm(cfg.d_model)
        self.merge = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        self.block = Block(cfg)

    def forward(self, hidden, next_token, rope):
        x = torch.cat((self.norm_hidden(hidden), self.norm_token(next_token)), dim=-1)
        return self.block(self.merge(x), rope)[0]


def mtp_loss(model, mtp, ids, weight):
    """Next-token loss plus weight x the loss of the token after next. ids [B, T]. Needs RoPE."""
    T = ids.shape[1]
    rope = (model.cos[:T], model.sin[:T])
    h = model.embed(ids)
    for block in model.blocks:
        h = block(h, rope)[0]

    def loss(states, targets):
        logits = model.head(model.final_norm(states))             # the output head is shared
        return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())

    main = loss(h[:, :-1], ids[:, 1:])
    short = (rope[0][:T - 2], rope[1][:T - 2])
    deeper = mtp(h[:, :-2], model.embed(ids[:, 1:-1]), short)     # state at i, and token i + 1
    extra = loss(deeper, ids[:, 2:])                              # predict token i + 2
    return main + weight * extra, main, extra


# ------------------------------------------------------------------------- arithmetic

def tokens_per_round(alpha, k):
    return sum(alpha ** i for i in range(k + 1))


def speedup(alpha, k, c):
    """c = time of one draft step divided by time of one target call."""
    return tokens_per_round(alpha, k) / (1 + k * c)


# ---------------------------------------------------------------------------- the lab

def train_model(args):
    from block_lab import Config, TinyLM
    from train_lab import load_ids, save_model, train
    train_ids, val_ids = load_ids(args.data_dir, "train", 50), load_ids(args.data_dir, "valid", 5)
    torch.manual_seed(0)
    model = TinyLM(Config(n_layers=args.layers, norm="rms", ffn="swiglu", pos="rope"))
    result = train(model, train_ids, val_ids, args.steps, 32, 1e-3, warmup=100)
    log.info("%d layers, validation loss at the end: %.3f", args.layers, result["val_loss"][-1][1])
    save_model(args.out, model)


def lab(args):
    from eval_lab import load_encoder, read_stories
    from train_lab import load_model
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    target, draft = load_model(args.target, device), load_model(args.draft, device)
    encode = load_encoder(f"{args.data_dir}/tokenizer.json")
    stories = read_stories(f"{args.data_dir}/TinyStories-valid.txt", 4 * args.stories)
    prompts = [encode(END + "\n" + s)[:args.prompt] for s in stories]
    prompts = [p for p in prompts if len(p) == args.prompt][:args.stories]
    speculative_generate(target, draft, prompts[0], 4, args.new)               # warm up

    for temperature in (0.0, 1.0):
        plain = {}
        for k in (0, 1, 2, 4, 8):
            total, seconds, different = {"proposed": 0, "accepted": 0, "target_calls": 0}, 0.0, 0
            for i, prompt in enumerate(prompts):
                start = time.perf_counter()                       # results arrive on the CPU, so no sync
                new, stats = speculative_generate(target, draft, prompt, k, args.new, temperature, seed=i)
                seconds += time.perf_counter() - start
                total = {name: total[name] + stats[name] for name in total}
                if k == 0:
                    plain[i] = new
                different += new != plain[i]
            made = args.new * len(prompts)
            rate = total["accepted"] / max(total["proposed"], 1)
            log.info("temperature %.0f, k %d: acceptance %.3f, tokens per target call %.2f, "
                     "tokens per second %.1f", temperature, k, rate, made / total["target_calls"], made / seconds)
            if temperature == 0:
                log.info("    texts that differ from plain greedy: %d of %d", different, len(prompts))


# ------------------------------------------------------------------------------ checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


class TableModel(nn.Module):
    """A toy model: the next token depends only on the last one, through a table of logits."""

    def __init__(self, table):
        super().__init__()
        self.table = nn.Parameter(table)

    def forward(self, ids, cache=None, start_pos=0):
        return self.table[ids], cache


@torch.no_grad()
def check():
    from block_lab import Config, TinyLM
    p, q = torch.tensor([0.6, 0.3, 0.1]), torch.tensor([0.4, 0.5, 0.1])
    offered = torch.minimum(p, q)
    require(abs(offered.sum().item() - 0.8) < 1e-6, "acceptance in the hand example")
    require(torch.allclose(residual(p, q), torch.tensor([1.0, 0.0, 0.0])), "residual in the hand example")
    require(torch.allclose(offered + (1 - offered.sum()) * residual(p, q), p), "the two parts add up to p")
    require(abs(tokens_per_round(0.8, 4) - 3.3616) < 1e-6, "tokens per round, acceptance 0.8")
    require(abs(tokens_per_round(0.4, 4) - 1.6496) < 1e-6, "tokens per round, acceptance 0.4")

    # sampling: count all three-token texts of a toy model and compare with the exact chances
    rng = torch.Generator().manual_seed(0)
    big, small = (TableModel(torch.randn(3, 3, generator=rng)) for _ in range(2))
    chain = big.table.softmax(-1)
    exact = torch.einsum("a,ab,bc->abc", chain[0], chain, chain)
    counts, runs = torch.zeros(3, 3, 3), 20_000
    for seed in range(runs):
        (a, b, c), _ = speculative_generate(big, small, [0], 2, 3, seed=seed)
        counts[a, b, c] += 1
    error = (counts / runs - exact).abs() / (exact * (1 - exact) / runs).sqrt()
    require(error.max().item() < 4, "sampled texts follow the target, not the draft")

    torch.manual_seed(0)
    make = dict(vocab_size=50, d_model=32, n_heads=4, n_kv_heads=2, ctx=64, norm="rms", ffn="swiglu", pos="rope")
    target, draft = TinyLM(Config(n_layers=3, **make)).eval(), TinyLM(Config(n_layers=1, **make)).eval()
    prompt = [1, 2, 3, 4, 5]
    plain, _ = speculative_generate(target, draft, prompt, 0, 30, temperature=0)
    slow = list(prompt)
    for _ in range(30):
        slow.append(target(torch.tensor([slow]))[0][0, -1].argmax().item())
    require(plain == slow[5:], "k = 0 equals greedy decoding without a cache")
    for k in (1, 4, 9):
        new, _ = speculative_generate(target, draft, prompt, k, 30, temperature=0)
        require(new == plain, f"greedy text is the same with k = {k}")
    new, stats = speculative_generate(target, target, prompt, 4, 30, temperature=0)
    require(new == plain and stats == {"proposed": 24, "accepted": 24, "target_calls": 6},
            "a perfect draft needs one target call for five tokens")

    mtp = MTPModule(target.cfg)
    ids = torch.randint(0, 50, (2, 16))
    total, main, extra = mtp_loss(target, mtp, ids, 0.3)
    plain_loss = F.cross_entropy(target(ids)[0][:, :-1].flatten(0, 1), ids[:, 1:].flatten())
    require(torch.allclose(main, plain_loss), "the main loss is the usual one")
    require(torch.allclose(total, main + 0.3 * extra), "the total loss")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "train", "lab"])
    parser.add_argument("--target")
    parser.add_argument("--draft")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--out", default="runs/draft.pt")
    parser.add_argument("--stories", type=int, default=50)
    parser.add_argument("--prompt", type=int, default=32, help="prompt length in tokens")
    parser.add_argument("--new", type=int, default=128)
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "train":
        train_model(args)
    elif not (args.target and args.draft):
        parser.error("lab needs --target and --draft")
    else:
        lab(args)
