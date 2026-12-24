"""Lesson 6.40: looking inside a model. "check" was tried on a laptop CPU.

The three experiments were tried only as short toy runs on one seed, to see that they work. Not run in full yet.
Everything is trained here in minutes on made-up data, so the right answer is known. Nothing is downloaded.

python code/probe_lab.py check    # the hand sums of the lesson
python code/probe_lab.py probe    # probes and their control task, on a trained and on an untrained model
python code/probe_lab.py patch    # logit lens, then patching of every head, on a model that copies (--distance fixed)
python code/probe_lab.py sae      # a sparse autoencoder on data whose true features are known, with a random baseline
"""
import argparse
import logging
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

from block_lab import Config, TinyLM

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- reading a model

@torch.no_grad()
def streams(model, ids):
    """The residual stream after the embedding and after every block: a list of [B, T, d]."""
    kept = []
    hooks = [model.blocks[0].register_forward_pre_hook(lambda m, inp: kept.append(inp[0]))]
    hooks += [b.register_forward_hook(lambda m, inp, out: kept.append(out[0])) for b in model.blocks]
    try:
        model(ids)
    finally:
        for hook in hooks:
            hook.remove()
    return kept


@torch.no_grad()
def logit_lens(model, ids):
    """At every depth, the scores the model would give if it stopped there."""
    return [model.head(model.final_norm(x)) for x in streams(model, ids)]


def train_lm(model, batch_fn, steps, lr, device):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        for group in opt.param_groups:                                         # warm up, then fall to zero
            group["lr"] = lr * min((step + 1) / 100, 1 - step / steps)
        ids, labels = (t.to(device) for t in batch_fn(64))
        loss = F.cross_entropy(model(ids)[0].flatten(0, 1), labels.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model.eval()


# ---------------------------------------------------------------- 1. probes and the control task

WORDS, CLASSES = 256, 4


class Grammar:
    """Every word has a hidden class. After class c comes class c + 1 with chance 0.85, else any class."""

    def __init__(self, seed):
        self.gen = torch.Generator().manual_seed(seed)
        self.word_class = torch.randperm(WORDS, generator=self.gen) % CLASSES
        self.control = torch.randperm(WORDS, generator=self.gen) % CLASSES     # a random label for every word
        self.members = torch.stack([(self.word_class == c).nonzero().flatten() for c in range(CLASSES)])

    def text(self, batch, length):
        c = torch.randint(0, CLASSES, (batch,), generator=self.gen)
        out = []
        for _ in range(length):
            pick = torch.randint(0, WORDS // CLASSES, (batch,), generator=self.gen)
            out.append(self.members[c, pick])
            free = torch.randint(0, CLASSES, (batch,), generator=self.gen)
            c = torch.where(torch.rand(batch, generator=self.gen) < 0.85, (c + 1) % CLASSES, free)
        return torch.stack(out, dim=1)

    def batch(self, size):
        ids = self.text(size, 33)
        return ids[:, :-1], ids[:, 1:]


def train_probe(x, y, x_test, y_test, hidden=0, steps=500):
    """A linear probe, or a small network with one hidden layer. Returns the share right on new text."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    x, x_test = (x - mean) / std, (x_test - mean) / std
    d = x.shape[1]
    net = nn.Linear(d, CLASSES) if not hidden else nn.Sequential(nn.Linear(d, hidden), nn.ReLU(),
                                                                 nn.Linear(hidden, CLASSES))
    net.to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (net(x_test).argmax(-1) == y_test).float().mean().item()


def probe(steps, seeds, device):
    cfg = Config(vocab_size=WORDS, n_layers=2, d_model=64, n_heads=4, n_kv_heads=4, ctx=32, norm="rms",
                 ffn="swiglu", pos="rope")
    for seed in range(seeds):
        torch.manual_seed(seed)
        grammar, model = Grammar(seed), TinyLM(cfg).to(device).eval()
        for name in ("untrained", "trained"):
            if name == "trained":
                train_lm(model, grammar.batch, steps, 3e-3, device)
            ids, new = grammar.text(128, 32), grammar.text(128, 32)
            for depth, (x, x_new) in enumerate(zip(streams(model, ids.to(device)), streams(model, new.to(device)))):
                for hidden in (0, 256):
                    real, fake = (train_probe(x.flatten(0, 1), table[ids].flatten().to(device), x_new.flatten(0, 1),
                                              table[new].flatten().to(device), hidden)
                                  for table in (grammar.word_class, grammar.control))
                    log.info("seed %d  %-9s depth %d  %-6s class %.3f  control %.3f  selectivity %+.3f", seed, name,
                             depth, "MLP" if hidden else "linear", real, fake, real - fake)


# ---------------------------------------------------------------- 2. logit lens and activation patching

SYMBOLS, COPY = 64, 16


def repeat_batch(batch, gen, shortest=COPY):
    """Different random symbols, repeated after `shortest` to COPY places. Labels only where the answer can be known.

    The last output is a symbol per row that does not occur in it."""
    order = torch.rand(batch, SYMBOLS, generator=gen).argsort(dim=1)
    period = torch.randint(shortest, COPY + 1, (batch, 1), generator=gen)
    ids = order.gather(1, torch.arange(2 * COPY) % period)
    labels = ids[:, 1:].masked_fill(torch.arange(1, 2 * COPY) < period + 1, -100)
    return ids[:, :-1], labels, order[:, COPY]


@contextmanager
def head_inputs(model, keep=None, replace=None):
    """The outputs of all heads sit side by side in the input of attn.out. Store them, or replace one head."""
    def make(layer):
        def hook(module, inputs):
            z = inputs[0]
            if keep is not None:
                keep[layer] = z.detach()
            if replace is not None and replace[0] == layer:
                _, head, source = replace
                size = model.cfg.d_head
                z = z.clone()
                z[..., head * size:(head + 1) * size] = source[layer][..., head * size:(head + 1) * size]
                return (z,)
        return hook
    hooks = [b.attn.out.register_forward_pre_hook(make(i)) for i, b in enumerate(model.blocks)]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


@torch.no_grad()
def answer_score(model, ids, at, answer):
    """How far the right answer stands above the average symbol at position `at`."""
    logits = model(ids)[0][:, at]
    return (logits.gather(1, answer[:, None])[:, 0] - logits.mean(-1)).mean().item()


def share(patched, start, goal):
    """0: the patch changed nothing. 1: the patch alone moved the score all the way."""
    return (patched - start) / (goal - start)


def patch(steps, seeds, device, distance):
    cfg = Config(vocab_size=SYMBOLS, n_layers=2, d_model=64, n_heads=4, n_kv_heads=4, ctx=2 * COPY, norm="rms",
                 ffn="swiglu", pos="rope")
    shortest = COPY if distance == "fixed" else COPY // 2
    for seed in range(seeds):
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(1000 + seed)
        model = train_lm(TinyLM(cfg), lambda size: repeat_batch(size, gen, shortest)[:2], steps, 3e-3, device)
        ids, labels, unused = (t.to(device) for t in repeat_batch(256, torch.Generator().manual_seed(999_999)))
        for depth, logits in enumerate(logit_lens(model, ids)):
            right = (logits.argmax(-1) == labels)[:, COPY:].float().mean().item()
            log.info("seed %d  lens at depth %d: share right %.3f", seed, depth, right)

        j = COPY // 2                                                          # the answer is symbol j
        at, answer = COPY + j - 1, ids[:, j]
        for name, place in (("answer", j), ("address", j - 1)):                # what we change in the first copy
            bad = ids.clone()
            bad[:, place] = unused
            good_heads, bad_heads = {}, {}
            with head_inputs(model, keep=good_heads):
                good_score = answer_score(model, ids, at, answer)
            with head_inputs(model, keep=bad_heads):
                bad_score = answer_score(model, bad, at, answer)
            log.info("seed %d  %s changed: score %.2f clean, %.2f changed", seed, name, good_score, bad_score)
            if abs(good_score - bad_score) < 1:
                log.info("    almost no difference: this change does not reach the answer, so no share is shown")
                continue
            for layer in range(cfg.n_layers):
                for head in range(cfg.n_heads):
                    with head_inputs(model, replace=(layer, head, good_heads)):
                        restored = share(answer_score(model, bad, at, answer), bad_score, good_score)
                    with head_inputs(model, replace=(layer, head, bad_heads)):
                        broken = share(answer_score(model, ids, at, answer), good_score, bad_score)
                    log.info("    layer %d head %d  restores %+.2f  breaks %+.2f", layer + 1, head, restored, broken)


# ---------------------------------------------------------------- 3. a sparse autoencoder with known truth

class SAE(nn.Module):
    def __init__(self, d, width):
        super().__init__()
        self.dec = nn.Parameter(F.normalize(torch.randn(width, d), dim=-1))
        self.enc = nn.Parameter(self.dec.detach().clone())
        self.bias, self.centre = nn.Parameter(torch.zeros(width)), nn.Parameter(torch.zeros(d))

    def forward(self, x):
        code = F.relu((x - self.centre) @ self.enc.T + self.bias)
        return code @ F.normalize(self.dec, dim=-1) + self.centre, code        # length 1, or the penalty is cheated


def feature_data(n, truth, rate, gen):
    """Each feature is on with its own chance, with a strength between 0.5 and 1.5. x is the sum."""
    on = torch.rand(n, len(truth), generator=gen) < rate
    return (on * (0.5 + torch.rand(n, len(truth), generator=gen))) @ truth


def sae(steps, penalty, seeds, d=32, features=128):
    for seed in range(seeds):
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        truth = F.normalize(torch.randn(features, d, generator=gen), dim=-1)
        rate = torch.logspace(-1, -2.5, features)                              # common features first, rare ones last
        test = feature_data(20_000, truth, rate, torch.Generator().manual_seed(999_999))
        for name in ("trained", "random directions"):
            model = SAE(d, 2 * features)
            model.dec.requires_grad_(name == "trained")
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=2e-3)
            for _ in range(steps):
                x = feature_data(1024, truth, rate, gen)
                back, code = model(x)
                loss = ((back - x) ** 2).sum(-1).mean() + penalty * code.sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                back, code = model(test)
                explained = 1 - ((back - test) ** 2).sum() / ((test - test.mean(0)) ** 2).sum()
                used = (code > 0).float().mean(0) > 0
                match = (truth @ F.normalize(model.dec, dim=-1)[used].T).max(dim=1).values
                half = features // 2
                log.info("seed %d  %-17s explained %.3f  active per input %.1f  dead %.2f  "
                         "found: common %.2f  rare %.2f", seed, name, explained, (code > 0).float().sum(-1).mean(),
                         1 - used.float().mean(), (match[:half] > 0.9).float().mean(),
                         (match[half:] > 0.9).float().mean())


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


def close(a, b, tol=1e-3):
    return abs(float(a) - b) < tol


def check():
    unembed = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])             # Paris, France, the
    writes = torch.tensor([[-0.5, -1.0], [1.0, 2.5], [2.5, -1.0]])             # embedding, block 1, block 2
    guesses = (writes.cumsum(0) @ unembed.T).argmax(-1).tolist()
    require(guesses == [2, 1, 0], "the lens reads: the, France, Paris")
    parts = writes @ (unembed[0] - unembed[1])
    require(torch.allclose(parts, torch.tensor([0.5, -1.5, 3.5])) and close(parts.sum(), 2.5), "parts add to 2.5")

    weights, values = torch.tensor([0.9, 0.1]), torch.tensor([0.1, 5.0])
    require(close(weights @ values, 0.59), "the token with weight 0.1 gives 0.50 of 0.59")
    require(close(share(1.5, -3, 3), 0.75) and close(share(-2.4, -3, 3), 0.1), "patches restore 75% and 10%")
    require(share(max(1, 0), 0, 1) == 1 and share(max(0, 1), 1, 0) == 0, "OR: restores all, breaks nothing")
    require(share(min(1, 0), 0, 1) == 0 and share(min(0, 1), 1, 0) == 1, "AND: restores nothing, breaks all")

    f = torch.tensor([[1.0, 0.0], [-0.5, 0.75 ** 0.5], [-0.5, -(0.75 ** 0.5)]])
    require(torch.allclose((f @ f.T).relu(), torch.eye(3), atol=1e-6), "three features in two dimensions, one on")
    require(torch.allclose((f @ (f[1] + f[2])).relu(), torch.tensor([0.0, 0.5, 0.5])), "two on: both read as 0.5")
    plain_axes = torch.cat((torch.eye(2), -torch.eye(2)))
    require(close((plain_axes @ f[1]).relu().sum(), 1.366), "the true feature costs 1, the plain axes 1.366")

    torch.manual_seed(0)
    model = TinyLM(Config(vocab_size=50, n_layers=2, d_model=32, n_heads=4, n_kv_heads=4, ctx=20)).eval()
    ids, other = torch.randint(0, 50, (2, 3, 20))
    require(torch.allclose(logit_lens(model, ids)[-1], model(ids)[0]), "the lens after the last block is the model")
    own = {}
    with head_inputs(model, keep=own), torch.no_grad():
        plain = model(ids)[0]
    with head_inputs(model, replace=(1, 2, own)), torch.no_grad():
        require(torch.allclose(model(ids)[0], plain), "patching a head with its own output changes nothing")
        require(not torch.allclose(model(other)[0], model(ids)[0]), "patching one head does not copy the whole run")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["check", "probe", "patch", "sae"])
    parser.add_argument("--distance", choices=["fixed", "varied"], default="varied", help="patch only")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--penalty", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.what == "check":
        check()
    elif args.what == "probe":
        probe(args.steps, args.seeds, args.device)
    elif args.what == "patch":
        patch(args.steps, args.seeds, args.device, args.distance)
    else:
        sae(args.steps, args.penalty, args.seeds)
