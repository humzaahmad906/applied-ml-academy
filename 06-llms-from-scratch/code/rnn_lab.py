"""Lesson 6.34: recurrent networks and the LSTM. The experiments in this file have not been run yet.

python code/rnn_lab.py check       # the hand sums, and our cells against nn.RNN and nn.LSTM
python code/rnn_lab.py gradients   # how much of the gradient survives, by distance, before training
python code/rnn_lab.py recall      # remember the first symbol of a sequence, at growing distance
python code/rnn_lab.py stories     # RNN, LSTM and transformer on TinyStories, as in lesson 6.10
"""
import argparse
import logging
import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- the cells, from scratch

class RNN(nn.Module):
    """One layer. h_t = tanh(U x_t + W h_{t-1} + b)."""

    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.d_hidden = d_hidden
        self.U = nn.Linear(d_in, d_hidden)
        self.W = nn.Linear(d_hidden, d_hidden, bias=False)

    def forward(self, x, h=None):                       # x [B, T, d_in]
        if h is None:
            h = x.new_zeros(x.shape[0], self.d_hidden)
        states = []
        for t in range(x.shape[1]):
            h = torch.tanh(self.U(x[:, t]) + self.W(h))
            states.append(h)
        return torch.stack(states, dim=1), h


class LSTM(nn.Module):
    """One layer. The four rows of U and W are, in order: input gate, forget gate, new content, output gate."""

    def __init__(self, d_in, d_hidden, forget_bias=1.0):
        super().__init__()
        self.d_hidden = d_hidden
        self.U = nn.Linear(d_in, 4 * d_hidden)
        self.W = nn.Linear(d_hidden, 4 * d_hidden, bias=False)
        nn.init.zeros_(self.U.bias)
        with torch.no_grad():
            self.U.bias[d_hidden:2 * d_hidden] = forget_bias

    def forward(self, x, state=None):                   # x [B, T, d_in]
        if state is None:
            zero = x.new_zeros(x.shape[0], self.d_hidden)
            state = (zero, zero)
        h, c = state
        states = []
        for t in range(x.shape[1]):
            i, f, g, o = (self.U(x[:, t]) + self.W(h)).chunk(4, dim=-1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            states.append(h)
        return torch.stack(states, dim=1), (h, c)


def bahdanau(s, H, W, U, v):
    """One attention step. s [d] is the decoder state, H [n, d] the encoder states."""
    scores = torch.tanh(s @ W.T + H @ U.T) @ v          # one number per source word
    weights = scores.softmax(dim=-1)
    return weights @ H, weights


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


@torch.no_grad()
def copy_weights(ours, theirs):
    """Copy a one-layer nn.RNN or nn.LSTM into our class. PyTorch keeps two bias vectors and adds them."""
    ours.U.weight.copy_(theirs.weight_ih_l0)
    ours.W.weight.copy_(theirs.weight_hh_l0)
    ours.U.bias.copy_(theirs.bias_ih_l0 + theirs.bias_hh_l0)


def check():
    # The scalar RNN of section 3: w = 0.5, inputs 1, 0, 0
    x = torch.tensor([1.0, 0.0, 0.0], requires_grad=True)
    h = torch.tensor(0.0)
    for t in range(3):
        h = torch.tanh(0.5 * h + x[t])
    h.backward()
    require(abs(h.item() - 0.1797) < 1e-4, "h_3 of the scalar example")
    require(abs(x.grad[0].item() - 0.0882) < 1e-4, "gradient of h_3 with respect to x_1")

    H = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    eye = torch.eye(2)
    context, weights = bahdanau(torch.tensor([1.0, 0.0]), H, eye, eye, torch.tensor([2.0, -1.0]))
    require(torch.allclose(weights, torch.tensor([0.5623, 0.1751, 0.2626]), atol=1e-4), "attention weights")
    require(torch.allclose(context, torch.tensor([0.8249, 0.4377]), atol=1e-4), "attention context")

    torch.manual_seed(0)
    x = torch.randn(3, 20, 8)
    for ours, theirs in ((RNN(8, 16), nn.RNN(8, 16, batch_first=True)),
                         (LSTM(8, 16), nn.LSTM(8, 16, batch_first=True))):
        copy_weights(ours, theirs)
        whole = ours(x)[0]
        require(torch.allclose(whole, theirs(x)[0], atol=1e-6), f"same states as nn.{type(ours).__name__}")
        first, state = ours(x[:, :12])
        second, _ = ours(x[:, 12:], state)
        require(torch.allclose(torch.cat((first, second), dim=1), whole, atol=1e-6),
                "two pieces with the state carried over equal one piece")

    for kind, layers, width, _ in LANGUAGE_MODELS:
        model = RecurrentLM(kind, 4096, width, layers)
        n = sum(p.numel() for p in model.parameters())
        require(abs(n / 5_836_032 - 1) < 0.01, f"{kind} language model within 1% of the transformer: {n:,}")


# ---------------------------------------------------------------- experiment 1: gradients by distance

def make_layer(kind, d_in, d_hidden):
    """kind is 'rnn', or 'lstm:b' where b is the starting bias of the forget gate."""
    if kind == "rnn":
        return RNN(d_in, d_hidden)
    return LSTM(d_in, d_hidden, forget_bias=float(kind.split(":")[1]))


def gradients(length=101, d=64):
    distances = [0, 1, 2, 5, 10, 20, 50, 100]
    for kind in ("rnn", "lstm:0", "lstm:1", "lstm:3"):
        torch.manual_seed(0)
        layer = make_layer(kind, d, d)
        x = torch.randn(32, length, d, requires_grad=True)
        states, _ = layer(x)
        direction = torch.randn(d)
        (states[:, -1] @ direction).sum().backward()
        size = x.grad.norm(dim=-1).mean(dim=0).flip(0)              # size[k]: k steps before the end
        log.info("%-7s %s", kind, "  ".join(f"{k}: {size[k].item():.1e}" for k in distances))


# ---------------------------------------------------------------- experiment 2: remember one symbol

N_SYMBOLS = 8


def recall_batch(n, distance, gen):
    """First a symbol from 0 to 7, then `distance` filler tokens from 8 to 15. The label is the symbol."""
    symbol = torch.randint(0, N_SYMBOLS, (n, 1), generator=gen)
    filler = torch.randint(N_SYMBOLS, 2 * N_SYMBOLS, (n, distance), generator=gen)
    return torch.cat((symbol, filler), dim=1), symbol[:, 0]


class Recaller(nn.Module):
    def __init__(self, kind, d=64):
        super().__init__()
        self.embed = nn.Embedding(2 * N_SYMBOLS, d)
        self.layer = make_layer(kind, d, d)
        self.head = nn.Linear(d, N_SYMBOLS)

    def forward(self, ids):
        return self.head(self.layer(self.embed(ids))[0][:, -1])


def recall(distances, steps, lr, seeds):
    for distance in distances:
        for kind in ("rnn", "lstm:0", "lstm:1"):
            scores = []
            for seed in range(seeds):
                torch.manual_seed(seed)
                model, gen = Recaller(kind), torch.Generator().manual_seed(1000 + seed)
                opt = torch.optim.AdamW(model.parameters(), lr=lr)
                for _ in range(steps):
                    ids, label = recall_batch(64, distance, gen)
                    loss = F.cross_entropy(model(ids), label)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                ids, label = recall_batch(2000, distance, torch.Generator().manual_seed(999_999))
                with torch.no_grad():
                    scores.append((model(ids).argmax(-1) == label).float().mean().item())
            log.info("distance %3d  %-7s accuracy per seed: %s", distance, kind,
                     "  ".join(f"{s:.3f}" for s in scores))


# ---------------------------------------------------------------- experiment 3: a language model

# kind, layers, width, learning rate. The widths give the parameter count of the 6.11 transformer.
LANGUAGE_MODELS = (("rnn", 2, 800, 1e-3), ("lstm", 2, 489, 1e-3))


class RecurrentLM(nn.Module):
    """Same interface as TinyLM: (logits, state). Uses the fast PyTorch layers, which `check` compares with ours."""

    def __init__(self, kind, vocab_size, width, layers, ctx=256):
        super().__init__()
        self.cfg = SimpleNamespace(vocab_size=vocab_size, d_model=width, n_layers=layers, ctx=ctx)
        self.embed = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.embed.weight, std=0.02)
        layer = {"rnn": nn.RNN, "lstm": nn.LSTM}[kind]
        self.layers = layer(width, width, num_layers=layers, batch_first=True)
        if kind == "lstm":
            with torch.no_grad():
                for k in range(layers):
                    getattr(self.layers, f"bias_hh_l{k}")[width:2 * width] = 0.0
                    getattr(self.layers, f"bias_ih_l{k}")[width:2 * width] = 1.0

    def forward(self, ids, cache=None, start_pos=0):
        """start_pos is ignored: a recurrent network needs no positions. cache is its state."""
        # On some CPUs the oneDNN LSTM fails for a batch of one without gradients, so it is switched off there
        with torch.backends.mkldnn.flags(enabled=not ids.is_cpu):
            states, new = self.layers(self.embed(ids), None if cache is None or len(cache) == 0 else cache)
        return states @ self.embed.weight.T, new


def stories(args):
    """The same tokens, data and loop as lesson 6.10 (train_lab.py), for three kinds of model."""
    from bigram_lab import ALPHAS, bigram_perplexity
    from block_lab import Config, TinyLM
    from train_lab import evaluate, load_ids, load_tokenizer, train

    vocab, _ = load_tokenizer(args.data_dir)
    train_ids = load_ids(args.data_dir, "train", args.train_mb)
    val_ids = load_ids(args.data_dir, "valid", 5)
    windows = min(1024, (len(val_ids) - 1) // 256)
    scored = val_ids[:windows * 256 + 1].tolist()                       # the tokens every model is scored on
    ids, cut = train_ids.tolist(), int(0.95 * len(train_ids))           # alpha is chosen on training ids
    alpha = min(ALPHAS, key=lambda a: bigram_perplexity(ids[:cut], ids[cut:], len(vocab), a))
    log.info("bigram loss %.4f, alpha %s", math.log(bigram_perplexity(ids, scored, len(vocab), alpha)), alpha)

    makers = {kind: (lambda k=kind, n=layers, w=width: RecurrentLM(k, len(vocab), w, n), rate)
              for kind, layers, width, rate in LANGUAGE_MODELS}
    makers["transformer"] = (lambda: TinyLM(Config(vocab_size=len(vocab))), 1e-3)
    for name, (make, rate) in makers.items():
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            model = make()
            out = train(model, train_ids, val_ids, steps=args.steps, batch_size=args.batch,
                        lr=args.lr or rate, warmup=100, seed=seed)
            log.info("%-11s seed %d  parameters %s  validation loss %.4f  seconds %.0f", name, seed,
                     f"{sum(p.numel() for p in model.parameters()):,}",
                     evaluate(model, val_ids, args.batch, windows), out["seconds"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["check", "gradients", "recall", "stories"])
    parser.add_argument("--distances", type=int, nargs="+", default=[5, 20, 50, 100])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, help="recall: default 0.001. stories: default per model")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--train-mb", type=int, default=50)
    args = parser.parse_args()
    if args.what == "check":
        check()
    elif args.what == "gradients":
        gradients()
    elif args.what == "recall":
        recall(args.distances, args.steps, args.lr or 1e-3, args.seeds)
    else:
        stories(args)
