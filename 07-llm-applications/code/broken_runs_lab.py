"""One healthy training run and five broken ones. This script has not been run yet, so lesson 7.32 quotes no results from it.

python code/broken_runs_lab.py check      the small sums of the lesson, checked with PyTorch (seconds)
python code/broken_runs_lab.py            check, six training runs, the report and the plot images/16-six-runs.svg
                                     Runs saved in results/broken_runs/ are reused. Delete them to train again.
python code/broken_runs_lab.py report     the tables and the plot, from the saved runs

The task, the model and the scoring come from lesson 7.29, the training loop from lora_lab.py.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bm25_lab import bootstrap_diff
from lora_lab import collate, fit, load_model, split_rows
from sft_data_lab import BATCH, IGNORE, LR, encode, generate, get_tokenizer, labels_for, score, to_messages

HERE = Path(__file__).parent
RUNS = HERE / "results" / "broken_runs"
EVERY = 25                              # steps between two looks at the held-out rows

#        name              rate      passes  mask?  end token?  rows
ARMS = {"healthy":        (LR,       2,      True,  True,  "train"),
        "rate too high":  (100 * LR, 2,      True,  True,  "train"),
        "no mask":        (LR,       2,      False, True,  "train"),
        "leaked":         (LR,       2,      True,  True,  "leaked"),
        "many passes":    (LR,       20,     True,  True,  "tenth"),     # a tenth of the rows, ten times the passes
        "end token lost": (LR,       2,      True,  False, "train")}


# ---------- 1. Small sums ----------
def descend(rate, curve=4.0, w=1.0, steps=3):
    """Gradient descent on the loss curve * w^2 / 2. The gradient is curve * w."""
    losses = [curve * w * w / 2]
    for _ in range(steps):
        w -= rate * curve * w
        losses.append(curve * w * w / 2)
    return losses


def best_step(losses, patience=3):
    """The look with the lowest held-out loss, stopping after `patience` looks without a new best."""
    best = 0
    for i, value in enumerate(losses):
        if value < losses[best]:
            best = i
        elif i - best >= patience:
            break
    return best


def check():
    assert np.allclose(descend(0.1), [2, 0.72, 0.2592, 0.093312])
    assert np.allclose(descend(0.6), [2, 3.92, 7.6832, 15.059072])

    w = torch.nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))       # Adam's first step ignores the size of the gradient
    w.grad = torch.tensor([100.0, 0.01, -3.0])
    torch.optim.AdamW([w], lr=0.1, weight_decay=0.0).step()
    assert torch.allclose(w.detach(), torch.tensor([0.9, 0.9, 1.1]), atol=1e-4)

    torch.manual_seed(0)                                         # accumulation: weigh by tokens, not by batches
    x, y = torch.randn(100, 8), torch.randint(0, 5, (100,))
    layer = torch.nn.Linear(8, 5)
    grad = lambda loss: torch.autograd.grad(loss, layer.weight)[0]
    whole = grad(F.cross_entropy(layer(x), y))
    parts = [(x[:10], y[:10]), (x[10:], y[10:])]
    by_tokens = sum(grad(F.cross_entropy(layer(a), b, reduction="sum") / len(x)) for a, b in parts)
    by_batches = sum(grad(F.cross_entropy(layer(a), b) / len(parts)) for a, b in parts)
    assert torch.allclose(by_tokens, whole, atol=1e-6) and not torch.allclose(by_batches, whole, atol=1e-3)

    assert best_step([1.0, 0.6, 0.5, 0.55, 0.52, 0.6, 0.4]) == 2
    print("small sums: all agree")


# ---------- 2. Rows and labels ----------
def rows_for(which, train, val):
    if which == "leaked":
        return val + train[len(val):]                           # every held-out row is now a training row
    if which == "tenth":
        return random.Random(0).sample(train, len(train) // 10)
    return train


def encode_rows(rows, tok, mask=True, keep_end=True):
    return [(e["input_ids"], labels_for(e, tok, mask, keep_end))
            for e in (encode(to_messages(r), tok) for r in rows)]


# ---------- 3. Looking at the held-out rows ----------
def look(model, own, fair, end_id):
    """Held-out loss in three ways: as this run counts it, on the answers with their end token, on the end token only."""
    model.eval()
    total = np.zeros((3, 2))
    with torch.no_grad():
        for i in range(0, len(own), BATCH):
            a, b = collate(own[i:i + BATCH]), collate(fair[i:i + BATCH])
            logits = model(input_ids=a["input_ids"], attention_mask=a["attention_mask"]).logits[:, :-1].float()
            each = F.cross_entropy(logits.transpose(1, 2), a["input_ids"][:, 1:], reduction="none")
            y_own, y_fair = a["labels"][:, 1:], b["labels"][:, 1:]
            for k, use in enumerate((y_own != IGNORE, y_fair != IGNORE, y_fair == end_id)):
                total[k] += (each * use).sum().item(), use.sum().item()
    return (total[:, 0] / total[:, 1]).tolist()


def run(name):
    path = RUNS / f"{name.replace(' ', '-')}.json"
    if path.exists():
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    rate, passes, mask, keep_end, which = ARMS[name]
    train, val, test = split_rows()
    tok = get_tokenizer()
    own, fair = encode_rows(val, tok, mask, keep_end), encode_rows(val, tok)
    looks = []

    def watch(step, model):
        if step % EVERY == 0 or step == steps:
            looks.append([step, *look(model, own, fair, tok.eos_token_id)])

    items = encode_rows(rows_for(which, train, val), tok, mask, keep_end)
    steps = passes * len(items) // BATCH
    model = load_model()
    losses, seconds = fit(model, items, rate, epochs=passes, watch=watch)
    path.write_text(json.dumps({
        "losses": losses, "seconds": seconds, "looks": looks,
        "heldout": score(generate(model, tok, val), val).tolist(),
        "fresh": score(generate(model, tok, test), test).tolist()}))
    print(f"{name}: {len(losses)} steps in {seconds:.0f} s", flush=True)


# ---------- 4. The report and the plot ----------
def saved():
    return {name: json.loads((RUNS / f"{name.replace(' ', '-')}.json").read_text()) for name in ARMS}


def report():
    runs = saved()
    print("--- One seed per run. Ranges cover the choice of questions, not the luck of training.")
    healthy = np.array(runs["healthy"]["fresh"])[:, 0]
    for name, r in runs.items():
        looks, fresh, held = np.array(r["looks"]), np.array(r["fresh"]), np.array(r["heldout"])
        d, lo, hi = bootstrap_diff(healthy, fresh[:, 0])
        print(f"\n{name}\n  training loss {np.mean(r['losses'][:10]):.3f} -> {np.mean(r['losses'][-10:]):.3f}")
        for k, label in ((1, "held-out, counted as in training"), (2, "held-out, answer and end token"), (3, "held-out, end token only")):
            print(f"  {label:<33} {looks[0, k]:.3f} -> {looks[-1, k]:.3f}  "
                  f"(best look at step {int(looks[best_step(looks[:, k].tolist()), 0])})")
        print(f"  correct: held-out rows {held[:, 0].mean():.1%}, fresh rows {fresh[:, 0].mean():.1%}, "
              f"against healthy {d:+.3f} ({lo:+.3f} to {hi:+.3f})")
        print(f"  fresh rows: starts right {fresh[:, 1].mean():.1%}, stopped by itself {fresh[:, 2].mean():.1%}")


def plot():
    import matplotlib
    matplotlib.use("svg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, (name, r) in zip(axes.flat, saved().items()):
        smooth = np.convolve(r["losses"], np.ones(10) / 10, mode="valid")
        looks = np.array(r["looks"])
        ax.plot(np.arange(len(smooth)) + 9, smooth, color="#9aa1a8", label="training (mean of 10 steps)")
        ax.plot(looks[:, 0], looks[:, 1], color="#2f6f9f", label="held-out, counted as in training")
        ax.plot(looks[:, 0], looks[:, 2], color="#c0504d", ls="--", label="held-out, answer and end token")
        ax.set_yscale("log")
        ax.set_title(f"{name}: {np.array(r['fresh'])[:, 0].mean():.0%} correct", fontsize=10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("step")
    for ax in axes[:, 0]:
        ax.set_ylabel("loss (log scale)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(HERE.parent / "images" / "16-six-runs.svg")


def main():
    args = sys.argv[1:]
    if not args or args[0] == "check":
        check()
    if not args:
        for name in ARMS:
            run(name)
    if not args or args[0] == "report":
        report()
        plot()


if __name__ == "__main__":
    main()
