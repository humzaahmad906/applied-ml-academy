"""LoRA from scratch. This script has not been run yet, so lesson 7.31 quotes no results from it.

python code/lora_lab.py check      the layer against hand-worked gradients, a merge, and the peft library (seconds)
python code/lora_lab.py count      the parameter counts (downloads the model config only)
python code/lora_lab.py            check, count, 16 training runs, the SVD of a full update, and the report.
                              Runs saved in results/lora_runs/ are reused. Delete them to train again.
python code/lora_lab.py report     the tables, from the saved runs

The data, the prompt format and the scoring come from lesson 7.30 (sft_data_lab.py).
"""
import copy
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bm25_lab import bootstrap_diff
from sft_data_lab import (BATCH, EPOCHS, IGNORE, MODEL, columns, device, encode, generate, get_tokenizer,
                          load_rows, score, to_messages)

RUNS = Path(__file__).parent / "results" / "lora_runs"
RANKS = (1, 4, 16, 64)
ALPHA = 16
N_VAL = 200
LORA_RATES = (3e-4, 1e-3, 3e-3)         # three tries each, picked on the validation rows
FULL_RATES = (3e-5, 1e-4, 3e-4)


# ---------- 1. The layer ----------
class LoRALinear(nn.Module):
    """A frozen linear layer plus a small trainable correction: Wx + (alpha / r) B(Ax)."""
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / r
        where = {"device": base.weight.device, "dtype": torch.float32}
        self.A = nn.Parameter(torch.empty(r, base.in_features, **where))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, **where))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))    # the same start as peft

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

    def delta(self):
        return self.scale * self.B @ self.A


def linear_layers(model):
    """Every linear layer except the output head, which shares its weights with the embedding in this model."""
    return [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and not n.endswith("lm_head")]


def replace(model, name, new):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent), child, new)


def add_lora(model, r, alpha):
    names = linear_layers(model)
    model.requires_grad_(False)
    for name in names:
        replace(model, name, LoRALinear(model.get_submodule(name), r, alpha))
    return model


def merge(model):
    """Add each correction into its frozen matrix, and put the plain layer back."""
    for name in [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]:
        layer = model.get_submodule(name)
        with torch.no_grad():
            layer.base.weight += layer.delta()
        replace(model, name, layer.base)
    return model


# ---------- 2. Checks ----------
def check_by_hand():
    """The 2 x 2 example of the lesson: gradients, one step, and the second gradient of A."""
    layer = LoRALinear(nn.Linear(2, 2, bias=False), r=1, alpha=2)
    layer.base.weight.data = torch.eye(2)
    layer.A.data = torch.tensor([[1., 2.]])
    x, y = torch.tensor([1., 1.]), torch.tensor([2., 0.])
    loss = lambda: 0.5 * ((layer(x) - y) ** 2).sum()

    first = loss()
    first.backward()
    assert torch.allclose(layer.B.grad, torch.tensor([[-6.], [6.]]))
    assert torch.all(layer.A.grad == 0)
    with torch.no_grad():
        layer.B -= 0.02 * layer.B.grad
    layer.zero_grad()
    second = loss()
    second.backward()
    assert abs(first.item() - 1) < 1e-6 and abs(second.item() - 0.0784) < 1e-6
    assert torch.allclose(layer.A.grad, torch.tensor([[-0.1344, -0.1344]]), atol=1e-6)
    print("by hand: gradients and losses agree")


def check_merge():
    torch.manual_seed(0)
    model = add_lora(nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)), r=2, alpha=4)
    for m in model:
        if isinstance(m, LoRALinear):
            nn.init.normal_(m.B)
    x = torch.randn(5, 8)
    before = model(x)
    assert torch.allclose(before, merge(model)(x), atol=1e-5)
    print("merge: same output before and after")


def check_peft():
    """Same start, same data, same optimizer: our layer and peft must stay together for 20 steps."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    plain = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    ours = add_lora(copy.deepcopy(plain), r=4, alpha=8)
    theirs = get_peft_model(copy.deepcopy(plain), LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                                                             target_modules=["0", "2"], bias="none"))
    for i in (0, 2):
        with torch.no_grad():
            theirs.base_model.model[i].lora_A["default"].weight.copy_(ours[i].A)
    count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert count(ours) == count(theirs) == 4 * (8 + 16) + 4 * (16 + 4)
    x, y = torch.randn(32, 8), torch.randn(32, 4)
    steps = [torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
             for m in (ours, theirs)]
    gap = 0.0
    for _ in range(20):
        for m, opt in zip((ours, theirs), steps):
            opt.zero_grad()
            ((m(x) - y) ** 2).mean().backward()
            opt.step()
        gap = max(gap, (ours(x) - theirs(x)).abs().max().item())
    assert gap < 1e-4, f"largest gap from peft: {gap}"
    print(f"peft: largest gap in any output over 20 steps {gap:.1e}")


def check():
    check_by_hand()
    check_merge()
    check_peft()


def count():
    from transformers import AutoConfig, AutoModelForCausalLM
    for name in (MODEL, "Qwen/Qwen2.5-7B-Instruct"):
        with torch.device("meta"):              # shapes only, no weights
            model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name))
            total = sum(p.numel() for p in model.parameters())
            print(f"--- {name}: {total:,} parameters")
            for r in RANKS:
                n = sum(r * (m.in_features + m.out_features)
                        for m in (model.get_submodule(k) for k in linear_layers(model)))
                print(f"rank {r:>2}: {n:>11,} trainable ({n / total:.2%})")


# ---------- 3. Training ----------
def split_rows(seed=0):
    """Training, validation and test rows. No two of them share a set of column names."""
    clean, _, test = load_rows()
    groups = defaultdict(list)
    for r in clean:
        groups[columns(r)].append(r)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    val = []
    while len(val) < N_VAL:
        val += groups.pop(keys.pop())
    return [r for k in keys for r in groups[k]], val, test


def collate(batch, pad_id=0):
    """Padding is hidden by the attention mask and skipped by the labels, so any id will do."""
    width = -(-max(len(x) for x, _ in batch) // 64) * 64        # few different widths, or Mac memory keeps growing
    pad = lambda rows, value: torch.tensor([r + [value] * (width - len(r)) for r in rows], device=device())
    return {"input_ids": pad([x for x, _ in batch], pad_id), "labels": pad([y for _, y in batch], IGNORE),
            "attention_mask": pad([[1] * len(x) for x, _ in batch], 0)}


def fit(model, items, lr, epochs=EPOCHS, seed=0, warmup=10, watch=None):
    """Train the parameters that ask for a gradient. Returns the loss of every step, and the seconds."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    order = [i for _ in range(epochs) for i in rng.sample(range(len(items)), len(items))]
    steps = len(order) // BATCH
    losses, seconds = [], 0.0
    for step in range(steps):
        if watch:
            watch(step, model)
        start = time.time()
        model.train()
        for group in opt.param_groups:          # warm-up, then a straight line down to zero
            group["lr"] = lr * min((step + 1) / max(warmup, 1), (steps - step) / steps)
        loss = model(**collate([items[i] for i in order[step * BATCH:(step + 1) * BATCH]])).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
        seconds += time.time() - start
        if step % 20 == 0 and device() == "mps":
            torch.mps.empty_cache()
    if watch:
        watch(steps, model)
    return losses, seconds


def load_model():
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device())


def run(rank, lr):
    """One training run. rank 0 means a full fine-tune."""
    path = RUNS / f"rank{rank}-lr{lr:g}.json"
    if path.exists():
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    train, val, test = split_rows()
    tok = get_tokenizer()
    items = [(e["input_ids"], e["labels"]) for e in (encode(to_messages(r), tok) for r in train)]
    torch.manual_seed(0)                        # the random start of A
    model = load_model()
    if rank:
        add_lora(model, rank, ALPHA)
    losses, seconds = fit(model, items, lr)
    path.write_text(json.dumps({
        "losses": losses, "seconds": seconds,
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "val": score(generate(model, tok, val), val)[:, 0].tolist(),
        "test": score(generate(model, tok, test), test)[:, 0].tolist()}))
    print(f"rank {rank or 'full'}, rate {lr:g}: {seconds:.0f} s", flush=True)


def best(rank):
    """The run with the best validation score. The test score is not looked at here."""
    runs = [(lr, json.loads((RUNS / f"rank{rank}-lr{lr:g}.json").read_text()))
            for lr in (LORA_RATES if rank else FULL_RATES)]
    return max(runs, key=lambda x: np.mean(x[1]["val"]))


# ---------- 4. The real rank of a full update ----------
def rank_for(s, share):
    """How many singular values are needed to keep this share of the squared size?"""
    kept = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(kept, share) + 1)


def full_update():
    """Train everything, take the change of each matrix apart with SVD, cut it to rank r, and test again."""
    path = RUNS / "full_update.json"
    if path.exists():
        return
    lr, _ = best(0)
    train, _, test = split_rows()
    tok = get_tokenizer()
    items = [(e["input_ids"], e["labels"]) for e in (encode(to_messages(r), tok) for r in train)]
    model = load_model()
    names = linear_layers(model)
    old = {n: model.get_submodule(n).weight.detach().cpu().clone() for n in names}
    fit(model, items, lr)
    rng = torch.Generator().manual_seed(0)
    parts, ranks = {}, {}
    for n in names:
        change = model.get_submodule(n).weight.detach().cpu() - old[n]
        parts[n] = torch.linalg.svd(change, full_matrices=False)
        noise = torch.linalg.svdvals(torch.randn(change.shape, generator=rng))
        ranks[n] = {"shape": list(change.shape),
                    "update": [rank_for(parts[n][1].numpy(), q) for q in (0.5, 0.9, 0.99)],
                    "noise": [rank_for(noise.numpy(), q) for q in (0.5, 0.9, 0.99)]}
    cut = {}
    for r in (0, *RANKS, 576):                  # 576 keeps everything, 0 keeps only the embedding and norm changes
        with torch.no_grad():
            for n, (u, s, vt) in parts.items():
                model.get_submodule(n).weight.copy_(old[n] + (u[:, :r] * s[:r]) @ vt[:r])
        cut[r] = score(generate(model, tok, test), test)[:, 0].tolist()
    path.write_text(json.dumps({"ranks": ranks, "cut": cut}))


# ---------- 5. The report ----------
def report():
    print("--- One seed per run. The learning rate was picked on the validation rows, out of three.")
    print("    Ranges cover the choice of test questions, not the luck of training.")
    full = np.array(best(0)[1]["test"])
    for rank in (0, *RANKS):
        lr, r = best(rank)
        t = np.array(r["test"])
        d, lo, hi = bootstrap_diff(full, t)
        print(f"rank {rank or 'full':>4}  rate {lr:g}  trainable {r['trainable']:>11,}  {r['seconds']:>5.0f} s  "
              f"validation {np.mean(r['val']):.1%}  test {t.mean():.1%}  against full {d:+.3f} ({lo:+.3f} to {hi:+.3f})")
    print("\n--- All tries, validation score")
    for rank in (0, *RANKS):
        for lr in (LORA_RATES if rank else FULL_RATES):
            r = json.loads((RUNS / f"rank{rank}-lr{lr:g}.json").read_text())
            print(f"rank {rank or 'full':>4}  rate {lr:g}  {np.mean(r['val']):.1%}")

    u = json.loads((RUNS / "full_update.json").read_text())
    print("\n--- Rank needed to keep 50%, 90% and 99% of the squared size of a full update (median over layers)")
    kinds = defaultdict(list)
    for name, v in u["ranks"].items():
        kinds[name.split(".")[-1]].append(v)
    for kind, v in kinds.items():
        print(f"{kind:<10} {v[0]['shape']}  update {np.median([x['update'] for x in v], axis=0)}  "
              f"random matrix {np.median([x['noise'] for x in v], axis=0)}")
    print("\n--- The full update cut down to rank r, test score (0: embedding and norm changes only)")
    whole = np.array(u["cut"]["576"])
    for r, t in u["cut"].items():
        d, lo, hi = bootstrap_diff(whole, np.array(t))
        print(f"rank {r:>3}  {np.mean(t):.1%}  against the uncut update {d:+.3f} ({lo:+.3f} to {hi:+.3f})")


def main():
    args = sys.argv[1:]
    if not args or args[0] == "check":
        check()
    if not args or args[0] == "count":
        count()
    if not args:
        for rank in (0, *RANKS):
            for lr in (LORA_RATES if rank else FULL_RATES):
                run(rank, lr)
        full_update()
    if not args or args[0] == "report":
        report()


if __name__ == "__main__":
    main()
