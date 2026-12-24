"""Not run yet: no tokenizer, baseline or model has been trained with this script.

Project 1 of course 6: a GPT-2-style story model trained from scratch on TinyStories.
Run the steps in this order, from 06-llms-from-scratch/code/project_story_model/:

python code/project_story_model/story_model.py data PATH/TO/TinyStories   # tokenizer, then token ids for train, held-out and validation
python code/project_story_model/story_model.py bigram                     # the baseline, with alpha chosen on held-out training ids
python code/project_story_model/story_model.py budget                     # parameters, FLOPs, memory, and a time estimate from a short timing
python code/project_story_model/story_model.py train --seed 0             # then --seed 1 and --seed 2
python code/project_story_model/story_model.py score                      # validation loss of every seed against the bigram: the pass mark
python code/project_story_model/story_model.py samples                    # fixed prompts, greedy and sampled; cached and uncached must agree
python code/project_story_model/story_model.py repeat                     # go further: a test for copying (induction)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bigram_lab import bigram_perplexity  # noqa: E402
from block_lab import Config, TinyLM, count_params  # noqa: E402
from kv_cache_lab import generate, kv_bytes_per_token  # noqa: E402
from tokenizer_lab import decode, encode, load, save, train_bpe  # noqa: E402
from train_lab import train  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
SPECIAL = ["<|endoftext|>"]

# ---------- settings, fixed before the first run ----------
VOCAB = 4096
TOK_CHARS = 5_000_000          # characters of training text used to learn the merges
STEPS, BATCH, CTX = 2000, 32, 256
TRAIN_TOKENS = STEPS * BATCH * CTX     # 16,384,000: the token budget
HELD_OUT = 500_000             # training-file tokens kept apart, only to choose the bigram's alpha
VAL_TOKENS = 1_000_000         # validation tokens scored for every model
LR, WARMUP = 1e-3, 100
SEEDS = (0, 1, 2)
ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0)
BLOCK_CHARS = 4_000_000        # text is encoded in blocks of about this size, cut at a line end
PROMPTS = ["Once upon a time", "Lily and Ben went to the park.", "The little dog was sad because",
           "One day, a girl named Mia found a", "Tom wanted to fly, so he"]


def gpt2_config():
    return Config(vocab_size=VOCAB, n_layers=6, d_model=256, n_heads=8, n_kv_heads=8, ctx=CTX,
                  norm="layer", ffn="gelu", pos="learned", fused_attention=False, tie=True)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


# ---------- 1. data ----------
def blocks(path, start=0):
    """Yield the text of a file in blocks that end at a line end, starting at character `start`."""
    with open(path, encoding="utf-8") as f:
        f.read(start)
        while True:
            text = f.read(BLOCK_CHARS)
            if not text:
                return
            yield text + f.readline()


def encode_until(path, vocab, merges, need):
    """Encode blocks until `need` tokens exist. Stops with an error if the file is too short."""
    ids = []
    for text in blocks(path):
        ids.extend(encode(text, vocab, merges, SPECIAL))
        print(f"  {len(ids):,} tokens", flush=True)
        if len(ids) >= need:
            return np.array(ids[:need], dtype=np.uint16)
    raise SystemExit(f"{path} gave only {len(ids):,} tokens, {need:,} needed")


def step_data(folder):
    folder = Path(folder)
    train_txt, valid_txt = folder / "TinyStories-train.txt", folder / "TinyStories-valid.txt"
    DATA.mkdir(exist_ok=True)
    tok = DATA / "tokenizer.json"
    if tok.exists():
        vocab, merges = load(tok)
    else:
        with open(train_txt, encoding="utf-8") as f:
            sample = f.read(TOK_CHARS)
        vocab, merges = train_bpe(sample, VOCAB, SPECIAL)       # training text only, never validation
        save(tok, vocab, merges)
    assert len(vocab) == VOCAB, f"vocab has {len(vocab)} entries, not {VOCAB}"
    ids = encode_until(train_txt, vocab, merges, TRAIN_TOKENS + HELD_OUT)
    np.save(DATA / "train.npy", ids[:TRAIN_TOKENS])
    np.save(DATA / "held_out.npy", ids[TRAIN_TOKENS:])
    np.save(DATA / "val.npy", encode_until(valid_txt, vocab, merges, VAL_TOKENS))
    print("saved train.npy, held_out.npy, val.npy and tokenizer.json in", DATA)


def load_ids(name):
    return np.load(DATA / f"{name}.npy").astype(np.int64)


# ---------- 2. the score every model is judged by ----------
def windows(ids, ctx=CTX):
    """Windows of ctx + 1 tokens that overlap by one, so every token after the first is predicted once."""
    n = (len(ids) - 1) // ctx
    return np.stack([ids[i * ctx: i * ctx + ctx + 1] for i in range(n)]), n * ctx + 1


@torch.no_grad()
def val_loss(model, ids, device, batch=BATCH):
    """Mean next-token loss in nats over every predicted token of `ids`."""
    model.eval()
    w, _ = windows(ids)
    total, count = 0.0, 0
    for i in range(0, len(w), batch):
        x = torch.from_numpy(w[i:i + batch]).to(device)
        logits, _ = model(x[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
        total, count = total + loss.item(), count + x[:, 1:].numel()
    model.train()
    return total / count


def step_bigram(_):
    tr, held, va = load_ids("train"), load_ids("held_out"), load_ids("val")
    _, used = windows(va)
    tried = {a: bigram_perplexity(tr.tolist(), held.tolist(), VOCAB, a) for a in ALPHAS}
    best = min(tried, key=tried.get)
    for a, p in tried.items():
        print(f"alpha {a:<5} held-out perplexity {p:.3f}")
    ppl = bigram_perplexity(tr.tolist(), va[:used].tolist(), VOCAB, best)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "bigram.json").write_text(json.dumps({"alpha": best, "val_perplexity": ppl, "val_loss": math.log(ppl)}))
    print(f"chosen alpha {best}; validation perplexity {ppl:.3f}, loss {math.log(ppl):.4f} nats")


# ---------- 3. the budget, on paper and from a short timing ----------
def tokens_per_second(model, device, steps=10, warm=3):
    """Time full training steps on random ids. The first `warm` steps are not timed."""
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    x = torch.randint(0, VOCAB, (BATCH, CTX + 1), device=device)
    for i in range(warm + steps):
        if i == warm:
            sync(device)
            start = time.perf_counter()
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):     # as train() does
            logits, _ = model(x[:, :-1])
        F.cross_entropy(logits.float().reshape(-1, VOCAB), x[:, 1:].reshape(-1)).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    sync(device)
    return steps * BATCH * CTX / (time.perf_counter() - start)


def step_budget(_):
    cfg, device = gpt2_config(), pick_device()
    counts = count_params(cfg)
    torch.manual_seed(0)
    model = TinyLM(cfg).to(device)
    real = sum(p.numel() for p in model.parameters())
    print(f"parameters by formula {counts['total']:,}, in the module {real:,}")
    assert counts["total"] == real, "formula and module disagree: fix this before training"
    start = val_loss(model, load_ids("val")[:64 * CTX + 1], device)
    print(f"loss before training {start:.3f}; ln {VOCAB} = {math.log(VOCAB):.3f}")
    n_flop = counts["attention"] + counts["ffn"] + VOCAB * cfg.d_model     # matmul weights, the tied head included
    per_token = 3 * (2 * n_flop + cfg.n_layers * 4 * CTX * cfg.d_model)
    print(f"training FLOPs: 6ND = {6 * n_flop * TRAIN_TOKENS:.3e}; with attention {per_token * TRAIN_TOKENS:.3e}")
    print(f"weights, gradients and AdamW state in fp32: {16 * real / 1e6:.1f} MB")
    print(f"KV cache, bf16: {kv_bytes_per_token(cfg.n_layers, cfg.n_kv_heads, cfg.d_model // cfg.n_heads, 2):,} bytes per token")
    speed = tokens_per_second(model, device)
    print(f"{device}: {speed:,.0f} tokens/s, so about {TRAIN_TOKENS / speed / 60:.0f} minutes per seed")


# ---------- 4. training, three seeds ----------
def step_train(args):
    device = pick_device()
    torch.manual_seed(args.seed)                    # the seed sets the starting weights here, and the batches in train()
    model = TinyLM(gpt2_config()).to(device)
    tr, va = torch.from_numpy(load_ids("train")), torch.from_numpy(load_ids("val"))
    history = train(model, tr, va, steps=STEPS, batch_size=BATCH, lr=LR, warmup=WARMUP,
                    seed=args.seed, device=device, eval_every=250)
    RESULTS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), RESULTS / f"seed{args.seed}.pt")
    (RESULTS / f"seed{args.seed}.json").write_text(json.dumps(history))
    print(f"seed {args.seed}: {history['tokens_seen']:,} tokens in {history['seconds']:.0f} s")


def load_model(seed, device):
    model = TinyLM(gpt2_config()).to(device)
    model.load_state_dict(torch.load(RESULTS / f"seed{seed}.pt", map_location=device))
    return model.eval()


# ---------- 5. the pass mark ----------
def step_score(_):
    device, va = pick_device(), load_ids("val")
    bigram = json.loads((RESULTS / "bigram.json").read_text())
    losses = {s: val_loss(load_model(s, device), va, device) for s in SEEDS}
    for s, loss in losses.items():
        print(f"seed {s}: loss {loss:.4f} nats, perplexity {math.exp(loss):.3f}")
    values = list(losses.values())
    print(f"mean {np.mean(values):.4f}, spread (max - min) {max(values) - min(values):.4f}")
    print(f"bigram: loss {bigram['val_loss']:.4f}, perplexity {bigram['val_perplexity']:.3f}")
    print("PASS" if max(values) < bigram["val_loss"] else "FAIL", "(every seed must be below the bigram)")
    (RESULTS / "score.json").write_text(json.dumps({"seeds": losses, "bigram": bigram}))


# ---------- 6. samples to read ----------
def step_samples(args):
    device = pick_device()
    vocab, merges = load(DATA / "tokenizer.json")
    model = load_model(args.seed, device)
    lines = [f"# Samples, seed {args.seed}\n"]
    for p in PROMPTS:
        ids = encode(p, vocab, merges, SPECIAL)
        greedy = generate(model, ids, 120, use_cache=True, seed=0, temperature=0.0)
        slow = generate(model, ids, 120, use_cache=False, seed=0, temperature=0.0)
        assert greedy == slow, f"cached and uncached greedy output differ for {p!r}: check start_pos and the cache"
        sampled = generate(model, ids, 120, use_cache=True, seed=0, temperature=0.8, top_k=50)
        lines += [f"## {p}\n", "**greedy:** " + decode(ids + greedy, vocab) + "\n",
                  "**temperature 0.8, top-k 50:** " + decode(ids + sampled, vocab) + "\n"]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"samples_seed{args.seed}.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", RESULTS / f"samples_seed{args.seed}.md")


# ---------- 7. go further: can it copy? ----------
@torch.no_grad()
def step_repeat(args, length=64, trials=20):
    """Random tokens, then the same tokens again. Loss on each half, averaged over `trials` sequences."""
    device = pick_device()
    model = load_model(args.seed, device)
    vocab, merges = load(DATA / "tokenizer.json")
    special = encode(SPECIAL[0], vocab, merges, SPECIAL)[0]
    allowed = torch.tensor([i for i in range(VOCAB) if i != special])
    g = torch.Generator().manual_seed(0)
    first, second = [], []
    for _ in range(trials):
        r = allowed[torch.randint(0, len(allowed), (length,), generator=g)]     # never the special token
        x = torch.cat([r, r]).unsqueeze(0).to(device)
        logits, _ = model(x[:, :-1])
        nll = F.cross_entropy(logits[0].float(), x[0, 1:], reduction="none").cpu()
        first.append(nll[:length - 1].mean().item())
        second.append(nll[length:].mean().item())
    print(f"first copy {np.mean(first):.3f} nats, second copy {np.mean(second):.3f} nats; "
          f"uniform guessing is {math.log(VOCAB):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["data", "bigram", "budget", "train", "score", "samples", "repeat"])
    ap.add_argument("folder", nargs="?", help="folder with the TinyStories files (data step only)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.step == "data":
        step_data(a.folder)
    else:
        {"bigram": step_bigram, "budget": step_budget, "train": step_train, "score": step_score,
         "samples": step_samples, "repeat": step_repeat}[a.step](a)
