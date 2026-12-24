"""DPO from scratch on human preference pairs, with answer length tracked all the way.

python code/dpo_lab.py maths              # hand examples and gradient check, no model needed
python code/dpo_lab.py data               # what is in the pairs, and how far "longer wins" gets you
python code/dpo_lab.py toy                # beta and length in a small made-up world, exact, takes seconds
python code/dpo_lab.py likelier           # does the untouched model already agree with people? (100 pairs)
python code/dpo_lab.py trl                # compare our loss with the TRL library
python code/dpo_lab.py run base           # GPU: score the untouched model
python code/dpo_lab.py run dpo-0.1        # GPU: train, score and sample; see RUNS for the other names
python code/dpo_lab.py report             # the tables, from the saved runs

Set DPO_DEVICE=cpu to keep it off the GPU.

uv pip install torch transformers peft trl datasets matplotlib numpy
"""
import gzip
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SAVED = HERE / "results" / "dpo_runs"           # one small JSON per run, committed
ADAPTERS = HERE / "dpo_adapters"                # trained weights, not committed
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 0
MAX_PROMPT, MAX_ANSWER = 200, 256               # tokens; longer pairs are left out
N_TRAIN, N_TEST, N_SAMPLE = 640, 400, 150
MAX_NEW = 512

# name: (method, beta, training pairs)
RUNS = {
    "base": None,
    "sft": ("sft", None, "plain"),
    "dpo-0.1": ("dpo", 0.1, "plain"),
    "dpo-0.1-balanced": ("dpo", 0.1, "balanced"),
    "dpo-1": ("dpo", 1.0, "plain"),
    "dpo-0.01": ("dpo", 0.01, "plain"),
}


# --- the loss ---------------------------------------------------------------

def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta):
    """Each argument is a tensor with one summed log-probability per answer."""
    import torch.nn.functional as F
    margin = (chosen - ref_chosen) - (rejected - ref_rejected)
    return -F.logsigmoid(beta * margin).mean()


def maths():
    import torch
    print("--- One pair by hand")
    lp = dict(chosen=-42.0, rejected=-33.0, ref_chosen=-44.0, ref_rejected=-30.0)
    margin = (lp["chosen"] - lp["ref_chosen"]) - (lp["rejected"] - lp["ref_rejected"])
    print(f"margin = {margin}")
    for beta in (0.01, 0.1, 1.0):
        p = 1 / (1 + math.exp(-beta * margin))
        t = {k: torch.tensor([v], dtype=torch.float64, requires_grad=True) for k, v in lp.items()}
        loss = dpo_loss(**t, beta=beta)
        loss.backward()
        print(f"beta {beta:<5} P(chosen wins) {p:.3f}  loss {loss.item():.3f}  push {beta * (1 - p):.4f}  "
              f"autograd: chosen {t['chosen'].grad.item():+.4f}, rejected {t['rejected'].grad.item():+.4f}")

    print("\n--- The best policy for three answers, for different beta")
    ref, reward = np.array([0.70, 0.25, 0.05]), np.array([0.0, 1.0, 2.0])
    for beta in (10, 1, 0.5, 0.1):
        best = ref * np.exp(reward / beta)
        best /= best.sum()
        kl = np.sum(best * np.log(np.maximum(best, 1e-300) / ref))
        print(f"beta {beta:<4} {np.round(best, 3)}  average reward {best @ reward:.2f}  KL {kl:.2f}")

    print("\n--- Margin at which the loss is smallest, if people pick A over B 75% of the time")
    for beta in (1.0, 0.1, 0.01):
        print(f"beta {beta:<5} margin = ln(3) / beta = {math.log(3) / beta:.1f}")

    print("\n--- Gradient check: formula against moving each number a little")
    rng, worst = np.random.default_rng(SEED), 0.0
    f = lambda v, b: -math.log(1 / (1 + math.exp(-b * ((v[0] - v[2]) - (v[1] - v[3])))))
    for _ in range(50):
        v, b, h = rng.normal(-40, 5, 4), rng.uniform(0.05, 1), 1e-5
        push = b * (1 - math.exp(-f(v, b)))
        for i, want in ((0, -push), (1, push)):
            up, down = v.copy(), v.copy()
            up[i] += h
            down[i] -= h
            worst = max(worst, abs((f(up, b) - f(down, b)) / (2 * h) - want))
    print(f"largest gap over 50 random pairs: {worst:.1e}")


# --- the data ---------------------------------------------------------------

def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def load_pairs():
    """Human preference pairs, split so that no test question has a close copy in training."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    path = hf_hub_download("nvidia/HelpSteer2", "preference/preference.jsonl.gz", repo_type="dataset")
    pairs, counts = [], {"all pairs": 0}
    for line in gzip.open(path, "rt", encoding="utf-8"):
        r = json.loads(line)
        counts["all pairs"] += 1
        s = int(r["preference_strength"])       # below zero: response 1 is better
        if s == 0 or "<extra_id_1>" in r["prompt"]:
            continue
        chosen, rejected = (r["response_2"], r["response_1"]) if s > 0 else (r["response_1"], r["response_2"])
        a, b, q = (len(tok(t)["input_ids"]) for t in (chosen, rejected, r["prompt"]))
        if q <= MAX_PROMPT and 0 < min(a, b) and max(a, b) <= MAX_ANSWER and chosen != rejected:
            pairs.append(dict(prompt=r["prompt"], chosen=chosen, rejected=rejected, n_chosen=a, n_rejected=b,
                              strength=abs(s)))
    counts["single question, not a tie, short enough"] = len(pairs)

    # questions that share most of their words go into one group, and a group is never split
    random.Random(SEED).shuffle(pairs)
    groups = []
    for p in pairs:
        w = words(p["prompt"])
        for g in groups:
            if len(w & g["words"]) >= 0.5 * max(1, len(w | g["words"])):
                g["pairs"].append(p)
                break
        else:
            groups.append(dict(words=w, pairs=[p]))
    counts["groups of similar questions"] = len(groups)
    flat = [p for g in groups for p in g["pairs"][:1]]          # one pair per group
    test, pool = flat[:N_TEST], flat[N_TEST:]
    plain = pool[:N_TRAIN]

    # balanced: for every pair where the longer answer won, one with a similar gap where it lost
    gap = lambda p: p["n_chosen"] - p["n_rejected"]
    won = [p for p in pool if gap(p) > 0]
    lost = sorted((p for p in pool if gap(p) < 0), key=gap)     # biggest gaps first, they are rarest
    balanced = []
    for p in lost:
        if len(balanced) >= N_TRAIN or not won:
            break
        twin = min(won, key=lambda o: abs(gap(o) + gap(p)))
        if abs(gap(twin) + gap(p)) <= 10:
            won.remove(twin)
            balanced += [p, twin]
    random.Random(SEED).shuffle(balanced)
    counts["pool for training"] = len(pool)
    return tok, dict(test=test, plain=plain, balanced=balanced), counts


def data():
    _, sets, counts = load_pairs()
    for k, v in counts.items():
        print(f"{k}: {v}")
    print(f"\n{'set':<10}{'pairs':>6}{'chosen':>9}{'rejected':>10}{'longer one won':>16}")
    for name, ps in sets.items():
        a, b = (np.array([p[k] for p in ps]) for k in ("n_chosen", "n_rejected"))
        print(f"{name:<10}{len(ps):>6}{a.mean():>9.0f}{b.mean():>10.0f}{np.mean(a > b) + np.mean(a == b) / 2:>16.1%}")


# --- the model --------------------------------------------------------------

def load_model():
    import torch
    from transformers import AutoModelForCausalLM
    device = os.environ.get("DPO_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()


def add_lora(model):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))


def as_prompt(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


def round_up(n, step=64):
    """Few different sizes, because an Apple GPU keeps memory for every new shape it meets."""
    return -(-n // step) * step


def free_cache():
    import torch
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def answer_logps(model, tok, items):
    """Summed log-probability of each answer, end token included. items: [(prompt, answer), ...]"""
    import torch
    rows = []
    for prompt, answer in items:
        q = tok(as_prompt(tok, prompt))["input_ids"]
        rows.append((q, tok(answer)["input_ids"] + [tok.eos_token_id]))
    width = round_up(max(len(q) + len(a) for q, a in rows))
    ids = torch.full((len(rows), width), tok.pad_token_id)
    seen, scored = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
    for i, (q, a) in enumerate(rows):
        ids[i, :len(q) + len(a)] = torch.tensor(q + a)
        seen[i, :len(q) + len(a)] = 1
        scored[i, len(q):len(q) + len(a)] = True
    ids, seen, scored = (t.to(model.device) for t in (ids, seen, scored))
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = inner.model(input_ids=ids, attention_mask=seen).last_hidden_state[:, :-1]
    target, use = ids[:, 1:], scored[:, 1:]                     # position t predicts token t + 1
    where = use.flatten().nonzero()[:, 0]                       # only where an answer token comes next
    real = len(where)
    where = torch.cat([where, where.new_zeros(round_up(real) - real)])
    logits = inner.lm_head(hidden.flatten(0, 1)[where])
    picked = -torch.nn.functional.cross_entropy(logits, target.flatten()[where], reduction="none")
    picked = picked * (torch.arange(len(where), device=ids.device) < real)
    return torch.zeros(len(rows), device=ids.device).index_add(0, where // use.shape[1], picked)


def score_all(model, tok, items, size=4):
    import torch
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]) + len(items[i][1]))
    out = np.zeros(len(items))
    with torch.no_grad():
        for i in range(0, len(order), size):
            part = order[i:i + size]
            out[part] = answer_logps(model, tok, [items[j] for j in part]).cpu().numpy()
            free_cache()
    return out


def both_sides(pairs):
    return [(p["prompt"], p[k]) for k in ("chosen", "rejected") for p in pairs]


def reference_logps(model, tok, name, pairs):
    """The reference never changes, so score the training pairs once and keep the result."""
    path = ADAPTERS / f"reference-{name}.npy"
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with model.disable_adapter():                           # adapter off = the reference model
            np.save(path, score_all(model, tok, both_sides(pairs)).reshape(2, -1))
    return np.load(path)


def train(model, tok, pairs, ref, method, beta, lr=1e-4, batch=8, small=1):
    """One pass over the pairs. Gradients from `small` pairs at a time are added up to a batch."""
    import torch
    ref = torch.tensor(ref, dtype=torch.float32, device=model.device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    order = np.random.default_rng(SEED).permutation(len(pairs))
    steps, log = len(pairs) // batch, []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * (1 - step / steps)
        total, margins = 0.0, []
        for part in order[step * batch:(step + 1) * batch].reshape(-1, small):
            now = [pairs[i] for i in part]
            if method == "sft":                                 # learn the chosen answers, ignore the others
                lp = answer_logps(model, tok, [(p["prompt"], p["chosen"]) for p in now])
                loss = -(lp / torch.tensor([p["n_chosen"] + 1 for p in now], device=lp.device)).mean()
            else:
                lp = answer_logps(model, tok, both_sides(now)).reshape(2, -1)
                r = ref[:, part]
                loss = dpo_loss(lp[0], lp[1], r[0], r[1], beta)
                margins += ((lp[0] - r[0]) - (lp[1] - r[1])).tolist()
            (loss * small / batch).backward()
            total += loss.item() * small / batch
            free_cache()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        log.append((total, float(np.mean(margins)) if margins else None))
        if step % 10 == 9:
            print(f"  step {step + 1:>3}  loss {np.mean([x[0] for x in log[-10:]]):.3f}", flush=True)
    return log


def sample(model, tok, prompts, size=25):
    """Plain sampling at temperature 1, so the answers really come from the model's own distribution."""
    import torch
    torch.manual_seed(SEED)
    tok.padding_side, out = "left", []
    for i in range(0, len(prompts), size):
        enc = tok([as_prompt(tok, p) for p in prompts[i:i + size]], return_tensors="pt", padding=True,
                  pad_to_multiple_of=64).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, cache_implementation="static",
                                 temperature=1.0, top_p=1.0, top_k=0,
                                 repetition_penalty=1.0, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:].tolist():
            out.append(row[:row.index(tok.eos_token_id)] if tok.eos_token_id in row else row)
        free_cache()
        print(f"  sampled {len(out)}", flush=True)
    tok.padding_side = "right"
    return out


def repeated(ids, n=4):
    """Share of 4-token runs that already appeared earlier in the same answer."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def evaluate(model, tok, test, ref_model):
    """ref_model() must give a context in which `model` behaves like the reference."""
    import torch
    lp = score_all(model, tok, both_sides(test)).reshape(2, -1)
    prompts = [p["prompt"] for p in test[:N_SAMPLE]]
    answers = sample(model, tok, prompts)
    items = list(zip(prompts, [tok.decode(a) for a in answers]))
    own = score_all(model, tok, items)
    with ref_model():
        under_ref = score_all(model, tok, items)
    return dict(chosen=lp[0].tolist(), rejected=lp[1].tolist(), length=[len(a) for a in answers],
                own=own.tolist(), under_ref=under_ref.tolist(), repeated=[repeated(a) for a in answers],
                answers=[t for _, t in items])


def run(name):
    import contextlib

    import torch
    torch.manual_seed(SEED)
    tok, sets, _ = load_pairs()
    model, log, start = load_model(), [], time.time()
    if RUNS[name] is None:
        off = contextlib.nullcontext
    else:
        method, beta, which = RUNS[name]
        model = add_lora(model)
        off = model.disable_adapter
        log = train(model, tok, sets[which], reference_logps(model, tok, which, sets[which]), method, beta)
        model.save_pretrained(ADAPTERS / name)
    trained = time.time()
    result = evaluate(model.eval(), tok, sets["test"], off)
    result.update(log=log, train_seconds=trained - start, eval_seconds=time.time() - trained)
    SAVED.mkdir(parents=True, exist_ok=True)
    (SAVED / f"{name}.json").write_text(json.dumps(result))
    if torch.backends.mps.is_available():
        print(f"GPU memory now held: {torch.mps.driver_allocated_memory() / 1e9:.1f} GB")
    print(f"{name}: training {trained - start:.0f} s, scoring {time.time() - trained:.0f} s")


def likelier(n=100):
    """Before any training: how often does the model give the preferred answer the higher probability?"""
    from testing_lab import wilson
    tok, sets, _ = load_pairs()
    pairs = sets["test"][:n]
    lp = score_all(load_model(), tok, both_sides(pairs)).reshape(2, -1)
    a, b = (np.array([p[k] for p in pairs]) for k in ("n_chosen", "n_rejected"))
    print(f"{n} test pairs, untouched model")
    for name, w in (("pick the longer answer", a > b), ("pick the likelier answer", lp[0] > lp[1]),
                    ("pick the likelier per token", lp[0] / (a + 1) > lp[1] / (b + 1))):
        lo, hi = wilson(w.sum(), n)
        print(f"{name:<29}agrees with people {w.mean():.0%} ({lo:.0%} to {hi:.0%})")
    print(f"the likelier answer is also the shorter one in {np.mean((lp[0] > lp[1]) == (a < b)):.0%} of pairs")


def trl():
    """Same pairs, same weights: does TRL get the same loss as we do?"""
    import tempfile

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer
    tok, sets, _ = load_pairs()
    pairs, beta = sets["test"][:4], 0.1
    rows = [dict(prompt=as_prompt(tok, p["prompt"]), chosen=p["chosen"], rejected=p["rejected"]) for p in pairs]
    model = load_model()
    trainer = DPOTrainer(
        model=model, processing_class=tok, train_dataset=Dataset.from_list(rows),
        args=DPOConfig(output_dir=tempfile.mkdtemp(), beta=beta, per_device_train_batch_size=4, bf16=False,
                       activation_checkpointing=False, max_length=None, use_cpu=model.device.type == "cpu"),
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
    # a fresh adapter changes nothing, so every margin would be 0. Give it small random weights instead.
    torch.manual_seed(SEED)
    for name, p in trainer.model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.002)
    batch = trainer.data_collator([trainer.train_dataset[i] for i in range(len(pairs))])
    batch = {k: v.to(trainer.model.device) for k, v in batch.items()}
    trainer.model.eval()
    with torch.no_grad():
        theirs = trainer.compute_loss(trainer.model, batch).item()
        now = answer_logps(trainer.model, tok, both_sides(pairs)).reshape(2, -1)
        with trainer.model.disable_adapter():
            ref = answer_logps(trainer.model, tok, both_sides(pairs)).reshape(2, -1)
    ours = dpo_loss(now[0], now[1], ref[0], ref[1], beta).item()
    print("margins:", [round(m, 2) for m in ((now[0] - ref[0]) - (now[1] - ref[1])).tolist()])
    print(f"{len(pairs)} test pairs, beta {beta}: our loss {ours:.6f}, TRL {theirs:.6f}, gap {abs(ours - theirs):.1e}")


# --- a small made-up world, where we know the true quality of every answer ---

def toy_world(seed, balanced=False, answers=1000, traits=20, pairs=640):
    """One question, 1,000 possible answers. Raters like quality, and lean a little towards length."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(answers, traits))                      # what the model can see about an answer
    z = X[:, 0]                                                 # trait 0 is length
    length = 130 * np.exp(0.5 * z)
    v = np.r_[0, rng.normal(size=traits - 1)]
    quality = 0.8 * X @ (v / np.linalg.norm(v)) + 0.6 * rng.normal(size=answers)    # part of it cannot be seen
    ref = np.exp(rng.normal(size=answers))
    ref /= ref.sum()
    rater = quality + 0.3 * z

    def draw(n):
        i, j = rng.choice(answers, (2, n), p=ref)
        i, j = i[i != j], j[i != j]
        i_wins = rng.random(len(i)) < 1 / (1 + np.exp(-(rater[i] - rater[j])))
        return np.where(i_wins, i, j), np.where(i_wins, j, i)
    w, l = draw(8 * pairs)
    if balanced:                                                # as many wins for the shorter answer
        up, down = np.flatnonzero(z[w] > z[l]), np.flatnonzero(z[w] < z[l])
        keep = np.r_[up[:pairs // 2], down[:pairs // 2]]
    else:
        keep = np.arange(pairs)
    return X, z, length, quality, ref, w[keep], l[keep], draw(2000)


def toy_dpo(X, w, l, beta):
    """Policy = reference x exp(X @ theta). The margin is then (X[w] - X[l]) @ theta. Newton's method, to the end."""
    D, theta = X[w] - X[l], np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-beta * D @ theta))
        grad = -beta * D.T @ (1 - p)
        step = np.linalg.solve(beta ** 2 * (D * (p * (1 - p))[:, None]).T @ D, grad)
        theta -= step
        if np.abs(step).max() < 1e-9 / beta:
            break
    return theta


def toy(worlds=50):
    betas, table = (10, 3, 1, 0.3, 0.1, 0.03), {}
    for balanced in (False, True):
        for seed in range(worlds):
            X, z, length, quality, ref, w, l, (tw, tl) = toy_world(seed, balanced)
            table.setdefault(("start", balanced), []).append((ref @ quality, ref @ length, 0, np.nan, ref.max(), np.mean(z[w] > z[l])))
            for beta in betas:
                theta = toy_dpo(X, w, l, beta)
                logp = np.log(ref) + X @ theta
                logp -= logp.max()
                pi = np.exp(logp) / np.exp(logp).sum()
                kl = np.sum(pi * np.log(np.maximum(pi, 1e-300) / ref))
                agree = np.mean((X[tw] - X[tl]) @ theta > 0)
                table.setdefault((beta, balanced), []).append((pi @ quality, pi @ length, kl, agree, pi.max(), np.nan))
    table = {k: np.array(v) for k, v in table.items()}
    print(f"{worlds} made-up worlds, 640 pairs each. Average, and the middle 95% of worlds.")
    for balanced in (False, True):
        print(f"\n--- {'balanced' if balanced else 'plain'} pairs: the longer answer won "
              f"{table['start', balanced][:, 5].mean():.1%}")
        print(f"{'beta':<7}{'true quality':>24}{'average length':>22}{'KL':>22}{'agrees with raters':>20}{'top answer':>12}")
        for k in ("start",) + betas:
            t, cells = table[k, balanced], []
            for c, d in ((0, 2), (1, 0), (2, 2)):
                lo, hi = np.percentile(t[:, c], [2.5, 97.5])
                cells.append(f"{t[:, c].mean():.{d}f} ({lo:.{d}f} to {hi:.{d}f})")
            print(f"{k:<7}{cells[0]:>24}{cells[1]:>22}{cells[2]:>22}{'-' if k == 'start' else f'{t[:, 3].mean():.1%}':>20}{t[:, 4].mean():>12.1%}")
    from bm25_lab import bootstrap_diff
    print("\nplain to balanced, paired over the same worlds (95% range)")
    for beta in betas:
        a, b = table[beta, False], table[beta, True]
        q, n = bootstrap_diff(a[:, 0], b[:, 0]), bootstrap_diff(a[:, 1], b[:, 1])
        print(f"beta {beta:<5} length {n[0]:+.0f} ({n[1]:+.0f} to {n[2]:+.0f}), "
              f"quality {q[0]:+.3f} ({q[1]:+.3f} to {q[2]:+.3f})")
    print("\nsmaller beta against the one before it, true quality, plain pairs (95% range)")
    for x, y in zip(betas, betas[1:]):
        print(f"{x} to {y}: {{:+.3f}} ({{:+.3f}} to {{:+.3f}})".format(*bootstrap_diff(table[x, False][:, 0], table[y, False][:, 0])))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, c, title in ((axes[0], 0, "True quality"), (axes[1], 1, "Average answer length (tokens)")):
        for balanced, colour, label in ((False, "#c2410c", "pairs as collected"), (True, "#1d4ed8", "length-balanced pairs")):
            mean = [table[b, balanced][:, c].mean() for b in betas]
            ax.plot(betas, mean, "o-", color=colour, label=label)
            ax.fill_between(betas, *np.percentile([table[b, balanced][:, c] for b in betas], [2.5, 97.5], axis=1),
                            color=colour, alpha=0.12, linewidth=0)
        ax.axhline(table["start", False][:, c].mean(), color="gray", linestyle="--", linewidth=1, label="before training")
        ax.set(xscale="log", xlabel="beta (smaller to the right)", title=title)
        ax.invert_xaxis()
        ax.set_xticks(betas, [str(b) for b in betas])
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE.parent / "images" / "dpo-beta.svg")


# --- the report -------------------------------------------------------------

def report():
    from bm25_lab import bootstrap_diff
    from testing_lab import mcnemar, wilson
    _, sets, _ = load_pairs()
    test = sets["test"]
    a, b = (np.array([p[k] for p in test]) for k in ("n_chosen", "n_rejected"))
    longer, shorter = a > b, a < b
    R = {n: json.loads((SAVED / f"{n}.json").read_text()) for n in RUNS if (SAVED / f"{n}.json").exists()}
    get = lambda n, k: np.array(R[n][k], dtype=float)
    pct = lambda w: f"{np.mean(w):.1%} ({wilson(w.sum(), len(w))[0]:.0%} to {wilson(w.sum(), len(w))[1]:.0%})"

    print(f"--- 1. Simple ways to guess which of two answers people preferred ({len(test)} test pairs)")
    print(f"pick the longer one:             {pct(longer)}")
    lp_c, lp_r = get("base", "chosen"), get("base", "rejected")
    print(f"the one the model finds likelier: {pct(lp_c > lp_r)}")
    print(f"likelier per token:               {pct(lp_c / (a + 1) > lp_r / (b + 1))}")

    print("\n--- 2. After training: which answer went up more, the preferred one or the other?")
    print(f"{'run':<18}{'agrees with people':>26}{'longer won':>12}{'shorter won':>13}{'chosen':>9}{'rejected':>10}")
    right = {}
    for n in R:
        if n == "base":
            continue
        dc, dr = get(n, "chosen") - lp_c, get(n, "rejected") - lp_r
        right[n] = dc > dr
        print(f"{n:<18}{pct(right[n]):>26}{right[n][longer].mean():>12.0%}{right[n][shorter].mean():>13.0%}"
              f"{dc.mean():>+9.1f}{dr.mean():>+10.1f}")
    print(f"(pairs where the longer won: {longer.sum()}, the shorter won: {shorter.sum()})")
    right["longer rule"] = longer
    for x, y in (("sft", "dpo-0.1"), ("longer rule", "dpo-0.1"), ("dpo-0.1", "dpo-0.1-balanced"),
                 ("dpo-0.1", "dpo-1"), ("dpo-0.1", "dpo-0.01")):
        if x in right and y in right:
            only_x, only_y = int(np.sum(right[x] & ~right[y])), int(np.sum(right[y] & ~right[x]))
            print(f"{x} against {y}: only first right {only_x}, only second {only_y}, p = {mcnemar(only_x, only_y):.3f}")

    print(f"\n--- 3. What the models write ({N_SAMPLE} test questions, one sampled answer each, cap {MAX_NEW} tokens)")
    print(f"{'run':<18}{'mean':>6}{'median':>8}{'change in mean length':>28}{'KL (nats)':>22}{'hit cap':>9}{'repeats':>9}")
    for n in R:
        L = get(n, "length")
        d, lo, hi = bootstrap_diff(get("base", "length"), L)
        k, klo, khi = bootstrap_diff(get(n, "under_ref"), get(n, "own"))
        change = "" if n == "base" else f"{d:+.0f} ({lo:+.0f} to {hi:+.0f})"
        print(f"{n:<18}{L.mean():>6.0f}{np.median(L):>8.0f}{change:>28}{f'{k:.1f} ({klo:.1f} to {khi:.1f})':>22}"
              f"{np.mean(L >= MAX_NEW):>9.1%}{get(n, 'repeated').mean():>9.1%}")
    if "dpo-0.1-balanced" in R:
        d, lo, hi = bootstrap_diff(get("dpo-0.1", "length"), get("dpo-0.1-balanced", "length"))
        print(f"balanced minus plain, mean length: {d:+.0f} ({lo:+.0f} to {hi:+.0f})")

    print("\n--- 4. Training: first 10 and last 10 steps")
    for n in R:
        if R[n]["log"]:
            loss = [x[0] for x in R[n]["log"]]
            m = [x[1] for x in R[n]["log"]]
            tail = f", margin {np.mean(m[-10:]):.1f}" if m[0] is not None else ""
            print(f"{n:<18}loss {np.mean(loss[:10]):.3f} to {np.mean(loss[-10:]):.3f}{tail}, "
                  f"{len(loss)} steps, {R[n]['train_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "run":
        run(sys.argv[2])
    elif command in ("maths", "data", "toy", "likelier", "trl", "report"):
        globals()[command]()
    else:
        print(__doc__)
