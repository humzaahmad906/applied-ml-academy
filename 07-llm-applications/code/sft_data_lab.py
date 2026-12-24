"""Training data for a chat model: templates, end tokens, loss masking, copies and leaks.

python code/sft_data_lab.py             everything: up to 18 short trainings, then the report.
                                   Runs already saved in results/sft_runs/ are reused. Delete them to train again.
python code/sft_data_lab.py tokens      the token tables only (seconds)
python code/sft_data_lab.py data        the checks on the dataset only (seconds)
python code/sft_data_lab.py run ARM SEED    one training run, saved in results/sft_runs/
python code/sft_data_lab.py report      the tables, from the saved runs
"""
import json
import random
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from bm25_lab import bootstrap_diff

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATASET = "b-mc2/sql-create-context"
RUNS = Path(__file__).parent / "results" / "sft_runs"
IGNORE = -100                       # PyTorch's cross-entropy skips this label
SEEDS = (0, 1, 2)
N_TRAIN, N_TEST, EPOCHS, BATCH, LR, MAX_NEW = 1500, 300, 2, 8, 1e-4, 80

# A home-made format of the kind found in old training scripts. It has no end token.
WRONG = ("{% for m in messages %}{{ ('### Question:\n' if m['role'] == 'user' else '### Answer:\n')"
         " + m['content'] + '\n\n' }}{% endfor %}{% if add_generation_prompt %}{{ '### Answer:\n' }}{% endif %}")

#        arm            template  mask the prompt?  end token kept?  training rows
ARMS = {"right+mask":   ("right", True,  True,  "clean"),
        "right+all":    ("right", False, True,  "clean"),
        "wrong+mask":   ("wrong", True,  True,  "clean"),
        "wrong+all":    ("wrong", False, True,  "clean"),
        "no-end":       ("right", True,  False, "clean"),
        "leaky":        ("right", True,  True,  "leaky")}


# ---------- 1. Messages to token ids and labels ----------
def encode(messages, tokenizer):
    """Token ids, and labels that count only what the assistant wrote, end token included."""
    def ids(msgs, prompt=False):
        return tokenizer.apply_chat_template(msgs, tokenize=True, return_dict=False, add_generation_prompt=prompt)

    full = ids(messages)
    labels = [IGNORE] * len(full)
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        before, after = ids(messages[:i], prompt=True), ids(messages[:i + 1])
        if full[:len(before)] != before or full[:len(after)] != after:
            raise ValueError("this template rewrites earlier turns, so prefixes cannot be used to find the answer")
        stop = len(after)
        while stop > len(before) and not tokenizer.decode([full[stop - 1]]).strip():
            stop -= 1                # the line break after the end token is written by the template
        labels[len(before):stop] = full[len(before):stop]
    return {"input_ids": full, "labels": labels}


def get_tokenizer(template="right"):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    if template == "wrong":
        tok.chat_template = WRONG
    return tok


def token_table(messages, tok):
    e = encode(messages, tok)
    print(f"{'pos':>3}  {'id':>6}  {'token':<16} {'label':>6}  counts?")
    for i, (t, l) in enumerate(zip(e["input_ids"], e["labels"])):
        print(f"{i:>3}  {t:>6}  {tok.decode([t])!r:<16} {l:>6}  {'yes' if l != IGNORE else ''}")
    print(f"{sum(l != IGNORE for l in e['labels'])} of {len(e['labels'])} tokens count\n")


def tokens():
    right, wrong = get_tokenizer(), get_tokenizer("wrong")
    chat = [{"role": "system", "content": "Write SQL."},
            {"role": "user", "content": "How many users?"},
            {"role": "assistant", "content": "SELECT COUNT(*) FROM users"}]
    print("--- Right template, one turn")
    token_table(chat, right)
    print("--- Wrong template, one turn (it has no end token)")
    token_table(chat[1:], wrong)
    print("--- Right template, two turns")
    two = chat + [{"role": "user", "content": "Only paid."},
                  {"role": "assistant", "content": "SELECT COUNT(*) FROM users WHERE paid = 1"}]
    token_table(two, right)

    print("--- Special tokens")
    print(f"end token {right.eos_token!r} id {right.eos_token_id}; padding token {right.pad_token!r} id {right.pad_token_id}")
    from transformers import DataCollatorForLanguageModeling
    e = encode(chat, right)
    out = DataCollatorForLanguageModeling(right, mlm=False)([{"input_ids": e["input_ids"]}])["labels"][0].tolist()
    lost = [i for i, (t, l) in enumerate(zip(e["input_ids"], out)) if l == IGNORE]
    print(f"transformers' DataCollatorForLanguageModeling, no padding needed: labels removed at positions {lost}")

    print("\n--- Check encode() against TRL's own template with {% generation %} marks")
    from trl.chat_template_utils import get_training_chat_template
    trl_template = get_training_chat_template(right)
    same = newline = 0
    clean, _, test = load_rows()
    chats = [two] + [to_messages(r) for r in clean[:200] + test[:200]]
    for c in chats:
        e = encode(c, right)
        t = right.apply_chat_template(c, chat_template=trl_template, tokenize=True, return_dict=True,
                                      return_assistant_tokens_mask=True)
        assert t["input_ids"] == e["input_ids"]
        diff = [i for i, (m, l) in enumerate(zip(t["assistant_masks"], e["labels"])) if m != (l != IGNORE)]
        same += not diff
        newline += bool(diff) and all(right.decode([e["input_ids"][i]]) == "\n" for i in diff)
    print(f"{len(chats)} chats: {same} identical, {newline} differ only in the line break after the end token")

    print("\n--- A template that rewrites earlier turns (Qwen3)")
    from transformers import AutoTokenizer
    qwen = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    chat = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Bye"}, {"role": "assistant", "content": "Ciao"}]
    for c in (chat[:2], chat):
        print(repr(qwen.apply_chat_template(c, tokenize=False)))
        try:
            encode(c, qwen)
            print("  encode: fine")
        except ValueError as error:
            print("  encode:", error)

    print("\n--- The loss worked by hand, checked with PyTorch")
    import torch
    p = np.array([0.1, 0.2, 0.5, 0.8, 0.9, 0.4])      # chance given to each right token: 3 prompt, 2 answer, 1 end
    logits = torch.tensor(np.stack([np.log(p), np.log(1 - p)], axis=1))      # token 0 is the right one
    for name, y in (("no mask", [0] * 6), ("prompt masked", [IGNORE] * 3 + [0] * 3),
                    ("end token masked too", [IGNORE] * 3 + [0, 0, IGNORE])):
        hand = -np.log(p[np.array(y) == 0]).mean()
        torch_loss = torch.nn.functional.cross_entropy(logits, torch.tensor(y)).item()
        print(f"{name:<21} by hand {hand:.3f}, PyTorch {torch_loss:.3f}")
    print(f"share of the push that goes to the prompt without a mask: {(1 - p[:3]).sum() / (1 - p).sum():.0%}")


# ---------- 2. The dataset ----------
def columns(row):
    """Two rows about the same columns are near copies, whatever the table is called."""
    return tuple(sorted(c.lower() for c in re.findall(r"[(,]\s*(\S+) (?:VARCHAR|INTEGER)", row["context"])))


def runs(sql, schema):
    """Does the query run on an empty database with this schema?"""
    db = sqlite3.connect(":memory:")
    try:
        for statement in schema.split(";"):
            db.execute(statement)
        db.execute(sql)
        return True
    except (sqlite3.Error, sqlite3.Warning):
        return False
    finally:
        db.close()


def raw_rows():
    from datasets import load_dataset
    return load_dataset(DATASET, split="train").to_list()


def split_number(row):
    """The builder's parser read '105,579' as '105 OFFSET 579'."""
    return re.search(r"\d,\d{3}", row["question"]) and " OFFSET " in row["answer"]


def load_rows():
    """Clean training rows, leaky training rows, test rows."""
    rows = [r for r in raw_rows() if r["context"].count("CREATE") == 1 and len(r["context"]) < 300
            and not split_number(r) and runs(r["answer"], r["context"])]
    groups = defaultdict(list)
    for r in rows:
        groups[columns(r)].append(r)
    rng = random.Random(0)
    keys = sorted(k for k, v in groups.items() if len(v) >= 2)
    chosen = rng.sample(keys, N_TEST)
    test, siblings = [], []
    for k in chosen:
        a, b = rng.sample(groups[k], 2)
        test.append(a)
        siblings.append(b)
    taken = set(chosen)
    clean = rng.sample([r for r in rows if columns(r) not in taken], N_TRAIN)
    return clean, siblings + clean[N_TEST:], test


def to_messages(row, answer=True):
    m = [{"role": "user", "content": f"{row['context']}\n\n{row['question'].strip()}"}]
    return m + [{"role": "assistant", "content": row["answer"]}] if answer else m


def data():
    rows = raw_rows()
    n = len(rows)
    print(f"--- {DATASET}: {n} rows")
    print("exact copies of a whole row:", n - len({(r['question'], r['context'], r['answer']) for r in rows}))
    plain = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))
    groups = defaultdict(list)
    for r in rows:
        groups[plain(r["question"])].append(r)
    print("rows whose question, ignoring case and punctuation, appears more than once:",
          sum(len(v) for v in groups.values() if len(v) > 1))
    groups = defaultdict(list)
    for r in rows:
        groups[columns(r)].append(r)
    shared = sum(len(v) for v in groups.values() if len(v) > 1)
    print(f"rows that share their exact column names with another row: {shared} ({shared / n:.0%})")
    top = max(groups, key=lambda k: len(groups[k]))
    print(f"largest group: {len(groups[top])} rows with columns {top}")
    for r in groups[top][:3]:
        print("   ", r["question"], "->", r["answer"])

    rng = np.random.default_rng(0)
    test = rng.random(n) < 0.1
    train_keys = {columns(r) for r, t in zip(rows, test) if not t}
    seen = [columns(r) in train_keys for r, t in zip(rows, test) if t]
    print(f"random 90/10 split: {np.mean(seen):.0%} of test rows have a row with the same columns in training")

    print("\n--- Do the answers run?")
    ok = np.array([runs(r["answer"], r["context"]) for r in rows])
    print(f"{(~ok).sum()} of {n} fail ({(~ok).mean():.1%})")
    comma = [r for r in rows if re.search(r"\d,\d{3}", r["question"])]
    broken = [r for r in rows if split_number(r)]
    print(f"questions with a number like 25,000: {len(comma)}; answers where it became '25 OFFSET 000': {len(broken)}")
    print("   ", broken[0]["question"], "->", broken[0]["answer"])
    odd = [r for r, o in zip(rows, ok) if o and re.search(r"= \d+ - \d+ - \d+", r["answer"])]
    print(f"answers that run, but turned a score such as 71-68-76 into a subtraction: {len(odd)}")
    print("   ", odd[0]["question"], "->", odd[0]["answer"])
    text = [(m, plain(r["question"]), r["question"]) for r in rows for m in re.findall(r'= "([^"]*[A-Za-z][^"]*)"', r["answer"])]
    named = [(m, q) for m, _, q in text if m.lower() in q.lower() and m.lower() != m or m.lower() in q.lower() and m not in q]
    print(f"quoted values found in the question with a capital letter somewhere: {len(named)}; "
          f"the answer lowercases {np.mean([m == m.lower() for m, _ in named]):.0%} of them")

    clean, leaky, test = load_rows()
    print("\n--- The rows we train and test on")
    print(f"train {len(clean)}, test {len(test)}")
    keys = {columns(r) for r in test}
    print("test rows with the same columns in training: clean",
          sum(columns(t) in {columns(r) for r in clean} for t in test), "leaky",
          sum(columns(t) in {columns(r) for r in leaky} for t in test))
    assert len(keys) == len(test)
    for name in ("right", "wrong"):
        tok = get_tokenizer(name)
        e = [encode(to_messages(r), tok) for r in clean]
        size = np.array([len(x["input_ids"]) for x in e])
        used = np.array([sum(l != IGNORE for l in x["labels"]) for x in e])
        print(f"{name} template: {size.mean():.0f} tokens per row (longest {size.max()}), "
              f"{used.mean():.0f} count ({used.sum() / size.sum():.0%})")


# ---------- 3. Training and testing ----------
def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def labels_for(e, tok, mask, keep_end):
    labels = list(e["labels"]) if mask else list(e["input_ids"])
    if not keep_end:                 # what happens when padding is masked by its id, and padding == end token
        labels = [IGNORE if t == tok.pad_token_id else l for t, l in zip(e["input_ids"], labels)]
    return labels


def train(arm, seed):
    import torch
    from transformers import AutoModelForCausalLM
    template, mask, keep_end, which = ARMS[arm]
    clean, leaky, _ = load_rows()
    tok = get_tokenizer(template)
    encoded = [encode(to_messages(r), tok) for r in (clean if which == "clean" else leaky)]
    items = [(e["input_ids"], labels_for(e, tok, mask, keep_end)) for e in encoded]

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device())
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    order = [i for _ in range(EPOCHS) for i in rng.sample(range(len(items)), len(items))]
    steps = len(order) // BATCH
    losses, start = [], time.time()
    for step in range(steps):
        batch = [items[i] for i in order[step * BATCH:(step + 1) * BATCH]]
        width = -(-max(len(x) for x, _ in batch) // 64) * 64      # few different widths, or Mac memory keeps growing
        pad = lambda rows, value: torch.tensor([r + [value] * (width - len(r)) for r in rows], device=device())
        x = pad([a for a, _ in batch], tok.pad_token_id)
        y = pad([b for _, b in batch], IGNORE)
        seen = pad([[1] * len(a) for a, _ in batch], 0)
        for group in opt.param_groups:       # short warm-up, then a straight line down to zero
            group["lr"] = LR * min((step + 1) / 10, (steps - step) / steps)
        loss = model(input_ids=x, attention_mask=seen, labels=y).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
        if step % 20 == 0 and device() == "mps":
            torch.mps.empty_cache()
    return model, losses, time.time() - start


def generate(model, tok, rows):
    """Greedy answers. We stop at the end token, exactly as a chat server would."""
    import torch
    model.eval()
    tok.padding_side = "left"
    out = []
    for i in range(0, len(rows), 50):
        text = [tok.apply_chat_template(to_messages(r, answer=False), tokenize=False, add_generation_prompt=True)
                for r in rows[i:i + 50]]
        x = tok(text, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        if model.device.type == "mps":
            torch.mps.empty_cache()
        with torch.no_grad():
            y = model.generate(**x, max_new_tokens=MAX_NEW, do_sample=False,
                               eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        for ids in y[:, x["input_ids"].shape[1]:].tolist():
            stopped = tok.eos_token_id in ids
            ids = ids[:ids.index(tok.eos_token_id)] if stopped else ids
            out.append({"text": tok.decode(ids), "stopped": stopped, "tokens": len(ids)})
    return out


def run(arm, seed):
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{arm}-{seed}.json"
    if path.exists():
        return
    _, _, test = load_rows()
    if arm == "untuned":
        import torch
        from transformers import AutoModelForCausalLM
        model, losses, seconds = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device()), [], 0
    else:
        model, losses, seconds = train(arm, seed)
    result = {"losses": losses, "seconds": seconds, "right": generate(model, get_tokenizer(), test)}
    if arm.startswith("wrong"):
        result["wrong"] = generate(model, get_tokenizer("wrong"), test)
    path.write_text(json.dumps(result))
    print(f"{arm} seed {seed}: {len(losses)} steps in {seconds:.0f} s", flush=True)


# ---------- 4. The report ----------
def plain_sql(s):
    return " ".join(s.lower().replace("'", '"').rstrip("; \n").split())


def score(outputs, test):
    """One row per test question: correct, starts correctly, stopped, runs, tokens."""
    return np.array([(plain_sql(o["text"]) == plain_sql(r["answer"]),
                      plain_sql(o["text"]).startswith(plain_sql(r["answer"])),
                      o["stopped"], runs(o["text"], r["context"]), o["tokens"])
                     for o, r in zip(outputs, test)], float)


def report():
    _, _, test = load_rows()
    print(f"--- {MODEL}: {N_TRAIN} rows, {EPOCHS} passes, {len(test)} test questions")
    each, saved = {}, {}
    print(f"{'trained':<12} {'asked with':<10} {'correct':>8} {'starts right':>13} {'stopped':>8} {'runs':>6} {'tokens':>7}   correct, by seed")
    for arm in ("untuned", *ARMS):
        saved[arm] = [json.loads(p.read_text()) for p in (RUNS / f"{arm}-{s}.json" for s in SEEDS) if p.exists()]
        for asked in ("right", "wrong"):
            if asked not in saved[arm][0]:
                continue
            all_seeds = np.array([score(r[asked], test) for r in saved[arm]])
            if asked == "right":
                each[arm] = all_seeds
            c, p, s, u, t = all_seeds.mean(axis=(0, 1))
            print(f"{arm:<12} {asked:<10} {c:>8.1%} {p:>13.1%} {s:>8.1%} {u:>6.1%} {t:>7.1f}   "
                  + " ".join(f"{x:.1%}" for x in all_seeds[:, :, 0].mean(axis=1)))

    print("\n--- Differences on the same seeds, 95% range over test questions (not over training runs)")
    for name, a, b, col in [("mask against no mask, correct", "right+all", "right+mask", 0),
                            ("mask against no mask (wrong template), starts right", "wrong+all", "wrong+mask", 1),
                            ("right against wrong template, correct", "wrong+mask", "right+mask", 0),
                            ("right against wrong template, starts right", "wrong+mask", "right+mask", 1),
                            ("end token kept against lost, correct", "no-end", "right+mask", 0),
                            ("end token kept against lost, starts right", "no-end", "right+mask", 1),
                            ("leaky against clean training rows, correct", "right+mask", "leaky", 0)]:
        k = min(len(each[a]), len(each[b]))
        d, lo, hi = bootstrap_diff(each[a][:k, :, col].mean(axis=0), each[b][:k, :, col].mean(axis=0))
        print(f"{name:<52} {d:+.3f}  ({lo:+.3f} to {hi:+.3f})  seeds used: {k}")

    print("\n--- Runs is not the same as right (asked with the right template)")
    for arm in ("untuned", "right+mask"):
        s = np.concatenate([score(r["right"], test) for r in saved[arm]])
        good = s[s[:, 3] == 1]
        print(f"{arm}: {len(good)} of {len(s)} outputs run; {int(good[:, 0].sum())} of those match the reference")

    print("\n--- Training loss, first 10 steps and last 10 steps, seed 0; training seconds by seed")
    for arm in ARMS:
        l = saved[arm][0]["losses"]
        print(f"{arm:<12} {np.mean(l[:10]):.2f} -> {np.mean(l[-10:]):.2f}   " + " ".join(f"{r['seconds']:.0f}" for r in saved[arm]))

    print("\n--- The same questions, seed 0")
    third = next(i for i, r in enumerate(test) if r["question"].startswith("How many seasons are there for the 3rd"))
    for i in (0, 1, third):
        print(f"\n[{i}] {test[i]['context']}\n    {test[i]['question']}\n    reference: {test[i]['answer']}")
        for arm in ("untuned", *ARMS):
            o = saved[arm][0]["right"][i]
            print(f"    {arm:<11} ({'stopped' if o['stopped'] else 'cut off'}, {o['tokens']} tokens) {o['text']!r}")
        print(f"    wrong+mask, asked with the wrong template: {saved['wrong+mask'][0]['wrong'][i]['text']!r}")
    print("\n--- Runs, but does not match the reference (right+mask, seed 0)")
    bad = [i for i, s in enumerate(score(saved["right+mask"][0]["right"], test)) if s[3] and not s[0]]
    for i in bad[:8]:
        print(f"    {test[i]['question']}\n        reference {test[i]['answer']}\n        model     {saved['right+mask'][0]['right'][i]['text']}")


def main():
    args = sys.argv[1:]
    if args[:1] == ["run"]:
        return run(args[1], int(args[2]))
    for name, step in (("tokens", tokens), ("data", data)):
        if not args or args[0] == name:
            step()
    if not args:
        run("untuned", 0)
        for seed in SEEDS:
            for arm in ARMS:
                run(arm, seed)
    if not args or args[0] == "report":
        report()


if __name__ == "__main__":
    main()
