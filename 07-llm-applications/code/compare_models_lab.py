"""NOT RUN YET: no model has been scored with this script.

Is the tuned model better, what did it lose, and does it survive merging and quantizing?
It scores the 'careful' adapter of seed 0 from grpo_lab.py, so run that lab first.

python code/compare_models_lab.py maths          # the hand examples of the lesson, no model needed
python code/compare_models_lab.py prompts        # GPU: pick the best prompt for the base model, on training puzzles
python code/compare_models_lab.py run base       # GPU: also base-prompt, tuned, merged, q8, q4
python code/compare_models_lab.py parity         # GPU: largest gap in the logits between adapter and merged model
python code/compare_models_lab.py report         # the tables, from the saved runs

uv pip install torch transformers peft datasets numpy
"""
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

from bm25_lab import bootstrap_diff
from grpo_lab import ADAPTERS, careful_check, generate, load_model, load_puzzles, question
from testing_lab import mcnemar, wilson

SAVED = Path(__file__).parent / "results" / "compare_runs"      # one small JSON per system, committed
ADAPTER = ADAPTERS / "careful-0"                # chosen before the run: seed 0, not the best of the three
N_SKILL, N_PROMPT, MARGIN = 500, 100, 0.03
SYSTEMS = ("base", "base-prompt", "tuned", "merged", "q8", "q4")
SKILLS = ("reading", "science")


# --- comparing two lists of outputs -----------------------------------------

def paired_range(broke, fixed, n, z=1.96):
    """95% range for the change in pass rate. Half a count is added to each cell (Agresti and Min, 2005)."""
    broke, fixed, n = broke + 0.5, fixed + 0.5, n + 2
    mid = (fixed - broke) / n
    half = z * math.sqrt(broke + fixed - (fixed - broke) ** 2 / n) / n
    return mid - half, mid + half


def compare_models(old_outputs, new_outputs, check, margin=MARGIN):
    """Compare two systems on the same examples, in the same order.

    check(i, output) gives the score of one output for example i: True or False, or a number from 0 to 1.
    margin is the largest loss you would accept. Choose it before you look.
    """
    if len(old_outputs) != len(new_outputs) or not old_outputs:
        raise ValueError("both systems must answer the same examples")
    old, new = (np.array([float(check(i, o)) for i, o in enumerate(outputs)]) for outputs in (old_outputs, new_outputs))
    n, fixed, broke = len(old), int(np.sum(new > old)), int(np.sum(new < old))
    if set(np.concatenate([old, new])) <= {0.0, 1.0}:
        low, high = paired_range(broke, fixed, n)
    else:
        _, low, high = bootstrap_diff(old, new)
    if low > 0:
        verdict = "better"
    elif high < 0:
        verdict = "worse"
    elif low > -margin:
        verdict = "no loss above the margin"
    else:
        verdict = "cannot tell"
    return dict(n=n, old=float(old.mean()), new=float(new.mean()), diff=float((new - old).mean()), low=float(low),
                high=float(high), fixed=fixed, broke=broke, p=mcnemar(broke, fixed), verdict=verdict)


# --- quantizing -------------------------------------------------------------

def fake_quantize(w, bits, block=32):
    """Round each block of weights to a few even steps and store the result as normal floats.

    The rounding error is real. The memory saving is not: that needs a library that stores the small numbers.
    """
    import torch
    top = 2 ** (bits - 1) - 1                                   # 7 steps on each side of zero for 4 bits
    flat = w.reshape(-1)
    blocks = torch.nn.functional.pad(flat, (0, -len(flat) % block)).reshape(-1, block)
    step = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / top
    return ((blocks / step).round() * step).reshape(-1)[:len(flat)].reshape(w.shape)


def maths():
    print("--- Ranges for a change in pass rate")
    for name, n, fixed, broke in (("own task", 200, 30, 12), ("side skill", 200, 4, 11), ("nothing changed", 500, 0, 0),
                                  ("exercise 1", 400, 9, 25), ("exercise 2", 1000, 10, 12)):
        low, high = paired_range(broke, fixed, n)
        print(f"{name:<16} n {n}, fixed {fixed}, broke {broke}: {(fixed - broke) / n:+.1%} ({low:+.1%} to {high:+.1%}), "
              f"p = {mcnemar(broke, fixed):.3f}")
    print("\n--- Half-width when 10% of the answers change, as many up as down")
    for n in (100, 200, 500, 2000):
        print(f"{n:>5} examples: {1.96 * math.sqrt(0.1 / n):.1%}")
    print("\n--- Merging")
    W, A, B, s, x = np.array([[1, 2], [0, 1]]), np.array([[0.5, -1]]), np.array([[1], [2]]), 2, np.array([1, 1])
    print("merged weights", (W + s * B @ A).tolist())
    print("adapter kept apart", W @ x + s * B @ (A @ x), "merged", (W + s * B @ A) @ x)


# --- the test sets ----------------------------------------------------------

PROMPTS = {
    "rules": "{q}\nCheck before you answer: every given number is used once, and no other number appears.",
    "examples": ("Here are two solved puzzles.\n"
                 "Numbers 25, 4, 30, target 70. 25 * 4 is 100, and 100 - 30 is 70. <answer>25 * 4 - 30</answer>\n"
                 "Numbers 21, 22, 40, target 39. 40 + 21 is 61, and 61 - 22 is 39. <answer>40 + 21 - 22</answer>\n"
                 "Now solve this one the same way.\n{q}"),
    "search": "{q}\nTry several combinations and work out each result. Stop when one gives the target.",
}


def reading_test():
    """Yes-or-no questions about a passage (BoolQ). One question per passage, so no two examples are nearly the same."""
    from datasets import load_dataset
    rows, seen = [], set()
    for r in load_dataset("google/boolq", split="validation").shuffle(seed=0):
        if r["passage"] not in seen and len(r["passage"]) <= 1500:
            seen.add(r["passage"])
            rows.append((f"{r['passage']}\n\nQuestion: {r['question']}?\nAnswer with one word, yes or no.",
                         "yes" if r["answer"] else "no"))
    return rows[:N_SKILL]


def science_test():
    """School science questions with several options (ARC-Easy)."""
    from datasets import load_dataset
    rows = []
    for r in load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").shuffle(seed=0).select(range(N_SKILL)):
        letters = "ABCDE"[:len(r["choices"]["text"])]
        options = "\n".join(f"{a}. {t}" for a, t in zip(letters, r["choices"]["text"]))
        rows.append((f"{r['question']}\n{options}\nAnswer with the letter only.",
                     letters[r["choices"]["label"].index(r["answerKey"])]))
    return rows


def read_answer(skill, text):
    """The answer as we understand it, or None if the model did not answer in the form we asked for."""
    text = text.strip()
    if skill == "reading":
        m = re.match(r"\W*(yes|no)\b", text, re.I)
        return m.group(1).lower() if m else None
    m = re.match(r"\W*([A-E])(?=\s*$|[.):,\n])", text)
    return m.group(1) if m else None


def tests():
    return dict(puzzles=load_puzzles()[1], reading=reading_test(), science=science_test())


def make_check(task, rows):
    if task == "puzzles":
        return lambda i, out: careful_check(out, **rows[i])
    return lambda i, out: read_answer(task, out) == rows[i][1]


# --- the runs ---------------------------------------------------------------

def load_system(name):
    import torch
    if name.startswith("base"):
        return load_model()
    model, tok = load_model(ADAPTER)
    if name == "tuned":
        return model, tok
    model = model.merge_and_unload(safe_merge=True)
    if name in ("q8", "q4"):
        with torch.no_grad():
            for path, layer in model.named_modules():
                if isinstance(layer, torch.nn.Linear) and path != "lm_head":
                    layer.weight.copy_(fake_quantize(layer.weight, int(name[1:])))
    return model, tok


def prompts():
    """Give the base model a fair chance. The prompt is picked on training puzzles, never on the test."""
    puzzles = random.Random(1).sample(load_puzzles()[0], N_PROMPT)
    model, tok = load_model()
    scores = {}
    for name, template in PROMPTS.items():
        outputs = generate(model, tok, [template.format(q=question(p)) for p in puzzles])
        scores[name] = sum(careful_check(o, **p) for o, p in zip(outputs, puzzles)) / N_PROMPT
        print(f"{name:<10}{scores[name]:.0%}")
    SAVED.mkdir(parents=True, exist_ok=True)
    (SAVED / "prompt.json").write_text(json.dumps(dict(best=max(scores, key=scores.get), scores=scores)))


def run(name):
    if name not in SYSTEMS:
        raise SystemExit(f"unknown system: {name}")
    data = tests()
    template = PROMPTS[json.loads((SAVED / "prompt.json").read_text())["best"]] if name == "base-prompt" else "{q}"
    model, tok = load_system(name)
    out = dict(puzzles=generate(model, tok, [template.format(q=question(p)) for p in data["puzzles"]]))
    if name != "base-prompt":                                   # that prompt is only for puzzles
        for skill in SKILLS:
            out[skill] = generate(model, tok, [q for q, _ in data[skill]], max_new=64)
    SAVED.mkdir(parents=True, exist_ok=True)
    (SAVED / f"{name}.json").write_text(json.dumps(out))
    print(f"{name}: saved")


def parity():
    import torch
    texts = [question(p) for p in load_puzzles()[1][:8]]
    seen = []
    for name in ("tuned", "merged"):
        model, tok = load_system(name)
        rows = []
        for t in texts:
            chat = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
            enc = tok(chat, return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                rows.append(model(**enc).logits[0].float().cpu())
        seen.append(torch.cat(rows))
    gap = (seen[0] - seen[1]).abs().max().item()
    print(f"largest gap in any logit: {gap:.1e}; largest logit: {seen[0].abs().max().item():.1f}")


def report():
    data = tests()
    out = {n: json.loads((SAVED / f"{n}.json").read_text()) for n in SYSTEMS}
    print("--- Scores, and answers we could not read")
    print(f"guessing: reading, always the more common answer {max(np.mean([a == w for _, a in data['reading']]) for w in ('yes', 'no')):.1%}; "
          "science, one of four options 25%")
    for name in SYSTEMS:
        for task, outputs in out[name].items():
            check = make_check(task, data[task])
            good, n = sum(bool(check(i, o)) for i, o in enumerate(outputs)), len(outputs)
            unread = "" if task == "puzzles" else f", unreadable {sum(read_answer(task, o) is None for o in outputs)}"
            print(f"{name:<12}{task:<9}{good / n:.1%} ({wilson(good, n)[0]:.1%} to {wilson(good, n)[1]:.1%}){unread}")

    def block(title, pairs):
        print(f"\n--- {title}")
        for task, old, new in pairs:
            r = compare_models(out[old][task], out[new][task], make_check(task, data[task]))
            print(f"{task:<9}{old + ' to ' + new:<24}{r['diff']:+.1%} ({r['low']:+.1%} to {r['high']:+.1%})  "
                  f"fixed {r['fixed']}, broke {r['broke']}, p = {r['p']:.3f}  {r['verdict']}")
    block("1. Its own task", [("puzzles", "base", "base-prompt"), ("puzzles", "base", "tuned"), ("puzzles", "base-prompt", "tuned")])
    block("2. Skills it was not trained on", [(s, "base", "tuned") for s in SKILLS])
    block("3. Shipping, step by step", [(t, a, b) for a, b in (("tuned", "merged"), ("merged", "q8"), ("merged", "q4")) for t in data])
    block("4. What users would get, against where we started",
          [("puzzles", "base-prompt", q) for q in ("q8", "q4")] + [(s, "base", q) for q in ("q8", "q4") for s in SKILLS])


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "run":
        run(sys.argv[2])
    elif command in ("maths", "prompts", "parity", "report"):
        globals()[command]()
    else:
        print(__doc__)
