"""Not run yet: no model has been trained or scored with this script.

A small model tuned with LoRA against a larger model with a long prompt, on the messages in data.py.

python code/project_small_model/project.py prompts           # pick the number of examples in the long prompt, on development data
python code/project_small_model/project.py tune              # train the small model at three learning rates, scored on development data
python code/project_small_model/project.py test small-prompt # then large-prompt and small-tuned: each opens the test set once
python code/project_small_model/project.py report            # the tables, from the saved runs

uv pip install torch transformers peft datasets numpy
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from compare_models_lab import compare_models  # noqa: E402
from data import check_leaks, splits  # noqa: E402
from structured_output_lab import SYSTEM, Model, score  # noqa: E402

SMALL, LARGE = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
SAVED = Path(__file__).resolve().parent.parent / "results" / "project_small_model"
SHOTS = (0, 8, 24)                      # three tries for the prompt
RATES = (1e-4, 3e-4, 1e-3)              # three tries for the tuned model
RANK, ALPHA, EPOCHS = 16, 16, 3
MARGIN = 0.05                           # the loss we accept, fixed before the test set is opened
SYSTEMS = ("small-prompt", "large-prompt", "small-tuned")

SHORT = 'Read the message to the tool hire shop. Reply with JSON only: "tool", "days", "delivery".'
RULES = """

Rules:
- "days" is the time the customer wants the tool now. Ignore dates, house numbers, clock times, other people's bookings and numbers they have corrected.
- Turn words into numbers: a week is 7, two weeks is 14.
- If the length is not stated, write null. Never guess.
- "delivery" is true only if we must bring the tool. If they collect it, or do not say, write false."""


def long_prompt(shots):
    """The prompt of lesson 7.3, more rules, and examples taken from training wordings only."""
    train = splits()["train"]
    chosen = [train[i * len(train) // shots + i % 6] for i in range(shots)]     # spread over wordings and tools
    lines = [f"Message: {text}\nAnswer: {json.dumps(truth)}" for _, text, truth in chosen]
    return SYSTEM + RULES + ("\n\nExamples:\n" + "\n\n".join(lines) if lines else "")


def chats(system, rows):
    return [[{"role": "system", "content": system}, {"role": "user", "content": text}] for _, text, _ in rows]


def save(name, data):
    SAVED.mkdir(parents=True, exist_ok=True)
    (SAVED / f"{name}.json").write_text(json.dumps(data))


def read(name):
    return json.loads((SAVED / f"{name}.json").read_text())


def by_wording(values, rows):
    """One average per wording, because messages from one wording are near copies."""
    w = np.array([r[0] for r in rows])
    return [float(values[w == k].mean()) for k in sorted(set(w.tolist()))]


# ---------- choices, made on development data ----------
def prompts():
    dev, got = splits()["dev"], {}
    model = Model(LARGE)
    for shots in SHOTS:
        replies, _ = model.ask(chats(long_prompt(shots), dev))
        got[str(shots)] = float(score(replies, dev)["correct"].mean())
        print(f"{shots} examples: {got[str(shots)]:.3f} correct on development data", flush=True)
    save("prompts", got)


def tune():
    import torch
    from lora_lab import LoRALinear, add_lora, fit
    from sft_data_lab import encode
    check_leaks()
    s = splits()
    for rate in RATES:
        torch.manual_seed(0)
        model = Model(SMALL)
        items = []
        for chat, (_, _, truth) in zip(chats(SHORT, s["train"]), s["train"]):
            e = encode(chat + [{"role": "assistant", "content": json.dumps(truth)}], model.tok)
            items.append((e["input_ids"], e["labels"]))
        model.model.float()                 # train in 32 bits, as in lesson 7.31
        add_lora(model.model, RANK, ALPHA)
        losses, seconds = fit(model.model, items, rate, epochs=EPOCHS)
        model.model.eval()
        got = {k: float(score(model.ask(chats(SHORT, s[k]))[0], s[k])["correct"].mean()) for k in ("train", "dev")}
        save(f"tune-{rate:g}", {"losses": losses, "seconds": seconds, **got})
        torch.save({n: (m.A.detach().cpu(), m.B.detach().cpu()) for n, m in model.model.named_modules()
                    if isinstance(m, LoRALinear)}, SAVED / f"adapter-{rate:g}.pt")
        print(f"rate {rate:g}: {got['train']:.3f} correct on training data, {got['dev']:.3f} on "
              f"development data, {seconds:.0f} s", flush=True)


def load_tuned():
    """The adapter with the best development score, merged into the small model."""
    import torch
    from lora_lab import add_lora, merge
    rate = max(RATES, key=lambda r: read(f"tune-{r:g}")["dev"])
    model = Model(SMALL)
    dtype = model.model.dtype
    add_lora(model.model.float(), RANK, ALPHA)
    for name, (a, b) in torch.load(SAVED / f"adapter-{rate:g}.pt").items():
        layer = model.model.get_submodule(name)
        layer.A.data.copy_(a)
        layer.B.data.copy_(b)
    merge(model.model).to(dtype)            # the same number format as the other systems, so the times are fair
    return model


# ---------- the test set ----------
def test(name):
    if (SAVED / f"test-{name}.json").exists():
        raise SystemExit("this system has already been tested. The test set is opened once.")
    check_leaks()
    rows = splits()["test"]
    if name == "small-tuned":
        model, system = load_tuned(), SHORT
    else:
        shots = max(SHOTS, key=lambda k: read("prompts")[str(k)])
        model, system = Model(LARGE if name == "large-prompt" else SMALL), long_prompt(shots)
    todo = chats(system, rows)
    model.ask(todo[:5], batch=1)            # warm up, not timed
    replies, written, seconds = [], [], []
    for chat in todo:                       # one at a time, so each request has its own time
        start = time.perf_counter()
        reply, n = model.ask([chat], batch=1)
        seconds.append(time.perf_counter() - start)
        replies += reply
        written += n
    length = [len(model.tok.apply_chat_template(c, add_generation_prompt=True, return_dict=False)) for c in todo]
    save(f"test-{name}", {"replies": replies, "read": length, "written": written, "seconds": seconds,
                          "device": model.device})


def report():
    rows, runs = splits()["test"], {n: read(f"test-{n}") for n in SYSTEMS}
    got = {n: score(r["replies"], rows) for n, r in runs.items()}
    print(f"{'':<14}{'valid':>7}{'correct':>9}{'invented':>10}{'read':>7}{'written':>9}{'median s':>10}{'p95 s':>8}")
    for n, r in runs.items():
        g = got[n]
        print(f"{n:<14}{g['valid'].mean():>7.3f}{g['correct'].mean():>9.3f}{g['invented'].sum():>10.0f}"
              f"{np.mean(r['read']):>7.0f}{np.mean(r['written']):>9.1f}{np.median(r['seconds']):>10.3f}"
              f"{np.percentile(r['seconds'], 95):>8.3f}")
    for old in ("large-prompt", "small-prompt"):
        c = compare_models(by_wording(got[old]["correct"], rows), by_wording(got["small-tuned"]["correct"], rows),
                           lambda i, output: output, margin=MARGIN)
        print(f"\n{old} -> small-tuned, correct, over {c['n']} wordings: {c['diff']:+.3f} "
              f"({c['low']:+.3f} to {c['high']:+.3f}), {c['verdict']}")
    print("\nWhere the two main systems disagree")
    for i, (_, text, truth) in enumerate(rows):
        a, b = got["large-prompt"]["correct"][i], got["small-tuned"]["correct"][i]
        if a != b:
            print(f"{'large' if a else 'small'} is right: {text}\n   truth {json.dumps(truth)}"
                  f"\n   large {runs['large-prompt']['replies'][i]}\n   small {runs['small-tuned']['replies'][i]}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "test" and len(sys.argv) > 2 and sys.argv[2] in SYSTEMS:
        test(sys.argv[2])
    elif command in ("prompts", "tune", "report"):
        {"prompts": prompts, "tune": tune, "report": report}[command]()
    else:
        raise SystemExit(__doc__)
