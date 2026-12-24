"""Not run yet. Valid JSON and correct JSON, counted apart, for a prompt, retries and constrained decoding.

uv pip install torch transformers numpy
python code/structured_output_lab.py

The messages are written from 20 invented wordings, so the right answer to each one is known.
"""
import json
import math
import random
from collections import Counter, defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

from bm25_lab import bootstrap_diff

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_DAYS = 30
TOOLS = ["cement mixer", "floor sander", "tile cutter", "hedge trimmer", "carpet cleaner", "water pump"]
FIELDS = ["tool", "days", "delivery"]


# ---------- 1. Picking a token ----------
def softmax(scores, temperature=1.0):
    e = [math.exp(s / temperature) for s in scores]
    return [x / sum(e) for x in e]


def top_p(probs, p):
    """Keep the likeliest tokens until their chances add up to p. Share the rest out again."""
    kept, total = {}, 0.0
    for i in sorted(range(len(probs)), key=lambda i: -probs[i]):
        kept[i] = probs[i]
        total += probs[i]
        if total >= p:
            break
    return {i: x / total for i, x in kept.items()}


# ---------- 2. The task ----------
# (wording, days in the right answer, delivery in the right answer). "n" means the number we fill in.
WORDINGS = [
    ("Hi, can I book the {tool} for {n} days please?", "n", False),
    ("I need a {tool} for {n} days. Can you drop it at my house?", "n", True),
    ("Do you have a {tool} free? Not sure yet how long I need it.", None, False),
    ("{n} days with the {tool}, and I will pick it up myself.", "n", False),
    ("Please bring the {tool} to 14 Mill Lane. We want it for {n} days.", "n", True),
    ("I'd like to hire the {tool}. I live at number 9, so I can walk over and get it.", None, False),
    ("Could you deliver a {tool}? I'll tell you later when I'm done with it.", None, True),
    ("My brother had the {tool} for 3 days. I want it for {n}.", "n", False),
    ("We need the {tool} for a week, delivered to the site.", 7, True),
    ("Booking for the {tool}, collection in person, {n} days.", "n", False),
    ("Is the {tool} heavy? If not I'll carry it home. {n} days should do.", "n", False),
    ("Can someone bring a {tool} round? My van broke down 2 days ago.", None, True),
    ("Put me down for the {tool}. Two weeks. I'll come to the shop.", 14, False),
    ("I was going to rent it for 5 days but make it {n}. The {tool}, I mean.", "n", False),
    ("Hello, {tool} please, to be dropped off at the school, {n} days.", "n", True),
    ("How do I reserve a {tool}? There are 4 of us and we can fetch it.", None, False),
    ("The {tool} again please. Same address as last time, your driver knows it. {n} days.", "n", True),
    ("I don't need delivery. Just the {tool} for {n} days.", "n", False),
    ("Send the {tool} over when you can. I have no idea how long the job will take.", None, True),
    ("One {tool}, one day, I'll be at your door at 8.", 1, False),
]


def make_messages(seed=0):
    """Every wording with every tool. Returns (number of the wording, message, right answer)."""
    rng, out = random.Random(seed), []
    for w, (text, days, delivery) in enumerate(WORDINGS):
        for tool in TOOLS:
            n = rng.randint(2, 28)
            out.append((w, text.format(tool=tool, n=n),
                        {"tool": tool, "days": n if days == "n" else days, "delivery": delivery}))
    return out


SYSTEM = f"""You read messages sent to a tool hire shop. Reply with one JSON object and nothing else.
"tool": one of {json.dumps(TOOLS)}
"days": how many days the customer wants the tool, a whole number from 1 to {MAX_DAYS}, or null if they do not say
"delivery": true if the customer asks us to bring the tool, otherwise false

Example: {{"tool": "water pump", "days": 3, "delivery": false}}"""


# ---------- 3. Valid is something code can check ----------
def check(reply):
    """Returns (data, None) if the reply is valid, or (None, what is wrong)."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError as e:
        return None, f"not JSON: {e}"
    if not isinstance(data, dict) or set(data) != set(FIELDS):
        return None, f"wrong fields: write one object with exactly {FIELDS}"
    if data["tool"] not in TOOLS:
        return None, f"wrong tool: must be one of {TOOLS}"
    days = data["days"]
    if days is not None and not (type(days) is int and 1 <= days <= MAX_DAYS):     # True is an int in Python
        return None, f"wrong days: must be a whole number from 1 to {MAX_DAYS}, or null"
    if type(data["delivery"]) is not bool:
        return None, "wrong delivery: must be true or false"
    return data, None


# ---------- 4. Constrained decoding from scratch ----------
# A grammar is a list of slots. Each slot lists the strings that may go there.
def make_grammar(allow_null=True):
    days = [str(n) for n in range(1, MAX_DAYS + 1)] + (["null"] if allow_null else [])
    return [['{"tool": "'], TOOLS, ['", "days": '], days, [', "delivery": '], ["true", "false"], ["}"]]


def start(grammar, slot):
    """The places we can be at the beginning of a slot: (slot, string, letters used). The end is an empty string."""
    return {(slot, word, 0) for word in grammar[slot]} if slot < len(grammar) else {(slot, "", 0)}


def advance(grammar, states, text):
    """Read text letter by letter and return every place we could be now. Empty means the text is not allowed."""
    for ch in text:
        new = set()
        for slot, word, pos in states:
            if word[pos:pos + 1] == ch:
                new |= {(slot, word, pos + 1)} if pos + 1 < len(word) else start(grammar, slot + 1)
        states = new
    return states


class GrammarMask(LogitsProcessor):
    """Before each token is chosen, sets the score of every forbidden token to minus infinity."""

    def __init__(self, grammar, tok, prompt_len):
        self.grammar, self.eos, self.prompt_len = grammar, tok.eos_token_id, prompt_len
        self.text, self.by_first, self.seen = {}, defaultdict(list), {}
        special = set(tok.all_special_ids)
        for i in range(len(tok)):
            t = tok.decode([i], clean_up_tokenization_spaces=False)
            if i not in special and t and "\ufffd" not in t:       # skip empty tokens and pieces of a letter
                self.text[i] = t
                self.by_first[t[0]].append(i)

    def allowed(self, ids):
        states = frozenset(advance(self.grammar, start(self.grammar, 0), "".join(self.text[i] for i in ids)))
        if states not in self.seen:
            firsts = {word[pos] for _, word, pos in states if word}
            ok = [i for ch in firsts for i in self.by_first[ch] if advance(self.grammar, states, self.text[i])]
            if any(slot == len(self.grammar) for slot, _, _ in states):
                ok.append(self.eos)
            self.seen[states] = ok
        return self.seen[states]

    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, -math.inf)
        for row, ids in enumerate(input_ids[:, self.prompt_len:].tolist()):
            mask[row, [self.eos] if self.eos in ids else self.allowed(ids)] = 0
        return scores + mask


# ---------- 5. The model ----------
class Model:
    def __init__(self, name=MODEL):
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def ask(self, chats, grammar=None, temperature=0, max_new=60, batch=12):
        """Returns the replies and the number of tokens written for each."""
        replies, written, masker = [], [], None
        for i in range(0, len(chats), batch):
            x = self.tok.apply_chat_template(chats[i:i + batch], add_generation_prompt=True, tokenize=True,
                                             padding=True, return_dict=True, return_tensors="pt").to(self.device)
            n = x["input_ids"].shape[1]
            if grammar:
                masker = masker or GrammarMask(grammar, self.tok, n)
                masker.prompt_len = n
            how = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature else \
                dict(do_sample=False, temperature=None, top_p=None, top_k=None)
            y = self.model.generate(**x, max_new_tokens=max_new, repetition_penalty=1.0,
                                    logits_processor=[masker] if grammar else None, **how)[:, n:]
            replies += [t.strip() for t in self.tok.batch_decode(y, skip_special_tokens=True)]
            written += (y != self.tok.pad_token_id).sum(dim=1).tolist()
        return replies, written


def with_retries(model, chats, extra=2):
    """Ask, check, and send the error back to the model, up to `extra` more times."""
    chats = [list(c) for c in chats]
    replies, calls, written, todo = [""] * len(chats), [0] * len(chats), [0] * len(chats), list(range(len(chats)))
    for _ in range(1 + extra):
        if not todo:
            break
        got, tokens = model.ask([chats[i] for i in todo])
        still = []
        for i, reply, t in zip(todo, got, tokens):
            replies[i], calls[i], written[i] = reply, calls[i] + 1, written[i] + t
            error = check(reply)[1]
            if error:
                chats[i] += [{"role": "assistant", "content": reply},
                             {"role": "user", "content": f"That reply was rejected ({error}). Send only the corrected JSON."}]
                still.append(i)
        todo = still
    return replies, calls, written


# ---------- 6. The experiment ----------
def score(replies, messages):
    rows = []
    for reply, (_, _, truth) in zip(replies, messages):
        data, error = check(reply)
        rows.append({"parses": not (error or "").startswith("not JSON"), "valid": data is not None,
                     "correct": data == truth,
                     "invented": truth["days"] is None and data is not None and data["days"] is not None})
    return {k: np.array([r[k] for r in rows], float) for k in rows[0]}


def by_wording(values, messages):
    """One average per wording. Messages from one wording are near copies, so the wording is what we count."""
    w = np.array([m[0] for m in messages])
    return np.array([values[w == k].mean() for k in range(len(WORDINGS))])


def main():
    torch.manual_seed(0)
    messages = make_messages()
    chats = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}] for _, text, _ in messages]
    no_days = sum(truth["days"] is None for _, _, truth in messages)
    model = Model()
    print(f"{MODEL} on {model.device}; {len(messages)} messages from {len(WORDINGS)} wordings, {no_days} give no days\n")

    ones = [1] * len(chats)
    runs = {"prompt only": (*model.ask(chats), ones),
            "prompt only, temperature 1": (*model.ask(chats, temperature=1.0), ones)}
    replies, calls, written = with_retries(model, chats)
    runs["prompt + up to 2 retries"] = (replies, written, calls)
    runs["constrained"] = (*model.ask(chats, grammar=make_grammar()), ones)
    runs["constrained, null forbidden"] = (*model.ask(chats, grammar=make_grammar(allow_null=False)), ones)

    print("--- 1. Counts")
    print(f"{'':<30}{'parses':>8}{'valid':>8}{'correct':>9}{'invented days':>15}{'calls':>8}{'written':>9}")
    got = {}
    for name, (replies, written, calls) in runs.items():
        g = got[name] = score(replies, messages)
        print(f"{name:<30}{g['parses'].sum():>8.0f}{g['valid'].sum():>8.0f}{g['correct'].sum():>9.0f}"
              f"{g['invented'].sum():>15.0f}{np.mean(calls):>8.2f}{np.mean(written):>9.1f}")

    print("\n--- 2. Change in the share of messages, with a 95% range over wordings")
    for old, new, what in (("prompt only", "prompt only, temperature 1", "valid"),
                           ("prompt only", "prompt + up to 2 retries", "valid"),
                           ("prompt only", "prompt + up to 2 retries", "correct"),
                           ("prompt only", "constrained", "valid"),
                           ("prompt only", "constrained", "correct"),
                           ("prompt + up to 2 retries", "constrained", "correct"),
                           ("constrained", "constrained, null forbidden", "correct")):
        gain, lo, hi = bootstrap_diff(by_wording(got[old][what], messages), by_wording(got[new][what], messages))
        print(f"{what:<8} {old} -> {new}: {gain:+.3f} ({lo:+.3f} to {hi:+.3f})")

    print("\n--- 3. Why replies were not valid, and replies that were valid but wrong")
    for name, (replies, _, _) in runs.items():
        errors = [check(r)[1] for r in replies]
        print(f"\n[{name}] {dict(Counter(e.split(':')[0] for e in errors if e))}")
        for r in [r for r, e in zip(replies, errors) if e][:3]:
            print(f"   invalid: {r!r}")
        wrong = [(m, r) for m, r, e in zip(messages, replies, errors) if not e and check(r)[0] != m[2]]
        for (_, text, truth), r in wrong[:3]:
            print(f"   {text}\n      got {r}\n      not {json.dumps(truth)}")


if __name__ == "__main__":
    main()
