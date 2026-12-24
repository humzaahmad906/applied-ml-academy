"""Answers you can check: citations, "I don't know", passage position, and dates.

python code/answers_lab.py path/to/dev-v2.0.json                       # everything, full size
python code/answers_lab.py path/to/dev-v2.0.json --parts checker       # needs no model
python code/answers_lab.py path/to/dev-v2.0.json --parts refuse --per-kind 50 --device cpu
"""
import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from bm25_lab import BM25, bootstrap_diff, tokenize
from testing_lab import wilson

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REFUSAL = "I don't know"
IMAGES = Path(__file__).resolve().parent.parent / "images"


# ---------- 1. The prompt ----------
def build_prompt(question, passages, may_refuse=True, extra=""):
    """Rules, then numbered passages, then the question."""
    rules = ["Answer the question using only the passages below.",
             "Write one short sentence, then the number of the passage you used in square brackets, like [1]."]
    if may_refuse:
        rules.append(f"If the passages do not contain the answer, write exactly: {REFUSAL}")
    if extra:
        rules.append(extra)
    numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
    return "\n".join(rules) + f"\n\nPassages:\n\n{numbered}\n\nQuestion: {question}"


def refused(answer):
    text = answer.strip().lower().replace("\u2019", "'")
    return text.startswith(("i don't know", "i do not know"))


# ---------- 2. Check the citations with plain code ----------
CITE = r"\[(\d+(?:\s*,\s*\d+)*)\]"
STOP = set("a an and are as at be been by did do does for from had has have he her his how i in is it its of on "
           "or she that the their them there these they this those to was were what when where which who whom "
           "whose why will with passage passages according".split())


def split_sentences(answer):
    # "It opened in 1912. [2]" -> keep the citation with the sentence it follows
    text = re.sub(r"([.!?])\s*((?:\[[\d,\s]+\]\s*)+)", r" \2\1 ", answer.strip())
    # do not cut after "Dr." or an initial such as "J."
    end = r"(?<=[.!?])(?<!\bDr\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bSt\.)(?<!\b[A-Z]\.)\s+(?=[A-Z0-9\"'])"
    return [s.strip() for s in re.split(end, text) if re.search(r"\w", s)]


def check_citations(answer, passages, min_overlap=0.6):
    """Find sentences whose citation is absent, points nowhere, or does not match its passage."""
    if refused(answer):
        return {"ok": True, "refused": True, "sentences": []}
    rows = []
    for sentence in split_sentences(answer):
        cited = [int(n) for group in re.findall(CITE, sentence) for n in group.split(",")]
        words = set(tokenize(re.sub(CITE, " ", sentence))) - STOP
        found = set()
        for n in cited:
            if 1 <= n <= len(passages):
                found |= words & set(tokenize(passages[n - 1]))
        overlap = len(found) / len(words) if words else 0.0
        numbers = {w for w in words if any(c.isdigit() for c in w)}
        if not cited:
            problem = "no citation"
        elif any(not 1 <= n <= len(passages) for n in cited):
            problem = "passage does not exist"
        elif numbers - found:
            problem = "number not in passage"
        elif overlap < min_overlap:
            problem = "words not in passage"
        else:
            problem = None
        rows.append({"text": sentence, "cited": cited, "overlap": overlap, "problem": problem})
    return {"ok": bool(rows) and all(r["problem"] is None for r in rows), "refused": False, "sentences": rows}


# ---------- 3. The model ----------
class Reader:
    def __init__(self, device="auto", name=MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        best = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = best if device == "auto" else device
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(self.device).eval()

    def _batches(self, prompts, size):
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                              add_generation_prompt=True) for p in prompts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))      # similar lengths together
        for start in range(0, len(order), size):
            ids = order[start:start + size]
            yield ids, self.tok([texts[i] for i in ids], return_tensors="pt", padding=True).to(self.device)

    def ask(self, prompts, size=8, max_new_tokens=48):
        """Greedy answers, each with its average log probability per token."""
        out = [None] * len(prompts)
        for ids, enc in self._batches(prompts, size):
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          temperature=None, top_p=None, top_k=None,
                                          output_scores=True, return_dict_in_generate=True)
            logp = self.model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True)
            new = gen.sequences[:, enc["input_ids"].shape[1]:]
            for i, tokens, lp in zip(ids, new.tolist(), logp.float().cpu().numpy()):
                stop = next((j + 1 for j, t in enumerate(tokens) if t == self.tok.eos_token_id), len(tokens))
                out[i] = (self.tok.decode(tokens[:stop], skip_special_tokens=True).strip(), float(lp[:stop].mean()))
        return out

    def yes_score(self, prompts, size=8):
        """log P(Yes) - log P(No) for the first word of the reply."""
        yes, no = (self.tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No"))
        out = [None] * len(prompts)
        for ids, enc in self._batches(prompts, size):
            with self.torch.no_grad():
                last = self.model(**enc, logits_to_keep=1).logits[:, -1].float()
            for i, s in zip(ids, (last[:, yes] - last[:, no]).tolist()):
                out[i] = s
        return out


# ---------- 4. Data: SQuAD 2.0 dev, one question per paragraph ----------
def load_squad(path, seed=0):
    rng = random.Random(seed)
    rows, paragraphs = [], defaultdict(list)
    for article in json.loads(Path(path).read_text())["data"]:
        for para in article["paragraphs"]:
            paragraphs[article["title"]].append(para["context"])
            want = rng.random() < 0.5                     # choose the kind first, so both are equally common
            pool = [q for q in para["qas"] if q["is_impossible"] == want]
            if pool:
                q = rng.choice(pool)
                rows.append({"title": article["title"], "context": para["context"], "question": q["question"].strip(),
                             "answers": sorted({a["text"] for a in q["answers"]}), "answerable": not want})
    rng.shuffle(rows)
    return rows, paragraphs


def split_by_article(rows, per_kind_tune, per_kind_test, seed=0):
    """Whole articles go to one side, so no topic is on both."""
    titles = sorted({r["title"] for r in rows})
    random.Random(seed).shuffle(titles)
    tune_titles = set(titles[:len(titles) // 3])

    def take(keep, n):
        kept = [r for r in rows if keep(r["title"])]
        return [r for kind in (True, False) for r in [x for x in kept if x["answerable"] == kind][:n]]
    return take(lambda t: t in tune_titles, per_kind_tune), take(lambda t: t not in tune_titles, per_kind_test)


def clean(text):
    return " " + " ".join(w for w in tokenize(text) if w not in ("a", "an", "the")) + " "


def is_right(answer, golds):
    """The expected text appears, as whole words, in the answer."""
    body = clean(re.sub(CITE, " ", answer))
    return any(clean(g) in body for g in golds)


def rate(flags):
    if not len(flags):
        return "none"
    lo, hi = wilson(int(sum(flags)), len(flags))
    return f"{100 * np.mean(flags):5.1f}% ({100 * max(lo, 0):.0f} to {100 * min(hi, 1):.0f})"


# ---------- 5. Experiment 1: wrong answers against needless refusals ----------
def outcomes(rows, answers, refuse):
    ans = np.array([r["answerable"] for r in rows])
    good = np.array([is_right(a, r["answers"]) if r["answerable"] else False for r, a in zip(rows, answers)])
    said = ~np.asarray(refuse)
    return {"right": good & said, "needless": ans & ~said, "wrong_real": ans & said & ~good,
            "made_up": ~ans & said, "answerable": ans}


def show_outcomes(name, o):
    a = o["answerable"]
    print(f"{name:<34} right {rate(o['right'][a])}  wrong {rate(o['wrong_real'][a])}  "
          f"needless refusal {rate(o['needless'][a])} | made up {rate(o['made_up'][~a])}")


def cost(o, wrong=4.0, refusal=1.0):
    return wrong * (o["wrong_real"] | o["made_up"]) + refusal * o["needless"]


def experiment_refuse(reader, rows, per_kind):
    print("\n=== Experiment 1: wrong answers against needless refusals ===")
    tune, test = split_by_article(rows, per_kind // 2, per_kind)
    print(f"tune: {len(tune)} questions, {len({r['title'] for r in tune})} articles; "
          f"test: {len(test)} questions, {len({r['title'] for r in test})} articles; half have no answer")
    check = ("Passage:\n\n{c}\n\nQuestion: {q}\n\nDoes the passage contain the answer to this question? "
             "Reply with only Yes or No.")
    data = {}
    for name, part in (("tune", tune), ("test", test)):
        loose = reader.ask([build_prompt(r["question"], [r["context"]], may_refuse=False) for r in part])
        strict = reader.ask([build_prompt(r["question"], [r["context"]]) for r in part])
        yes = reader.yes_score([check.format(c=r["context"], q=r["question"]) for r in part])
        data[name] = {"loose": [a for a, _ in loose], "strict": [a for a, _ in strict],
                      "sure": np.array([s for _, s in loose]), "yes": np.array(yes)}

    def gated(name, part, signal, t):
        d = data[name]
        return outcomes(part, d["loose"], (d[signal] < t) | np.array([refused(a) for a in d["loose"]]))

    d = data["test"]
    loose = outcomes(test, d["loose"], [refused(a) for a in d["loose"]])
    strict = outcomes(test, d["strict"], [refused(a) for a in d["strict"]])
    never = outcomes(test, d["loose"], [True] * len(test))
    gates = {}
    for price in (4, 1):                                   # a wrong answer costs this many needless refusals
        # pick the signal and the cut-off on the tuning articles only; the last option is "refuse everything"
        options = [(cost(gated("tune", tune, s, t), price).mean(), s, t) for s in ("sure", "yes")
                   for t in [*np.quantile(data["tune"][s], np.linspace(0, 1, 41)), np.inf]]
        c, signal, t = min(options, key=lambda o: o[0])
        gates[price] = gated("test", test, signal, t)
        print(f"\nPrice {price}:1. {len(options)} options tried on the tuning articles, "
              f"best: '{signal}' at {t:.3f}, cost {c:.3f}. On the test articles:")
        for name, o in (("not allowed to refuse", loose), ("told it may refuse", strict),
                        ("tuned cut-off", gates[price]), ("always refuse", never)):
            print(f"  {name:<24} average cost {cost(o, price).mean():.3f}")
        for name, x, y in (("may refuse - not allowed", loose, strict), ("cut-off - may refuse", strict, gates[price]),
                           ("cut-off - always refuse", never, gates[price])):
            diff, lo, hi = bootstrap_diff(cost(x, price), cost(y, price))
            print(f"  {name:<26} {diff:+.3f}  (95% range {lo:+.3f} to {hi:+.3f})")
    print()
    for name, o in (("not allowed to refuse", loose), ("told it may refuse", strict), ("cut-off tuned at 1:1", gates[1])):
        show_outcomes(name, o)

    ans = np.array([r["answerable"] for r in test])
    print("\nHow often does each signal rank an answerable question above an unanswerable one? (0.5 = coin flip)")
    for s in ("sure", "yes"):
        x, y = d[s][ans][:, None], d[s][~ans][None, :]
        value, lo, hi = auc_range(np.mean((x > y) + 0.5 * (x == y)), ans.sum(), (~ans).sum())
        print(f"  {s:<5} {value:.3f}  (95% range {lo:.2f} to {hi:.2f})")

    print("\nThe trade on the test articles (refuse below a cut-off on each signal)")
    curves = {}
    for s in ("sure", "yes"):
        points = [gated("test", test, s, c) for c in np.quantile(d[s], np.linspace(0, 1, 21))]
        curves[s] = [(100 * o["needless"][ans].mean(), 100 * o["made_up"][~ans].mean()) for o in points]
        print(f"  {s:<5} needless/made up: " + "  ".join(f"{x:.0f}/{y:.0f}" for x, y in curves[s][::2]))
    plot_trade(curves, {name: (100 * o["needless"][ans].mean(), 100 * o["made_up"][~ans].mean()) for name, o in
                        (("Not allowed to refuse", loose), ("Told it may refuse", strict),
                         ("Cut-off tuned at 1:1", gates[1]))})

    print("\nThe surest made-up answers (not allowed to refuse):")
    for i in [i for i in np.argsort(-d["sure"]) if not ans[i]][:3]:
        print(f"  Q: {test[i]['question']}\n  A: {d['loose'][i]}   (typical token probability "
              f"{np.exp(d['sure'][i]):.2f})\n     passage: {test[i]['context'][:700]}")

    said = [i for i in range(len(test)) if not refused(d["strict"][i])]
    ok = np.array([check_citations(d["strict"][i], [test[i]["context"]])["ok"] for i in said])
    has = np.array([bool(re.search(CITE, d["strict"][i])) for i in said])
    real = ans[said]
    print(f"\nTold it may refuse, {len(said)} answers given: has any citation {rate(has)}")
    print(f"  passes check_citations: answerable {rate(ok[real])}, no answer in the passage {rate(ok[~real])}")
    print("Made-up answers that pass the citation check:")
    for i in [i for i, k in zip(said, ok) if k and not ans[i]][:5]:
        print(f"  Q: {test[i]['question']}\n  A: {d['strict'][i]}   "
              f"\n     passage: {test[i]['context'][:700]}")


def auc_range(a, n1, n0, z=1.96):
    """Hanley and McNeil (1982) standard error for a ranking score."""
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    se = np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))
    return a, a - z * se, a + z * se


def plot_trade(curves, points):
    import matplotlib
    matplotlib.use("svg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for s, label, colour in (("sure", "Cut-off on answer probability", "#c2571a"),
                             ("yes", "Cut-off on the Yes/No check", "#1f5fa8")):
        ax.plot(*zip(*curves[s]), color=colour, lw=2, label=label)
    for (name, (x, y)), marker in zip(points.items(), "osD"):
        ax.plot(x, y, marker, color="#222222", ms=8, label=name, ls="none")
    ax.plot([0, 100], [100, 0], ":", color="#999999", label="Refusing at random")
    ax.set(xlabel="Needless refusals (% of answerable questions)",
           ylabel="Made-up answers (% of questions with no answer)", xlim=(-2, 102), ylim=(-2, 102))
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(IMAGES / "refusal-trade.svg")


# ---------- 6. Experiment 2: move the right passage from place 1 to place 10 ----------
def experiment_position(reader, rows, paragraphs, n, places):
    print("\n=== Experiment 2: where the right passage sits ===")
    cases = []
    for r in rows:
        if not r["answerable"]:
            continue
        others = {i: p for i, p in enumerate(paragraphs[r["title"]])
                  if p != r["context"] and not any(clean(g) in clean(p) for g in r["answers"])}
        if len(others) >= 9:
            near = [others[i] for i, _ in BM25(others).search(r["question"], 9)]
            if len(near) == 9:
                cases.append((r, near))
        if len(cases) == n:
            break
    print(f"{len(cases)} questions, 9 wrong passages each, from the same article")
    alone = reader.ask([build_prompt(r["question"], [r["context"]]) for r, _ in cases])
    print(f"right passage alone       right {rate([is_right(a, r['answers']) for (r, _), (a, _) in zip(cases, alone)])}"
          f"  refused {rate([refused(a) for a, _ in alone])}")
    right, cited, said_no, kept = np.zeros((n, 10)), np.zeros((n, 10)), np.zeros((n, 10)), []
    for place in [p - 1 for p in places]:
        lists = [near[:place] + [r["context"]] + near[place:] for r, near in cases]
        replies = reader.ask([build_prompt(r["question"], ps) for (r, _), ps in zip(cases, lists)], size=4)
        for i, ((r, _), (a, _), ps) in enumerate(zip(cases, replies, lists)):
            right[i, place] = is_right(a, r["answers"])
            said_no[i, place] = refused(a)
            cited[i, place] = re.findall(CITE, a) == [str(place + 1)]
            kept.append({"case": i, "place": place, "answer": a, "passages": ps, "right": bool(right[i, place]),
                         "cited": bool(cited[i, place]), "golds": r["answers"], "question": r["question"]})
        print(f"place {place + 1:>2}   right {rate(right[:, place])}   refused {rate(said_no[:, place])}   "
              f"cites the right passage {rate(cited[:, place])}")
    first, last = right[:, places[0] - 1], right[:, places[-1] - 1]
    middle = right[:, [p - 1 for p in places if 4 <= p <= 7]].mean(1)
    for name, a, b in (("first - middle", middle, first), ("last - middle", middle, last), ("first - last", last, first)):
        diff, lo, hi = bootstrap_diff(a, b)
        print(f"right, {name:<15} {100 * diff:+.1f} points  (95% range {100 * lo:+.1f} to {100 * hi:+.1f})")
    replies = [k for k in kept if not refused(k["answer"])]
    passes = np.array([check_citations(k["answer"], k["passages"])["ok"] for k in replies])
    good = np.array([k["right"] for k in replies])
    print(f"{len(replies)} answers that were not refusals: right when check_citations passes {rate(good[passes])}, "
          f"right when it fails {rate(good[~passes])}")
    plot_position(right, cited, places)
    print("\nAnswers for the first five questions:")
    for k in kept:
        if k["case"] < 5:
            print(f"  case {k['case']} place {k['place'] + 1}: {k['question']} -> {k['answer']} (expected {k['golds'][0]})")


def plot_position(right, cited, places):
    import matplotlib
    matplotlib.use("svg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.array(places)
    right, cited = right[:, x - 1], cited[:, x - 1]
    for grid, label, colour in ((right, "Answer is right", "#1f5fa8"), (cited, "Cites the right passage", "#c2571a")):
        bounds = np.array([wilson(int(c), len(grid)) for c in grid.sum(0)]) * 100
        ax.fill_between(x, bounds[:, 0], bounds[:, 1], color=colour, alpha=0.13, lw=0)
        ax.plot(x, 100 * grid.mean(0), "o-", color=colour, lw=2, label=label)
    ax.set(xlabel="Place of the right passage among 10", ylabel="% of questions", ylim=(0, 100), xticks=range(1, 11))
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(IMAGES / "position.svg")


# ---------- 7. What does check_citations catch? ----------
def experiment_checker(rows, paragraphs, seed=0):
    """No model here. Take true sentences from the passages, damage them in known ways, and see what is flagged."""
    print("\n=== Experiment 3: what the citation check catches (no model) ===")
    rng = random.Random(seed)
    cases, golds = [], defaultdict(set)
    for r in rows:
        if r["answerable"]:
            golds[r["title"]].update(r["answers"])
    for r in rows:
        if not r["answerable"]:
            continue
        gold = max(r["answers"], key=len)
        sentence = next((x for x in split_sentences(r["context"]) if gold in x), None)
        others = [p for p in paragraphs[r["title"]] if p != r["context"]]
        swaps = sorted(g for g in golds[r["title"]] if g not in r["answers"] and clean(g) not in clean(sentence or ""))
        if sentence and len(others) >= 9 and swaps:
            passages = rng.sample(others, 9)
            place = rng.randrange(10)
            passages.insert(place, r["context"])
            cases.append({"text": sentence.rstrip(".!?"), "gold": gold, "swap": rng.choice(swaps),
                          "place": place + 1, "other": rng.choice([p for p in range(1, 11) if p != place + 1]),
                          "passages": passages})

    def negate(c):
        verbs = r"\b(is|are|was|were|has|have|had|can|could|will|would|did|does)\b"
        text = re.sub(verbs, r"\1 not", c["text"], count=1)
        return f"{text} [{c['place']}]." if text != c["text"] else None

    def new_number(c):
        text = re.sub(r"\b\d+\b", lambda m: str(int(m[0]) + 1), c["text"], count=1)
        return f"{text} [{c['place']}]." if text != c["text"] else None

    damage = [("nothing changed", lambda c: f"{c['text']} [{c['place']}]."),
              ("citation removed", lambda c: f"{c['text']}."),
              ("cites passage 11 of 10", lambda c: f"{c['text']} [11]."),
              ("cites another real passage", lambda c: f"{c['text']} [{c['other']}]."),
              ("first number raised by 1", new_number),
              ("answer swapped for another", lambda c: f"{c['text'].replace(c['gold'], c['swap'])} [{c['place']}]."),
              ("'not' added", negate)]
    print(f"{len(cases)} true sentences, one per question. Share flagged after each kind of damage:")
    for name, change in damage:
        flags = [not check_citations(a, c["passages"])["ok"] for a, c in ((change(c), c) for c in cases) if a]
        print(f"  {name:<28} n={len(flags):<4} {rate(flags)}")
    print("Examples that got through:")
    for name, change in (damage[5], damage[6]):
        found = [(c, change(c)) for c in cases if len(c["text"]) < 110]
        for c, a in [(c, a) for c, a in found if a and check_citations(a, c["passages"])["ok"]][:3]:
            print(f"  {name}\n    true:    {c['text']}\n    damaged: {a}")


# ---------- 8. Experiment 4: two passages that disagree ----------
FACTS = [("What is the daily meal allowance for travel?", "The daily meal allowance for travel is {} dollars.", 45, 60),
         ("How many days do customers have to return an item?", "Customers have {} days to return an item.", 30, 14),
         ("What is the maximum file size for uploads?", "The maximum file size for uploads is {} megabytes.", 25, 50),
         ("How many days of parental leave do staff get?", "Staff get {} days of parental leave.", 90, 120),
         ("What is the speed limit on the site?", "The speed limit on the site is {} km per hour.", 20, 15),
         ("How long is the warranty on the pump?", "The warranty on the pump is {} months.", 12, 24),
         ("What temperature should the cold room be kept at?", "The cold room should be kept at {} degrees.", 4, 2),
         ("How many people can the main hall hold?", "The main hall can hold {} people.", 300, 250),
         ("What is the late payment fee?", "The late payment fee is {} dollars.", 15, 35),
         ("How many characters must a password have?", "A password must have {} characters.", 8, 12),
         ("How often are backups taken?", "Backups are taken every {} hours.", 24, 6),
         ("What is the minimum order for free delivery?", "The minimum order for free delivery is {} dollars.", 50, 75),
         ("How many vacation days do new staff get?", "New staff get {} vacation days.", 18, 22),
         ("What pressure should the tyres have?", "The tyres should have a pressure of {} psi.", 32, 36),
         ("How long are security recordings kept?", "Security recordings are kept for {} days.", 28, 60),
         ("How many requests per minute does the API allow?", "The API allows {} requests per minute.", 100, 80),
         ("What is the referral bonus?", "The referral bonus is {} dollars.", 500, 750),
         ("How many guests may a member bring?", "A member may bring {} guests.", 3, 5),
         ("How many minutes does the battery last?", "The battery lasts {} minutes.", 90, 110),
         ("What is the deposit for a locker?", "The deposit for a locker is {} dollars.", 10, 40)]


def experiment_dates(reader):
    print("\n=== Experiment 4: two passages that disagree (20 facts we wrote, each used 4 ways) ===")
    rule = "If passages disagree, use the one with the latest date."
    results = {}
    for name in ("no dates", "dates", "dates and a rule", "old version removed by code"):
        prompts, keys = [], []
        for f, (q, text, a, b) in enumerate(FACTS):
            for old, new in ((a, b), (b, a)):                 # each value is the new one once
                for new_first in (True, False):
                    stamp = ("", "") if name == "no dates" else ("(Updated 2023-02-10) ", "(Updated 2026-05-18) ")
                    pair = [stamp[0] + text.format(old), stamp[1] + text.format(new)]
                    if name == "old version removed by code":
                        pair = pair[1:]
                    elif new_first:
                        pair.reverse()
                    prompts.append(build_prompt(q, pair, extra=rule if "rule" in name else ""))
                    keys.append((f, new_first, old, new))
        table = np.zeros((len(FACTS), 2, 2))                  # fact, new_first, only-new / anything else
        seen, odd = defaultdict(int), []
        for (f, new_first, old, new), (a, _) in zip(keys, reader.ask(prompts)):
            numbers = set(re.findall(r"\d+", re.sub(CITE, " ", a)))
            ok = str(new) in numbers and str(old) not in numbers
            table[f, int(new_first)] += np.array([ok, not ok]) / 2
            seen["new" if ok else "both" if {str(new), str(old)} <= numbers else "old" if str(old) in numbers
                 else "refused" if refused(a) else "other"] += 1
            if not {str(new), str(old)} & numbers and not refused(a):
                odd.append(a)
        results[name] = table[:, :, 0]
        print(f"{name:<28} gives only the new value: new passage first {100 * table[:, 1, 0].mean():.0f}%, "
              f"last {100 * table[:, 0, 0].mean():.0f}%, together {100 * table[:, :, 0].mean():.0f}%   {dict(seen)}")
        for a in odd[:3]:
            print(f"    neither value: {a!r}")
    for a, b in (("no dates", "dates"), ("dates", "dates and a rule"),
                 ("dates and a rule", "old version removed by code")):
        diff, lo, hi = bootstrap_diff(results[a].mean(1), results[b].mean(1))
        print(f"{b} - {a}: {100 * diff:+.0f} points  (95% range {100 * lo:+.0f} to {100 * hi:+.0f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("squad")
    ap.add_argument("--parts", nargs="+", default=["refuse", "position", "checker", "dates"])
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--per-kind", type=int, default=200, help="test questions with an answer, and without")
    ap.add_argument("--questions", type=int, default=100, help="questions in the position test")
    ap.add_argument("--places", type=int, nargs="+", default=list(range(1, 11)))
    args = ap.parse_args()
    parts = args.parts
    rows, paragraphs = load_squad(args.squad)
    print(f"SQuAD 2.0 dev: {len(paragraphs)} articles, {sum(map(len, paragraphs.values()))} paragraphs, "
          f"{len(rows)} questions kept (one per paragraph), {sum(r['answerable'] for r in rows)} answerable")
    if parts != ["checker"]:
        reader = Reader(args.device)
        print(f"model {MODEL} on {reader.device}")

    def timed(fn, *args):
        start = time.perf_counter()
        result = fn(*args)
        print(f"[{(time.perf_counter() - start) / 60:.1f} minutes]")
        return result
    if "refuse" in parts:
        timed(experiment_refuse, reader, rows, args.per_kind)
    if "position" in parts:
        timed(experiment_position, reader, rows, paragraphs, args.questions, args.places)
    if "checker" in parts:
        timed(experiment_checker, rows, paragraphs)
    if "dates" in parts:
        timed(experiment_dates, reader)


if __name__ == "__main__":
    main()
