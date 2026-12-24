"""Not run yet: no experiment in this file has been run, so lesson 7.15 states no results from it.

Test a RAG system in parts: search, context, answer, faithfulness, and a gate for changes.

python code/rag_eval_lab.py dev-v2.0.json --parts judge            # damage true sentences, see what the judge notices
python code/rag_eval_lab.py dev-v2.0.json --parts breaks sizes     # break the system in three ways, then test the gate
python code/rag_eval_lab.py --parts sheet                          # write claims for a person to label (after breaks)
python code/rag_eval_lab.py --parts agreement                      # compare the judge with those labels
"""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from answers_lab import CITE, Reader, build_prompt, check_citations, clean, is_right, load_squad, rate, refused, \
    split_by_article, split_sentences
from bm25_lab import BM25, CountOverlap, bootstrap_diff
from testing_lab import kappa, mcnemar, wilson

JUDGE = "Qwen/Qwen2.5-1.5B-Instruct"
HERE = Path(__file__).resolve().parent
ROWS = HERE / "results" / "rag_eval_rows.json"            # every answer, so nothing has to be run twice
SHEET = HERE / "labels" / "claims_to_label.csv"           # a person fills in the "label" column
VERDICTS = HERE / "labels" / "judge_verdicts.json"        # kept apart, so the person does not see them


# ---------- 1. Faithfulness: split into claims, then judge each one ----------
JUDGE_PROMPT = """You check whether a claim is supported by some passages.

Passages:

{passages}

Question that was asked: {question}
Claim: {claim}

Is every part of the claim stated in the passages, or does it follow directly from them?
Do not use your own knowledge. If the passages say the opposite, or do not say, reply No.
Reply with only Yes or No."""

_judge = None


def default_judge():
    """Load the judge once, the first time somebody needs it."""
    global _judge
    if _judge is None:
        _judge = Reader(name=JUDGE)
    return _judge


def split_claims(answer):
    """One claim per sentence, without the [1] pointers. A refusal makes no claims."""
    if refused(answer):
        return []
    claims = [" ".join(re.sub(CITE, " ", s).split()) for s in split_sentences(answer)]
    return [c for c in claims if re.search(r"\w", c)]


def supported(items, judge, cutoff=0.0):
    """items: (claim, passages, question). True where the judge finds Yes likelier than No."""
    prompts = [JUDGE_PROMPT.format(passages="\n\n".join(passages), question=question or "(not given)", claim=claim)
               for claim, passages, question in items]
    return [score > cutoff for score in judge.yes_score(prompts, size=4)]


def faithfulness(answer, passages, question="", judge=None):
    """Share of claims that the passages support. NaN when there are no claims, for example a refusal."""
    claims = split_claims(answer)
    if not claims:
        return float("nan")
    return float(np.mean(supported([(c, passages, question) for c in claims], judge or default_judge())))


# ---------- 2. The gate ----------
def gate(old, new, must_pass=(), max_drop=None, rounds=10_000):
    """May this change ship? old and new hold one score per question, same order, higher is better.

    must_pass: positions that must not get worse. max_drop: if set, also block when a drop this big is possible.
    """
    old, new = np.asarray(old, float), np.asarray(new, float)
    if old.shape != new.shape or old.ndim != 1 or not len(old):
        raise ValueError("old and new must be two lists with the same questions")
    if np.isnan(old).any() or np.isnan(new).any():
        raise ValueError("a score is NaN: decide what a refusal is worth before you call the gate")
    if any(new[i] < old[i] for i in must_pass):
        return False
    _, lo, hi = bootstrap_diff(old, new, rounds=rounds)
    if hi < 0:                                              # clearly worse
        return False
    return max_drop is None or bool(lo > -max_drop)


# ---------- 3. A small RAG system, and three ways to break it ----------
def loose_prompt(question, passages):
    """Same layout, but the rules that keep the answer inside the passages are gone."""
    numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
    return ("Answer the question in one short sentence. The passages below may help. Always give an answer."
            f"\n\nPassages:\n\n{numbered}\n\nQuestion: {question}")


def first_words(text, n):
    return text if n is None else " ".join(text.split()[:n])


def systems(docs):
    """name -> (search engine, words kept from each passage, prompt)"""
    good, bad = BM25(docs), CountOverlap(docs)              # CountOverlap is the word counter from lesson 7.6
    return {"working": (good, None, build_prompt),
            "worse search": (bad, None, build_prompt),
            "cut context": (good, 40, build_prompt),
            "looser prompt": (good, None, loose_prompt)}


def where_it_failed(r):
    """The first step that went wrong, for a question that has an answer."""
    if r["right"]:
        return "fine" if r["sent"] else "right without the evidence"
    if not r["found"]:
        return "search missed it"
    if not r["sent"]:
        return "cut before the model saw it"
    if r["refused"]:
        return "needless refusal"
    return "supported, but not the answer" if r["faithful"] == 1 else "not supported"


def run_system(name, engine, keep, prompt, questions, docs, ids, reader, k):
    found_ids = [[d for d, _ in engine.search(q["question"], k)] for q in questions]
    sent = [[first_words(docs[d], keep) for d in ranked] for ranked in found_ids]
    replies = reader.ask([prompt(q["question"], p) for q, p in zip(questions, sent)], size=4)
    rows = []
    for i, (q, ranked, passages, (answer, _)) in enumerate(zip(questions, found_ids, sent, replies)):
        gold = ids[q["context"]]
        found = q["answerable"] and gold in ranked
        shown = found and is_right(passages[ranked.index(gold)], q["answers"])
        rows.append({"system": name, "id": i, "question": q["question"], "answerable": q["answerable"],
                     "expected": q["answers"], "passages": passages, "answer": answer, "found": bool(found),
                     "sent": bool(shown), "refused": refused(answer),
                     "right": q["answerable"] and is_right(answer, q["answers"])})
    return rows


def judge_rows(rows, judge):
    """Judge every claim of every answer in batches, and add the results to the rows."""
    items, owner = [], []
    for i, r in enumerate(rows):
        r["claims"], r["verdicts"] = split_claims(r["answer"]), []
        for c in r["claims"]:
            items.append((c, r["passages"], r["question"]))
            owner.append(i)
    for i, v in zip(owner, supported(items, judge)):
        rows[i]["verdicts"].append(bool(v))
    for r in rows:
        r["faithful"] = float(np.mean(r["verdicts"])) if r["verdicts"] else None


# name -> (which questions it uses, pass or fail for one row); a pass is always the good outcome
MEASURES = {"found by search": (True, lambda r: r["found"]),
            "evidence reached the model": (True, lambda r: r["sent"]),
            "right answer": (True, lambda r: r["right"]),
            "refused when no answer": (False, lambda r: r["refused"]),
            "nothing unsupported": (None, lambda r: r["faithful"] is None or r["faithful"] == 1)}


def column(rows, name):
    """One 0 or 1 per question, in question order."""
    kind, passed = MEASURES[name]
    return np.array([float(passed(r)) for r in rows if kind is None or r["answerable"] == kind])


def experiment_breaks(path, device, judge_name, per_kind, k):
    print("\n=== Experiment 2: break a working system in three known ways ===")
    questions, paragraphs = load_squad(path)
    _, test = split_by_article(questions, 0, per_kind)      # the judge test uses the other articles
    docs = dict(enumerate(sorted({p for ps in paragraphs.values() for p in ps})))
    ids = {text: d for d, text in docs.items()}
    print(f"{len(test)} questions from {len({q['title'] for q in test})} articles, {len(docs)} passages, top {k}")
    reader, by_system = Reader(device), {}
    for name, (engine, keep, prompt) in systems(docs).items():
        by_system[name] = run_system(name, engine, keep, prompt, test, docs, ids, reader, k)
    del reader
    judge = Reader(device, judge_name)
    for rows in by_system.values():
        judge_rows(rows, judge)
    ROWS.parent.mkdir(exist_ok=True)
    ROWS.write_text(json.dumps(by_system, indent=1))

    base = by_system["working"]
    real = [r for r in base if r["answerable"]]
    print("\nWorking system, questions with an answer:")
    for sent in (True, False):
        group = [r for r in real if r["sent"] == sent]
        right = sum(r["right"] for r in group)
        print(f"  evidence {'sent    ' if sent else 'not sent'}  right {right:<4} not right {len(group) - right}")
    for name, rows in by_system.items():
        counts = Counter(where_it_failed(r) for r in rows if r["answerable"])
        print(f"\n{name}: {dict(counts.most_common())}")
        answered = [r["faithful"] for r in rows if r["faithful"] is not None]
        print(f"  mean faithfulness {np.mean(answered) if answered else float('nan'):.3f} "
              f"over {len(answered)} answers; {sum(r['refused'] for r in rows)} refusals left out")
        for m in MEASURES:
            old, new = column(base, m), column(rows, m)
            line = f"  {m:<28} {rate(new)}"
            if name != "working":
                diff, lo, hi = bootstrap_diff(old, new)
                p = mcnemar(int(np.sum((old == 1) & (new == 0))), int(np.sum((old == 0) & (new == 1))))
                line += (f"   change {100 * diff:+.0f} points (95% range {100 * lo:+.0f} to {100 * hi:+.0f}), "
                         f"p = {p:.3f}   gate: {'ship' if gate(old, new) else 'BLOCK'}")
            print(line)


def experiment_sizes(tries=400, seed=0):
    """No model. How often does the gate block, for smaller tests, and when nothing really changed?"""
    print("\n=== Experiment 2b: how large a test does the gate need? ===")
    by_system = json.loads(ROWS.read_text())
    rng = np.random.default_rng(seed)
    for name in [n for n in by_system if n != "working"]:
        for m in MEASURES:
            old, new = column(by_system["working"], m), column(by_system[name], m)
            line = f"{name:<14} {m:<28}"
            for size in (25, 50, 100):
                if size > len(old):
                    continue
                blocked = false_alarm = 0
                for _ in range(tries):
                    pick = rng.integers(0, len(old), size)
                    a, b = old[pick], new[pick]
                    blocked += not gate(a, b, rounds=1000)
                    flip = rng.random(size) < 0.5           # swap old and new at random: no real difference is left
                    false_alarm += not gate(np.where(flip, b, a), np.where(flip, a, b), rounds=1000)
                line += f"  n={size}: blocks {blocked / tries:4.0%}, false alarm {false_alarm / tries:4.0%}"
            print(line)


# ---------- 4. Damage true sentences, and see what the judge notices ----------
VERBS = r"\b(is|are|was|were|has|have|had|can|could|will|would|did|does)\b"


def damaged_cases(questions, paragraphs, k=5, seed=0):
    """True sentences from the passages, each with changes that make it false."""
    rng, cases = random.Random(seed), []
    for q in questions:
        if not q["answerable"]:
            continue
        gold = max(q["answers"], key=len)
        text = next((s.rstrip(".!?") for s in split_sentences(q["context"]) if gold in s), None)
        others = [p for p in paragraphs[q["title"]] if p != q["context"] and clean(gold) not in clean(p)]
        swaps = sorted({max(o["answers"], key=len) for o in questions if o["answerable"] and o["title"] == q["title"]
                        and not is_right(text or "", o["answers"])})
        if text is None or len(others) < k or not swaps:
            continue
        other = rng.sample(others, k)
        place = rng.randrange(k)
        passages = other[:place] + [q["context"]] + other[place:k - 1]
        claims = {"nothing changed": text,
                  "'not' added": re.sub(VERBS, r"\1 not", text, count=1),
                  "first number raised by 1": re.sub(r"\b\d+\b", lambda m: str(int(m[0]) + 1), text, count=1),
                  "answer swapped for another": text.replace(gold, rng.choice(swaps))}
        made = {kind: (c + ".", passages) for kind, c in claims.items() if kind == "nothing changed" or c != text}
        made["true, but its passage is missing"] = (text + ".", other)
        cases.append((place + 1, made))
    return cases


def experiment_judge(path, device, judge_name, per_kind):
    print("\n=== Experiment 1: does the judge notice damage that we made ourselves? ===")
    questions, paragraphs = load_squad(path)
    dev, _ = split_by_article(questions, per_kind, 0)
    cases = damaged_cases(dev, paragraphs)
    print(f"{len(cases)} true sentences from {len({q['title'] for q in dev})} articles, judge {judge_name}")
    judge = Reader(device, judge_name)
    for kind in ("nothing changed", "'not' added", "first number raised by 1", "answer swapped for another",
                 "true, but its passage is missing"):
        group = [(place, *made[kind]) for place, made in cases if kind in made]
        if not group:
            continue
        by_judge = ~np.array(supported([(claim, passages, "") for _, claim, passages in group], judge))
        by_words = np.array([not check_citations(f"{claim[:-1]} [{place}].", passages)["ok"]
                             for place, claim, passages in group])
        p = mcnemar(int(np.sum(by_judge & ~by_words)), int(np.sum(by_words & ~by_judge)))
        print(f"  {kind:<34} n={len(group):<4} flagged by judge {rate(by_judge)}   by word check {rate(by_words)}"
              f"   p = {p:.3f}")


# ---------- 5. Check the judge against a person ----------
def make_sheet(n=100, seed=0):
    """Pick one claim per question, shuffled over the four systems. The label column stays empty."""
    if SHEET.exists():
        raise SystemExit(f"{SHEET} exists and may hold labels. Move it away first.")
    by_question = {}
    for rows in json.loads(ROWS.read_text()).values():
        for r in rows:
            for claim, verdict in zip(r["claims"], r["verdicts"]):
                by_question.setdefault(r["id"], []).append((claim, r, verdict))
    rng = random.Random(seed)
    picked = [rng.choice(by_question[q]) for q in sorted(by_question)]
    rng.shuffle(picked)
    SHEET.parent.mkdir(exist_ok=True)
    verdicts = {}
    with SHEET.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["id", "question", "claim", "passages", "label", "note"])
        for i, (claim, r, verdict) in enumerate(picked[:n]):
            verdicts[str(i)] = int(verdict)
            out.writerow([i, r["question"], claim, "\n\n".join(r["passages"]), "", ""])
    VERDICTS.write_text(json.dumps(verdicts))
    print(f"wrote {len(verdicts)} claims to {SHEET}. A person now writes 1 (supported) or 0 (not) in 'label'.")


def read_labels(path):
    """id -> 0 or 1. Empty labels are skipped, anything else is an error."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        labels = {r["id"]: r["label"].strip() for r in csv.DictReader(f)}
    bad = {i: v for i, v in labels.items() if v not in ("", "0", "1")}
    if bad:
        raise ValueError(f"labels must be 0, 1 or empty: {bad}")
    return {i: int(v) for i, v in labels.items() if v}


def agreement(first, second, seed=0, rounds=5000):
    """Agreement, kappa with a bootstrap range, and the two rates from lesson 7.5. `first` is the reference."""
    keys = sorted(first.keys() & second.keys())
    a, b = (np.array([d[k] for k in keys], int) for d in (first, second))
    n, good, bad = len(keys), int(a.sum()), int((1 - a).sum())
    if not good or not bad:
        return {"n": n, "supported": good, "note": "kappa needs both kinds of label"}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(rounds):
        i = rng.integers(0, n, n)
        if 0 < a[i].sum() < n:                              # a draw with only one kind of label says nothing
            values.append(kappa(a[i], b[i]))
    return {"n": n, "supported": good, "agreement": float(np.mean(a == b)), "kappa": float(kappa(a, b)),
            "kappa_range": [float(x) for x in np.percentile(values, [2.5, 97.5])],
            "accepts_supported": (int(b[a == 1].sum()), good, *wilson(int(b[a == 1].sum()), good)),
            "catches_unsupported": (int((1 - b)[a == 0].sum()), bad, *wilson(int((1 - b)[a == 0].sum()), bad))}


def experiment_agreement(second_sheet=None):
    print("\n=== Experiment 3: the judge against a person ===")
    person = read_labels(SHEET)
    if not person:
        raise SystemExit(f"No labels in {SHEET} yet. A person has to fill in the 'label' column.")
    pairs = {"person against judge": json.loads(VERDICTS.read_text())}
    if second_sheet:
        pairs["first sheet against second sheet"] = read_labels(second_sheet)
    for name, other in pairs.items():
        print(name)
        for key, value in agreement(person, other).items():
            print(f"  {key:<20} {value}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("squad", nargs="?", help="dev-v2.0.json, needed for judge and breaks")
    ap.add_argument("--parts", nargs="+", required=True, choices=["judge", "breaks", "sizes", "sheet", "agreement"])
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--judge", default=JUDGE, help="any chat model on Hugging Face")
    ap.add_argument("--per-kind", type=int, default=100, help="questions with an answer, and without")
    ap.add_argument("--k", type=int, default=5, help="passages sent to the model")
    ap.add_argument("--second-sheet", help="the same claims, labelled again")
    args = ap.parse_args()
    if {"judge", "breaks"} & set(args.parts) and not args.squad:
        ap.error("give the path to dev-v2.0.json")
    if "judge" in args.parts:
        experiment_judge(args.squad, args.device, args.judge, args.per_kind)
    if "breaks" in args.parts:
        experiment_breaks(args.squad, args.device, args.judge, args.per_kind, args.k)
    if "sizes" in args.parts:
        experiment_sizes()
    if "sheet" in args.parts:
        make_sheet()
    if "agreement" in args.parts:
        experiment_agreement(args.second_sheet)


if __name__ == "__main__":
    main()
