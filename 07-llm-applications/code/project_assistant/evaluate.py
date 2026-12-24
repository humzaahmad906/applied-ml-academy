"""Not run yet. Test the document assistant against a pass mark that was fixed in advance.

python code/project_assistant/evaluate.py DATA audit     # list the no-answer questions, so a person can check them (no model)
python code/project_assistant/evaluate.py DATA dev       # choose the cut-off on the development questions
python code/project_assistant/evaluate.py DATA test      # once: score the test questions against the pass mark

DATA is dev-v2.0.json (SQuAD 2.0), or your own folder of .md and .txt files with a questions.json inside.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from assistant import HERE, MODEL, SETTINGS, Library, check_citations, draft, decide, load_folder, refused
from answers_lab import Reader, cost, is_right, load_squad, outcomes, split_by_article
from rag_eval_lab import JUDGE, faithfulness, gate
from testing_lab import wilson

PER_KIND = {"dev": 50, "test": 100}                         # with an answer, and the same number without
SEED = 12                                                   # not the seed of lessons 7.9 and 7.15
PRICE = 2.0                                                 # one wrong answer costs this many needless refusals
AUDIT = HERE / "no_answer_questions.csv"
RESULTS = HERE / "results"

# Written before the first run. name -> (at least or at most, mark)
PASS_MARK = {"search: evidence in the top 5": (">=", 0.85),
             "answers: right": (">=", 0.65),
             "citations: pass the check": (">=", 0.90),
             "refusals: needless": ("<=", 0.20),
             "refusals: made-up answer instead": ("<=", 0.20),
             "faithfulness: every claim supported": (">=", 0.90)}


# ---------- 1. Data ----------
def load_data(path):
    """docs: name -> text. rows: title, context, question, answers, answerable."""
    if Path(path).is_dir():
        docs = load_folder(path)
        rows = json.loads((Path(path) / "questions.json").read_text(encoding="utf-8"))
        unknown = {r["title"] for r in rows} - set(docs)
        if unknown:
            raise SystemExit(f"questions.json names documents that do not exist: {sorted(unknown)}")
        return docs, rows
    rows, paragraphs = load_squad(path, seed=SEED)
    return {title: f"# {title.replace('_', ' ')}\n\n" + "\n\n".join(ps) for title, ps in paragraphs.items()}, rows


def split(rows):
    """Whole documents go to one side. Questions a person marked as answerable after all are left out."""
    dev, test = split_by_article(rows, PER_KIND["dev"], PER_KIND["test"], seed=SEED)
    wrong = set()
    if AUDIT.exists():
        with AUDIT.open(newline="", encoding="utf-8") as f:
            wrong = {r["question"] for r in csv.DictReader(f) if r["answer_found"].strip().lower() == "yes"}
    return {name: [r for r in part if r["answerable"] or r["question"] not in wrong]
            for name, part in (("dev", dev), ("test", test))}


def audit(docs, rows):
    if AUDIT.exists():
        raise SystemExit(f"{AUDIT} exists and may hold your marks. Move it away first.")
    library = Library(docs, vectors=False)
    with AUDIT.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["question", "passages", "answer_found"])
        for part in split(rows).values():
            for r in part:
                if not r["answerable"]:
                    out.writerow([r["question"], "\n\n".join(library.texts[i] for i in library.simple(r["question"])), ""])
    print(f"wrote {AUDIT}. Write yes in answer_found where a passage does answer the question.")


# ---------- 2. Scores ----------
def has_evidence(row, passages):
    """One retrieved paragraph comes from the marked paragraph and contains the expected answer."""
    pieces = [x.strip() for p in passages for x in p.split("\n\n")]
    return any(x and x in row["context"] and is_right(x, row["answers"]) for x in pieces)


def score(rows, drafts, cutoff, judge=None):
    """name -> one True or False per question that the measure applies to."""
    final = [decide(d, cutoff) for d in drafts]
    no = [refused(a) for a in final]
    o = outcomes(rows, final, no)
    real = o["answerable"]
    given = [(a, d) for a, d, n in zip(final, drafts, no) if not n]
    result = {"search: evidence in the top 5": [has_evidence(r, d["passages"]) for r, d in zip(rows, drafts)
                                                if r["answerable"]],
              "answers: right": o["right"][real],
              "citations: pass the check": [check_citations(a, d["passages"])["ok"] for a, d in given],
              "refusals: needless": o["needless"][real],
              "refusals: made-up answer instead": o["made_up"][~real]}
    if judge:
        result["faithfulness: every claim supported"] = [
            faithfulness(a, d["passages"], d["question"], judge) == 1 for a, d in given]
    return {k: np.array(v, bool) for k, v in result.items()}, cost(o, PRICE), final


def verdict(flags, sign, mark):
    """clear pass: the whole range is on the good side. pass: only the rate is."""
    if not len(flags):
        return "FAIL (nothing to score)"
    rate, (lo, hi) = flags.mean(), wilson(int(flags.sum()), len(flags))
    good, clear = (rate >= mark, lo >= mark) if sign == ">=" else (rate <= mark, hi <= mark)
    label = "clear pass" if clear else "pass" if good else "FAIL"
    return f"{rate:6.1%} ({max(lo, 0):.1%} to {min(hi, 1):.1%}), n={len(flags)}   {label}"


def report(name, scores):
    print(f"\n{name}")
    for measure, flags in scores.items():
        sign, mark = PASS_MARK[measure]
        print(f"  {measure:<37} {sign} {mark:.0%}   {verdict(flags, sign, mark)}")


def choose_cutoff(rows, drafts):
    """The cheapest cut-off on the development questions. The last option refuses everything."""
    options = [-np.inf, *np.quantile([d["score"] for d in drafts], np.linspace(0, 1, 41)), np.inf]
    return float(min(options, key=lambda c: score(rows, drafts, c)[1].mean()))


# ---------- 3. The two runs ----------
def run(part, docs, rows, model, judge_name):
    out = RESULTS / f"{part}.json"
    if part == "test" and out.exists():
        raise SystemExit(f"{out} exists: the test set was already opened. See step 6 of the lesson.")
    if part == "test" and not SETTINGS.exists():
        raise SystemExit("choose the settings first: python code/project_assistant/evaluate.py DATA dev")
    settings = json.loads(SETTINGS.read_text()) if part == "test" else {"model": model}
    rows = split(rows)[part]
    questions = [r["question"] for r in rows]
    library, reader = Library(docs), Reader(name=settings["model"])
    drafts = {"simple": draft(library, library.simple, reader, questions),
              "full": draft(library, library.full, reader, questions)}
    if part == "dev":
        settings["cutoff"] = choose_cutoff(rows, drafts["full"])
        SETTINGS.write_text(json.dumps(settings))
    judge = reader if judge_name == settings["model"] else Reader(name=judge_name)
    print(f"{len(rows)} {part} questions, {len(library.texts)} chunks, cut-off {settings['cutoff']:.3f}")
    scores, costs, saved = {}, {}, {}
    for name, cutoff in (("simple", -np.inf), ("full", settings["cutoff"])):
        scores[name], costs[name], final = score(rows, drafts[name], cutoff, judge)
        saved[name] = [{**r, **d, "final": a} for r, d, a in zip(rows, drafts[name], final)]
        report(name, scores[name])
        print(f"  average cost at {PRICE:g}:1 {costs[name].mean():.3f}   (refusing everything: "
              f"{np.mean([r['answerable'] for r in rows]):.3f})")
    RESULTS.mkdir(exist_ok=True)
    out.write_text(json.dumps(saved, indent=1))
    search = "search: evidence in the top 5"
    print("\ngate, full against simple")
    print(f"  search  {'ship' if gate(scores['simple'][search], scores['full'][search]) else 'BLOCK'}")
    print(f"  cost    {'ship' if gate(-costs['simple'], -costs['full']) else 'BLOCK'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="dev-v2.0.json, or a folder with documents and questions.json")
    ap.add_argument("part", choices=["audit", "dev", "test"])
    ap.add_argument("--model", default=MODEL, help="writes the answers; the test run uses the one from dev")
    ap.add_argument("--judge", default=JUDGE, help="checks the claims; better from another family")
    args = ap.parse_args()
    docs, rows = load_data(args.data)
    if args.part == "audit":
        audit(docs, rows)
    else:
        run(args.part, docs, rows, args.model, args.judge)


if __name__ == "__main__":
    main()
