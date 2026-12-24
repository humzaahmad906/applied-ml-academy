"""Not run yet. The steps of the final project, one command each, in this order.

uv pip install numpy torch transformers sentence-transformers
python code/final_project/project.py dev-v2.0.json search                             # step 2: choose a search
python code/final_project/project.py dev-v2.0.json dev --search bm25 --name base      # step 3: the plain product, development questions
python code/final_project/project.py dev-v2.0.json decide --name base --prompts 1 --examples 0        # step 4: tune or not
python code/final_project/project.py train-v2.0.json examples                         # step 5, only if the rule says so
python code/final_project/project.py dev-v2.0.json dev --search bm25 --name tuned --model path/to/merged
python code/final_project/project.py dev-v2.0.json compare --name base --new tuned
python code/final_project/project.py dev-v2.0.json test --search bm25 --name base     # step 6: ONCE
python code/final_project/project.py dev-v2.0.json ask --search bm25 --question "..." # step 7: the product, with its log
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from product import BAR, K, answer, load_data, make_searches, release_gate, run, summary, tune_or_not
from answers_lab import MODEL, REFUSAL, Reader
from bm25_lab import bootstrap_diff
from compare_models_lab import compare_models
from monitoring_lab import log_record
from serving_lab import PRICES, cost_per_request

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
EXTRA = ""                      # one more rule for the prompt; each change counts as a prompt tried
VERSION = "1"                   # raise it with every change of prompt, search or model
MIN_GAIN = 0.05                 # a tuned model must win by this much on the development questions


def save(name, rows):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(rows, indent=1))


def load_rows(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def show(rows):
    for name, value in summary(rows).items():
        print(f"  {name:<18}", "nothing to count" if value is None else "{:.1%} ({:.1%} to {:.1%}) of {}".format(*value))


def dollars_per_1000(rows, price):
    return 1000 * float(np.mean([cost_per_request(r["read"], r["written"], PRICES[price]) for r in rows]))


def step_search(data, _):
    docs, ids, dev, _ = data
    real = [q for q in dev if q["answerable"]]
    hits = {name: np.array([float(ids[q["context"]] in search(q["question"])) for q in real])
            for name, search in make_searches(docs).items()}
    for name, h in hits.items():
        diff, low, high = bootstrap_diff(hits["bm25"], h)
        print(f"{name:<8} right passage in the top {K}: {h.mean():.0%}; against bm25 {diff:+.0%} ({low:+.0%} to {high:+.0%})")


def step_dev(data, a):
    docs, ids, dev, _ = data
    rows = run(dev, make_searches(docs, [a.search])[a.search], docs, ids, Reader(name=a.model), EXTRA)
    save(f"dev_{a.name}", rows)
    show(rows)


def step_decide(_, a):
    rows = load_rows(f"dev_{a.name}")
    s = summary(rows)
    # 50 questions of each kind give a wide range, so the development check uses the plain shares
    meets = (s["right"][0] >= 0.70 and s["made up"][0] <= 0.12
             and s["citations pass"] is not None and s["citations pass"][0] >= 0.88)
    print("{}: {}".format(*tune_or_not(rows, a.prompts, a.examples, meets)))


def step_examples(path, a):
    """Training chats in the shape the product will see. Run it on SQuAD's TRAINING file, never on the dev file."""
    if "dev" in Path(path).name:
        raise SystemExit("this is the development file, which holds your test questions: use train-v2.0.json")
    from answers_lab import build_prompt, load_squad
    questions, paragraphs = load_squad(path, seed=0)
    docs = dict(enumerate(sorted({p for ps in paragraphs.values() for p in ps})))
    search = make_searches(docs, ["bm25"])["bm25"]
    chats = []
    for q in questions[:a.examples or 1000]:
        passages = [docs[d] for d in search(q["question"])]
        seen = q["answerable"] and q["context"] in passages     # not found: the right reply is a refusal
        reply = f"{q['answers'][0]} [{passages.index(q['context']) + 1}]." if seen else REFUSAL
        chats.append({"messages": [{"role": "user", "content": build_prompt(q["question"], passages, extra=EXTRA)},
                                   {"role": "assistant", "content": reply}]})
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "train.jsonl").write_text("\n".join(json.dumps(c) for c in chats) + "\n")
    print(f"{len(chats)} examples; read 50 of them before you train")


def step_compare(_, a):
    old, new = load_rows(f"dev_{a.name}"), load_rows(f"dev_{a.new}")
    if [r["question"] for r in old] != [r["question"] for r in new]:
        raise SystemExit("the two runs used different questions")
    result = compare_models(old, new, lambda i, row: row["passed"])
    print(result)
    keep = result["low"] > 0 and result["diff"] >= MIN_GAIN
    print("keep the new version" if keep else "keep the old version")


def step_test(data, a):
    if (RESULTS / "test.json").exists():
        raise SystemExit("the test set was already opened: results/test.json")
    docs, ids, _, test = data
    search, reader = make_searches(docs, [a.search])[a.search], Reader(name=a.model)
    rows = run(test, search, docs, ids, reader, EXTRA)
    save("test", rows)
    ok = []
    for case in json.loads((HERE / "must_pass.json").read_text()):
        row = answer(case["question"], search, docs, reader, EXTRA)
        good = row["refused"] if case["expect"] == "refuse" else (
            case["expect"].lower() in row["answer"].lower() and row["cited"])
        ok.append(good)
        print(f"  must pass: {'ok  ' if good else 'FAIL'} {case['question']}")
    show(rows)
    price = dollars_per_1000(rows, a.price)
    print(f"  95th percentile {np.percentile([r['seconds'] for r in rows], 95):.2f} s; "
          f"${price:.3f} per 1,000 questions at the price of {a.price}")
    checks = release_gate(rows, ok, price)
    print(f"bar: {BAR}")
    for name, passed in checks.items():
        print(f"  {name:<16} {'pass' if passed else 'FAIL'}")
    print("RELEASE" if all(checks.values()) else "DO NOT RELEASE")


def last_word(row):
    """What the user sees: code replaces an answer whose citation fails."""
    return row["answer"] if row["refused"] or row["cited"] else REFUSAL


def write_log(user, question, reply, **facts):
    secret = os.environ["LOG_SECRET"].encode()                  # a key kept outside the log, see lesson 7.20
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "log.jsonl", "a") as f:
        f.write(log_record(user, question, reply, secret, version=VERSION, **facts) + "\n")


def log_answer(user, row, shown, model, search):
    write_log(user, row["question"], shown, model=model, search=search, pages=row["found"], refused=row["refused"],
              cited=row["cited"], read=row["read"], written=row["written"], seconds=round(row["seconds"], 3))


def step_ask(data, a):
    docs = data[0]
    row = answer(a.question, make_searches(docs, [a.search])[a.search], docs, Reader(name=a.model), EXTRA)
    shown = last_word(row)
    print(shown)
    log_answer(a.user, row, shown, a.model, a.search)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("step", choices=["search", "dev", "decide", "examples", "compare", "test", "ask"])
    p.add_argument("--search", choices=["bm25", "hybrid", "rerank"], default="bm25")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--name", default="base")
    p.add_argument("--new", default="tuned")
    p.add_argument("--prompts", type=int, default=1)
    p.add_argument("--examples", type=int, default=0)
    p.add_argument("--price", choices=list(PRICES), default="Claude Haiku 5.5, Anthropic")
    p.add_argument("--question", default="")
    p.add_argument("--user", default="me")
    args = p.parse_args()
    steps = {"search": step_search, "dev": step_dev, "test": step_test, "ask": step_ask}
    if args.step in steps:
        steps[args.step](load_data(args.data), args)
    else:
        {"decide": step_decide, "examples": step_examples, "compare": step_compare}[args.step](args.data, args)
