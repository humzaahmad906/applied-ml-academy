"""The incident of the final project. Only `check` was run, with a fake reader. Not run yet with a real model.

python code/final_project/incident.py check                                              # no model, no data, a few seconds
python code/final_project/incident.py start dev-v2.0.json --seed 1 --search bm25 --before base
python code/final_project/incident.py run --name monday                                  # the damaged product
python code/final_project/incident.py read --name monday                                 # ten questions that broke
python code/final_project/incident.py run --name try1 --back prompt                      # one part put back
python code/final_project/incident.py reveal --guess prompt                              # what it was

`--before` names your last good run on the development questions (results/dev_base.json for "base").
The state of the incident is in results/incident.json. Do not open it: it holds the answer.
"""
import argparse
import json
import random
from functools import partial

import project                                      # first: importing it also puts the labs on the path
import product
from product import K, load_data, make_searches, run, summary

RUNS_ALLOWED = 4
STATE = "incident"                                  # results/incident.json
HEALTHY = {"words": None,                           # words kept of each paragraph; None keeps all
           "may_refuse": True,                      # the rule about refusing is in the prompt
           "passages": K,                           # how many passages are sent
           "last_word": True,                       # code replaces an answer whose citation fails
           "right_key": True}                       # a saved answer comes back only for its own question
CHANGED = {"index": {"words": 40}, "prompt": {"may_refuse": False}, "count": {"passages": 1},
           "check": {"last_word": False}, "cache": {"right_key": False}}


def damage(kind):
    """The settings of the product with one part changed. None is the healthy product."""
    return {**HEALTHY, **CHANGED.get(kind, {})}


def pick(seed):
    return random.Random(seed).choice(list(CHANGED))


# ---------- 1. The product as the user sees it ----------
def shown_to_user(rows):
    """project.py marks the raw answer. Here code has the last word first, as in `ask` and in api.py."""
    out = []
    for r in rows:
        r = {**r, "draft": r["answer"], "answer": project.last_word(r)}
        if r["answer"] != r["draft"]:
            r.update(refused=True, cited=True, right=False, passed=not r["answerable"])
        out.append(r)
    return out


def wrong_key(rows, questions, ids):
    """Every second question gets the saved answer of the question before it. Search and model never run for it."""
    out = [dict(r) for r in rows]
    for i in range(1, len(out), 2):
        q, r = questions[i], out[i]
        r.update({k: rows[i - 1][k] for k in ("found", "sent", "draft", "answer", "refused", "cited")},
                 seconds=0.0, read=0, written=0)
        r["hit"] = q["answerable"] and ids[q["context"]] in r["found"]
        r["right"] = q["answerable"] and not r["refused"] and product.is_right(r["answer"], q["answers"])
        r["passed"] = (r["right"] and r["cited"]) if q["answerable"] else r["refused"]
    return out


def run_damaged(questions, docs, ids, reader, kind, search="bm25", extra=""):
    """One row per question, with the passages that were sent. `kind` names the damaged part, or is None."""
    s = damage(kind)
    docs = {i: " ".join(text.split()[:s["words"]]) if s["words"] else text for i, text in docs.items()}
    find = make_searches(docs, [search])[search]
    whole_prompt = product.build_prompt
    product.build_prompt = partial(whole_prompt, may_refuse=s["may_refuse"])
    try:
        rows = run(questions, lambda text: find(text)[:s["passages"]], docs, ids, reader, extra)
    finally:
        product.build_prompt = whole_prompt
    rows = shown_to_user(rows) if s["last_word"] else [{**r, "draft": r["answer"]} for r in rows]
    for r in rows:
        r["sent"] = [docs[d] for d in r["found"]]
    return rows if s["right_key"] else wrong_key(rows, questions, ids)


# ---------- 2. The commands ----------
def before(state):
    return shown_to_user(project.load_rows(f"dev_{state['before']}"))


def start(a):
    if (project.RESULTS / f"{STATE}.json").exists() and not project.load_rows(STATE)["revealed"]:
        raise SystemExit("an incident is still open: finish it with reveal")
    if not (project.RESULTS / f"dev_{a.before}.json").exists():
        raise SystemExit(f"there is no development run named {a.before}: see step 3 of project.py")
    project.save(STATE, {"fault": pick(a.seed), "data": a.data, "search": a.search, "model": a.model,
                         "before": a.before, "runs": [], "revealed": False})
    print(f"One of these parts was changed: {', '.join(CHANGED)}. You have {RUNS_ALLOWED} runs.")


def step_run(a):
    state = project.load_rows(STATE)
    if len(state["runs"]) >= RUNS_ALLOWED:
        raise SystemExit(f"all {RUNS_ALLOWED} runs are used: write your answer, then reveal")
    docs, ids, dev, _ = load_data(state["data"])
    old = before(state)
    if [r["question"] for r in old] != [q["question"] for q in dev]:
        raise SystemExit(f"the run {state['before']} used other questions")
    kind = None if a.back == state["fault"] else state["fault"]
    rows = run_damaged(dev, docs, ids, project.Reader(name=state["model"]), kind, state["search"], project.EXTRA)
    project.save(f"incident_{a.name}", rows)
    state["runs"].append(a.name)
    project.save(STATE, state)
    was, now = summary(old), summary(rows)
    print(f"{'':<18}{'before':>10}{a.name:>12}")
    for name in now:
        print(f"{name:<18}" + "".join(f"{'none' if v is None else format(v[0], '.0%'):>{w}}"
                                      for v, w in ((was[name], 10), (now[name], 12))))
    print(f"runs left: {RUNS_ALLOWED - len(state['runs'])}")


def read(a):
    """Questions that passed before and fail now, with everything that a good log would hold."""
    old = before(project.load_rows(STATE))
    rows = project.load_rows(f"incident_{a.name}")
    broken = [r for o, r in zip(old, rows) if o["passed"] and not r["passed"]]
    print(f"{len(broken)} questions passed before and fail now")
    for r in broken[:a.count]:
        print(f"\nQ: {r['question']}\n   expected: {' / '.join(r['expected']) or 'a refusal'}")
        for n, text in enumerate(r["sent"], start=1):
            words = text.split()
            print(f"   [{n}] {len(words)} words: {' '.join(words[:12])} ... {' '.join(words[-6:])}")
        print(f"   model: {r['draft']}\n   user:  {r['answer']}"
              f"\n   {r['seconds']:.2f} s, {r['read']} tokens read, {r['written']} written")


def reveal(a):
    state = project.load_rows(STATE)
    print(f"It was: {state['fault']}. Your answer: {a.guess}. Runs used: {len(state['runs'])}.")
    state["revealed"] = True
    project.save(STATE, state)


# ---------- 3. The check, with a fake reader ----------
THINGS = ["harbour bridge", "corn mill", "town clock", "glass library", "north tunnel",
          "stone lighthouse", "opera hall", "river lock", "tram depot", "salt museum"]


class FakeReader:
    """Answers when a passage holds the fact. Without the rule about refusing it makes something up."""
    def tok(self, text):
        return {"input_ids": text.split()}

    def ask(self, prompts):
        return [(self.one(p), 0.0) for p in prompts]

    def one(self, prompt):
        if "Question: " not in prompt:
            return "Hello."
        passages, question = prompt.split("\n\nPassages:\n\n")[1].split("\n\nQuestion: ")
        thing = next(t for t in THINGS if t in question)
        for n, text in enumerate(passages.split("\n\n"), start=1):
            if f"The {thing} opened in" in text and "When" in question:
                return f"The {thing} opened in {text.split(f'The {thing} opened in ')[1][:4]} [{n}]."
        if thing == THINGS[-1]:
            return "A famous painter from abroad did it."            # never cites: only code can stop this one
        return "I don't know" if project.REFUSAL in prompt else f"The {thing} [1]."


def toy():
    filler = "People walk past it every day and many of them stop to look at the old walls and the small garden. "
    texts = [f"About the {t}. {filler * 2}The {t} opened in {1900 + i}." for i, t in enumerate(THINGS)]
    docs = dict(enumerate(texts))
    docs[len(docs)] = f"When, when, when? The {THINGS[0]}, the {THINGS[0]}."                 # ranks first for one question
    ids = {text: i for i, text in docs.items()}
    questions = [{"question": f"When did the {t} open?", "context": texts[i], "answers": [str(1900 + i)], "answerable": True}
                 for i, t in enumerate(THINGS[:5])]
    questions += [{"question": f"Who painted the {t}?", "context": texts[i + 5], "answers": [], "answerable": False}
                  for i, t in enumerate(THINGS[5:])]
    return docs, ids, questions


def check(_):
    docs, ids, questions = toy()
    rows = {kind: run_damaged(questions, docs, ids, FakeReader(), kind) for kind in (None, *CHANGED)}
    s = {kind: summary(r) for kind, r in rows.items()}
    assert all(r["passed"] for r in rows[None])                          # nothing changed: nothing fails
    assert rows[None][-1]["draft"] != rows[None][-1]["answer"]           # ... because code stopped one answer
    assert s["index"]["right"][0] == 0 and all(len(t.split()) <= 40 for r in rows["index"] for t in r["sent"])
    assert s["prompt"]["made up"][0] > 0 and s["prompt"]["right"][0] == 1
    assert not rows["count"][0]["passed"] and all(len(r["sent"]) == 1 for r in rows["count"])
    assert s["check"]["citations pass"][0] < 1 and s["check"]["made up"][0] > 0
    assert all(s[k]["citations pass"][0] == 1 for k in s if k not in ("check", "index"))
    assert s["index"]["citations pass"] is None                          # everything was refused
    assert [r["passed"] for r in rows["cache"][:5]] == [True, False, True, False, True]
    assert all(r["read"] == 0 for r in rows["cache"][1::2])
    assert {pick(seed) for seed in range(20)} == set(CHANGED)            # every fault can come up
    assert product.build_prompt.__name__ == "build_prompt"               # the damage does not stay behind
    print("all checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    steps = p.add_subparsers(dest="step", required=True)
    steps.add_parser("check")
    s = steps.add_parser("start")
    s.add_argument("data")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--search", choices=["bm25", "hybrid", "rerank"], default="bm25")
    s.add_argument("--model", default=project.MODEL)
    s.add_argument("--before", default="base")
    s = steps.add_parser("run")
    s.add_argument("--name", required=True)
    s.add_argument("--back", choices=list(CHANGED))
    s = steps.add_parser("read")
    s.add_argument("--name", required=True)
    s.add_argument("--count", type=int, default=10)
    s = steps.add_parser("reveal")
    s.add_argument("--guess", choices=list(CHANGED), required=True)
    args = p.parse_args()
    {"check": check, "start": start, "run": step_run, "read": read, "reveal": reveal}[args.step](args)
