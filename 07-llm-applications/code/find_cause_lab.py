"""Practice in finding a cause, on a toy assistant. `check` and `table` were run, with no model behind them.

python code/find_cause_lab.py check                          # proves the hand sums of lesson 7.21
python code/find_cause_lab.py table                          # both examples of the lesson
python code/find_cause_lab.py mystery 7                      # a hidden fault: the scores before and after
python code/find_cause_lab.py mystery 7 --show 5             # read five failures
python code/find_cause_lab.py mystery 7 --back cuts          # put one part back (or several: --back cuts prompt)
python code/find_cause_lab.py mystery 7 --reveal             # what it was

Plain Python. Nothing here is a language model: we decide which questions each new part breaks, and how.
The tools and prices belong to an invented shop.
"""
import argparse
import random
from collections import Counter

# ---------- 1. A hundred questions ----------
FACTS = {                       # price for a day, deposit, late fee for an hour, shelf, extension
    "cement mixer": ("31 pounds", "100 pounds", "18 pounds", "H783", "7585"),
    "floor sander": ("66 pounds", "210 pounds", "36 pounds", "B565", "7188"),
    "tile cutter": ("65 pounds", "290 pounds", "37 pounds", "B926", "7043"),
    "water pump": ("17 pounds", "250 pounds", "56 pounds", "K837", "5257"),
    "generator": ("45 pounds", "155 pounds", "63 pounds", "F995", "7831"),
    "carpet cleaner": ("63 pounds", "250 pounds", "21 pounds", "L393", "3659"),
}
TOOLS = list(FACTS)
FIELDS = ["price for one day", "deposit", "late fee for an hour", "shelf", "extension"]
OPENERS = ["What is the {} of the {}?", "Please tell me the {} of the {}.",
           "A customer asks for the {} of the {}.", "{}, {}?"]
QUESTIONS = [{"id": i, "text": opener.format(field, tool), "page": tool, "field": f, "expected": FACTS[tool][f]}
             for i, (opener, f, field, tool) in enumerate(
                 [(o, f, field, tool) for o in OPENERS for f, field in enumerate(FIELDS) for tool in TOOLS][:100])]

# ---------- 2. What each new part breaks ----------
# One line: (parts that must be new, the questions, what happens to them). An empty set of parts: it always happens.
FRIDAY = [                                                     # section 4: one part does nearly all the damage
    (set(), set(range(0, 8)), "misread"),
    ({"cuts"}, set(range(8, 28)), "lost"),
    ({"prompt"}, {28}, "refused"),
    ({"model"}, {8}, "misread"),
]
PAIR = [                                                       # section 5: two parts that fail only together
    (set(), set(range(0, 8)), "misread"),
    ({"cuts"}, {8}, "lost"),
    ({"prompt"}, {9, 10}, "refused"),
    ({"cuts"}, set(range(11, 29)), "second"),                  # the right page moves to place 2: harmless alone
    ({"cuts", "prompt"}, set(range(11, 29)), "first only"),    # "use the first passage"
]
PARTS = ("cuts", "prompt", "model")


def setting(new=(), parts=PARTS):
    """Which version of each part is in use. setting({"cuts"}) has new cuts, and everything else is old."""
    return {p: "new" if p in new else "old" for p in parts}


def answer(question, parts, world=FRIDAY):
    """One record, as a good log would hold it. A right one, damaged by every line of `world` that applies."""
    page, others = question["page"], [t for t in TOOLS if t != question["page"]]
    r = {"id": question["id"], "question": question["text"], "expected": question["expected"], "page": page,
         "found": [page] + others[:4], "sent": [page] + others[:2], "draft": question["expected"],
         "text": question["expected"], "stopped": "finished", "cached": False, "versions": dict(parts)}
    for needs, ids, damage in world:
        if question["id"] not in ids or any(parts[p] != "new" for p in needs):
            continue
        if damage == "lost":                                   # the search misses the page
            r["found"], r["sent"] = others[:5], others[:3]
            r["draft"] = FACTS[others[0]][question["field"]]
        elif damage == "not sent":                             # found in place 2, but only one passage is sent
            r["found"], r["sent"] = [others[0], page] + others[1:4], others[:1]
            r["draft"] = FACTS[others[0]][question["field"]]
        elif damage == "second":
            r["found"], r["sent"] = [others[0], page] + others[1:4], [others[0], page, others[1]]
        elif damage == "first only":
            r["draft"] = FACTS[r["sent"][0]][question["field"]]
        elif damage == "refused":
            r["draft"] = "I don't know"
        elif damage == "misread" and page in r["sent"]:        # the right page, the wrong line
            r["draft"] = FACTS[page][(question["field"] + 1) % 5]
        elif damage == "too long":
            r["draft"], r["stopped"] = "Thank you for your question. Let me go through this step by", "length"
        elif damage == "timeout":                              # an error that is shown as a refusal
            r.update(found=[], sent=[], draft="", stopped="timeout")
        r["text"] = r["draft"] or "I don't know"
    return r


# ---------- 3. The method ----------
def run(parts, questions=QUESTIONS, world=FRIDAY):
    return [answer(q, parts, world) for q in questions]


def is_right(record):
    return record["text"] == record["expected"]


def right(records):
    return sum(map(is_right, records))


def first_broken(record):
    """The first step that broke, in the order of the pipeline. None if the answer is right."""
    if is_right(record):
        return None
    if record["cached"]:
        return "cache: an old answer came back"
    if record["stopped"] == "timeout":
        return "error: a call failed and looks like a refusal"
    if record["page"] not in record["found"]:
        return "search: the right page was not found"
    if record["page"] not in record["sent"]:
        return "packing: found, but not sent to the model"
    if record["stopped"] == "length":
        return "limit: the answer was cut off"
    if record["draft"] == record["expected"]:
        return "after the model: a right answer was replaced"
    return "model: it had the page and did not use it well"


def put_back(new, old, world=FRIDAY):
    """All old, all new, and all new with one old part at a time."""
    rows = [("all old", right(run(old, world=world))), ("all new", right(run(new, world=world)))]
    return rows + [(f"old {p}", right(run({**new, p: old[p]}, world=world))) for p in new if new[p] != old[p]]


def corners(part_a, part_b, world=PAIR, parts=PARTS):
    """The four combinations of two parts, with every other part old."""
    return {names: right(run(setting(names, parts), world=world))
            for names in ((), (part_a,), (part_b,), (part_a, part_b))}


def bisect(releases, is_good):
    """The first bad release, and how many runs it took. Before the first all was good, and the last is bad."""
    low, high, runs = 0, len(releases) - 1, 0
    while low < high:
        middle = (low + high) // 2
        runs += 1
        if is_good(releases[middle]):
            low = middle + 1
        else:
            high = middle
    return releases[low], runs


# ---------- 4. The mysteries ----------
MYSTERY_PARTS = ("cuts", "count", "prompt", "model")           # count: how many passages are sent
FAULTS = {
    "cuts": ("The new cuts. The search no longer finds the right page.", [({"cuts"}, "lost")]),
    "count": ("The new count. One passage is sent, and the right one is in place 2.", [({"count"}, "not sent")]),
    "prompt": ("The new prompt. It refuses although the page is there.", [({"prompt"}, "refused")]),
    "model": ("The new model. It writes long introductions and hits the limit.", [({"model"}, "too long")]),
    "pair": ("New cuts and new prompt together. The cuts move the right page to place 2, and the prompt "
             "says to use the first passage.", [({"cuts"}, "second"), ({"cuts", "prompt"}, "first only")]),
    "outage": ("None of the four parts. The search service is too slow since Sunday, and the code turns the "
               "error into \"I don't know\".", [(set(), "timeout")]),
}


def make_mystery(seed):
    """(name of the fault, world before, world now). Only an outage makes the two worlds differ."""
    rng = random.Random(seed)
    name = rng.choice(list(FAULTS))
    ids = list(range(100))
    rng.shuffle(ids)
    always, small, big = set(ids[:8]), ids[8:12], set(ids[12:12 + rng.randint(16, 24)])
    before = [(set(), always, "misread")]
    before += [({p}, {i}, "misread") for p, i in zip(MYSTERY_PARTS, small)]      # each part breaks a little
    return name, before, before + [(needs, big, damage) for needs, damage in FAULTS[name][1]]


def mystery(seed, back=(), show=0, reveal=False):
    name, before, now = make_mystery(seed)
    if reveal:
        print(FAULTS[name][0])
        return
    if not back:
        print(f"Friday's saved run, all parts old: {right(run(setting((), MYSTERY_PARTS), world=before))} of 100")
    records = run(setting(set(MYSTERY_PARTS) - set(back), MYSTERY_PARTS), world=now)
    print(f"today, {'all parts new' if not back else 'with old ' + ' and old '.join(back)}: {right(records)} of 100")
    wrong = [r for r in records if not is_right(r)]
    random.Random(seed).shuffle(wrong)
    for r in wrong[:show]:
        print(f"\n[{r['id']}] {r['question']}\n   right page: {r['page']}   right answer: {r['expected']}"
              f"\n   found:   {', '.join(r['found']) or '-'}\n   sent:    {', '.join(r['sent']) or '-'}"
              f"\n   answer:  {r['text']}\n   stopped: {r['stopped']}")


# ---------- 5. Commands ----------
def table():
    for title, world in (("One guilty part", FRIDAY), ("Two parts that fail together", PAIR)):
        print(f"\n--- {title}")
        for name, n in put_back(setting(PARTS), setting(), world):
            print(f"{name:<12}{n:>4}")
        steps = Counter(first_broken(r) for r in run(setting(PARTS), world=world) if not is_right(r))
        for step, n in steps.most_common():
            print(f"   {n:>3} x {step}")
    print("\n--- The four corners of the second example")
    for names, n in corners("cuts", "prompt").items():
        print(f"new: {' + '.join(names) or 'nothing':<16}{n:>4}")


def check():
    assert len(QUESTIONS) == 100 and len({q["text"] for q in QUESTIONS}) == 100
    # section 2: 21 broken, none fixed
    old, new = run(setting()), run(setting(PARTS))
    assert sum(is_right(a) and not is_right(b) for a, b in zip(old, new)) == 21
    assert not any(is_right(b) and not is_right(a) for a, b in zip(old, new))
    # section 4
    assert dict(put_back(setting(PARTS), setting())) == {
        "all old": 92, "all new": 71, "old cuts": 90, "old prompt": 72, "old model": 71}
    assert right(run(setting({"model"}))) == 91
    # section 5
    assert corners("cuts", "prompt") == {(): 92, ("cuts",): 91, ("prompt",): 90, ("cuts", "prompt"): 71}
    pair = dict(put_back(setting(PARTS), setting(), PAIR))
    assert (pair["old cuts"], pair["old prompt"], pair["old model"]) == (90, 91, 71)
    # section 6 and exercise 1: every place of the first bad release takes the same number of runs
    for size, runs in ((16, 4), (32, 5)):
        for bad in range(1, size + 1):
            assert bisect(range(1, size + 1), lambda r: r < bad) == (bad, runs)
    asked = []
    bisect(range(1, 17), lambda r: asked.append(r) or r < 11)
    assert asked == [8, 12, 10, 11]
    assert round(0.9 ** 5, 2) == 0.59
    # section 3: each kind of damage is given to the right step
    step = {"lost": "search", "not sent": "packing", "refused": "model", "misread": "model",
            "too long": "limit", "timeout": "error"}
    for damage, first in step.items():
        assert first_broken(answer(QUESTIONS[0], setting(), [(set(), {0}, damage)])).startswith(first), damage
    good = answer(QUESTIONS[0], setting(), [])
    assert first_broken(good) is None
    assert first_broken({**good, "text": "I don't know"}).startswith("after")
    assert first_broken({**good, "text": "29 pounds", "cached": True}).startswith("cache")
    # every fault can be found: the right part repairs it, and an outage is repaired by none
    seen = set()
    for seed in range(1, 41):
        name, before, now = make_mystery(seed)
        seen.add(name)
        rows = dict(put_back(setting(MYSTERY_PARTS, MYSTERY_PARTS), setting((), MYSTERY_PARTS), now))
        repaired = {p for p in MYSTERY_PARTS if rows[f"old {p}"] - rows["all new"] > 10}
        assert repaired == {"pair": {"cuts", "prompt"}, "outage": set()}.get(name, {name}), (seed, name)
        assert right(run(setting((), MYSTERY_PARTS), world=before)) == 92
    assert seen == set(FAULTS)
    print("check: all hand sums are right, and all mysteries can be solved")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check"), sub.add_parser("table")
    m = sub.add_parser("mystery")
    m.add_argument("seed", type=int)
    m.add_argument("--back", nargs="+", choices=MYSTERY_PARTS, default=[])
    m.add_argument("--show", type=int, default=0)
    m.add_argument("--reveal", action="store_true")
    a = ap.parse_args()
    if a.command == "mystery":
        mystery(a.seed, a.back, a.show, a.reveal)
    else:
        {"check": check, "table": table}[a.command]()


if __name__ == "__main__":
    main()
