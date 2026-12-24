"""NOT RUN YET: nobody has run this experiment. Chooses the rule on validation receipts, then opens the test once.

python code/project_reader/evaluate.py toy              # the hand examples from the lesson, no model and no downloads
python code/project_reader/evaluate.py choose           # reads the validation receipts, compares the rules, writes rule.json
python code/project_reader/evaluate.py test             # once, at the end. It stops if test_report.txt already exists
"""
import argparse
import json

from reader import HERE, RULE_FILE, load_reader, package, read_image, reasons     # also adds code/ to the path

from documents_lab import FIELDS, MODEL, checks, field_scores, load_receipts
from testing_lab import wilson

MAX_SENT = 0.50         # a person may see at most half of the receipts
MAX_ESCAPED = 0.10      # at most one accepted receipt in ten may hold an error
BAD = ("wrong", "missing", "invented")
REPORT = HERE / "test_report.txt"

RULES = {"accept if readable": {"alarm": False, "need": 0, "page": False}}
for need in (0, 1, 2, 3):
    for page in (False, True):
        label = f"no failed sum, {need} confirmed" + (", total seen twice" if page else "")
        RULES[label] = {"alarm": True, "need": need, "page": page}


def bad_fields(values, expected):
    boxes = field_scores(values or {}, expected)["fields"]
    return [name for name in FIELDS if boxes.get(name) in BAD]


def measure(answers, truths, rule):
    """answers: (values, page words) for each receipt. truths: the correct values."""
    sent = [bool(reasons(values, words, rule)) for values, words in answers]
    bad = [bad_fields(values, truth) for (values, _), truth in zip(answers, truths)]
    escaped = [b for s, b in zip(sent, bad) if not s and b]
    return {"n": len(sent), "sent": sum(sent), "accepted": len(sent) - sum(sent), "bad": sum(map(bool, bad)),
            "escaped": len(escaped), "false_alarms": sum(s and not b for s, b in zip(sent, bad)),
            "escaped_fields": {f: sum(f in b for b in escaped) for f in FIELDS}}


def rate(good, n):
    if n == 0:
        return "none (0 of 0)"
    low, high = wilson(good, n)
    return f"{good / n:.1%} ({good} of {n}, range {max(low, 0):.1%} to {min(high, 1):.1%})"


def describe(name, m):
    return (f"{name}\n   sent to a person: {rate(m['sent'], m['n'])}\n"
            f"   accepted with an error: {rate(m['escaped'], m['accepted'])}\n"
            f"   receipts with an error: {m['bad']}, caught {m['bad'] - m['escaped']}; "
            f"sent for nothing: {m['false_alarms']}\n   fields wrong in accepted receipts: {m['escaped_fields']}")


def choose_rule(results):
    """Inside the budget for people, the lowest share of errors among accepted receipts. Ties: fewer sent."""
    allowed = {k: m for k, m in results.items() if m["accepted"] and m["sent"] / m["n"] <= MAX_SENT}
    if not allowed:
        return None
    return min(allowed, key=lambda k: (allowed[k]["escaped"] / allowed[k]["accepted"], allowed[k]["sent"]))


def verdict(m):
    if m["sent"] / m["n"] > MAX_SENT:
        return "FAIL: too many receipts sent to a person"
    low, high = wilson(m["escaped"], m["accepted"])
    if high <= MAX_ESCAPED:
        return "PASS"
    return "FAIL: too many errors get through" if low > MAX_ESCAPED else "CANNOT TELL: the range includes the limit"


def read_all(receipts, model_name, adapter, cache):
    """Reading is slow and the rules are fast, so the answers are saved once and used for every rule."""
    if cache.exists():
        return json.loads(cache.read_text())
    processor, model = load_reader(model_name, adapter)
    answers = [read_image(processor, model, r["image"]) for r in receipts]
    cache.write_text(json.dumps(answers))
    return answers


def choose(args):
    from vlm_tune_lab import drop_shared
    receipts = drop_shared(load_receipts("validation"), load_receipts("test"))      # uses item names only
    truths = [r["expected"] for r in receipts]
    tag = f"{args.model}-{args.adapter or 'untuned'}".replace("/", "_")
    answers = read_all(receipts, args.model, args.adapter, HERE / f"validation-{tag}.json")
    print(f"{len(receipts)} validation receipts. Sums that fail on the correct labels: "
          f"{sum(False in checks(t).values() for t in truths)} receipts\n")
    results = {name: measure(answers, truths, rule) for name, rule in RULES.items()}
    for name, m in results.items():
        print(describe(name, m))
    best = choose_rule(results)
    if best is None:
        print("\nNo rule fits the budget. Improve the reader first. rule.json was not written.")
        return
    RULE_FILE.write_text(json.dumps({"name": best, "rule": RULES[best], "model": args.model,
                                     "adapter": args.adapter}, indent=2))
    print(f"\nchosen: {best}")


def test():
    if REPORT.exists():
        raise SystemExit("The test receipts were already opened. Read test_report.txt.")
    setup = json.loads(RULE_FILE.read_text())
    receipts = load_receipts("test")
    truths = [r["expected"] for r in receipts]
    answers = read_all(receipts, setup["model"], setup["adapter"], HERE / "test-answers.json")
    m = measure(answers, truths, setup["rule"])
    baseline = measure(answers, truths, RULES["accept if readable"])
    text = "\n".join([describe("baseline: accept if readable", baseline),
                      describe(f"chosen: {setup['name']}", m), verdict(m)])
    REPORT.write_text(text + "\n")
    print(text)


def toy():
    """The invented receipts from the lesson."""
    truth = {"items": ["7.00", "6.50"], "subtotal": "13.50", "discount": None, "service": "1.35", "tax": "1.49",
             "total": "16.34", "cash": "20.00", "change": "3.66"}
    rule = RULES["no failed sum, 1 confirmed"]
    examples = {"correct": {}, "total misread": {"total": "16.84"},
                "service and tax swapped": {"service": "1.49", "tax": "1.35"}}
    for name, change in examples.items():
        values = {**truth, **change}
        print(name, bad_fields(values, truth), json.dumps(package(values, [], rule), indent=2), sep="\n")
    only_total = {**dict.fromkeys(FIELDS), "total": "16.84"}
    print("only a total", checks(only_total), reasons(only_total, [], rule), sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["toy", "choose", "test"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", help="folder of an adapter saved by vlm_tune_lab.py")
    args = parser.parse_args()
    {"toy": toy, "choose": lambda: choose(args), "test": test}[args.part]()
