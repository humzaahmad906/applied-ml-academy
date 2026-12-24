"""The test of Project 1: five boxes, a range on every share, one look at the final questions.

What was tried: every command with the `copy` writer, `final` with made-up questions. No model was run.

python code/project_first_assistant/evaluate.py check                              # sums, questions.json, 12 examples
python code/project_first_assistant/evaluate.py dev --name base                    # your development questions
python code/project_first_assistant/evaluate.py dev --name cut --set cut=true
python code/project_first_assistant/evaluate.py compare base cut
python code/project_first_assistant/evaluate.py final --name cut                   # once, with the settings of that run

The runs are saved in code/project_first_assistant/runs/.
"""
import argparse
import json
import math
from collections import Counter
from datetime import date

from assistant import HERE, SETTINGS, Assistant, load_pages, newest, page_of, read_settings
from answers_lab import REFUSAL, is_right, refused
from testing_lab import mcnemar, wilson

QUESTIONS, RUNS = HERE / "questions.json", HERE / "runs"
BOXES = ("right", "wrong", "needless refusal", "made up", "right refusal")
GOOD = ("right", "right refusal")

# The pass mark. Commit it before the first run, and do not change it after that.
FINAL_SIZE = {"with an answer": 14, "without": 6}
AT_LEAST_RIGHT, AT_MOST_MADE_UP, AT_MOST_BAD_CITATIONS = 11, 1, 0


# ---------- 1. The questions ----------
def load_questions():
    rows, pages = json.loads(QUESTIONS.read_text(encoding="utf-8")), load_pages()
    for row in rows:
        if set(row) != {"id", "question", "expected", "page", "tag", "set"} or row["set"] not in ("dev", "final"):
            raise SystemExit(f"questions.json: wrong fields, or a set that is not dev or final: {row}")
        if type(row["expected"]) is not list or bool(row["expected"]) != bool(row["page"]):
            raise SystemExit(f"{row['id']}: give a list of words and a page, or [] and \"\" if there is no answer")
        if row["page"] and row["page"] not in pages:
            raise SystemExit(f"{row['id']}: there is no page {row['page']}")
    for field in ("id", "question"):
        twice = [text for text, n in Counter(row[field].strip().lower() for row in rows).items() if n > 1]
        if twice:
            raise SystemExit(f"questions.json holds this {field} twice: {twice[0]}")
    return rows


def sizes(rows):
    with_answer = sum(bool(row["expected"]) for row in rows)
    return {"with an answer": with_answer, "without": len(rows) - with_answer}


# ---------- 2. Five boxes ----------
def mark(row, reply):
    if refused(reply["answer"]):
        return "needless refusal" if row["expected"] else "right refusal"
    if not row["expected"]:
        return "made up"
    return "right" if is_right(reply["answer"], row["expected"]) else "wrong"


def judge(rows, assistant):
    done = []
    for row in rows:
        try:
            reply = assistant.reply(row["question"])
        except RuntimeError as error:                 # `ask` gave up: half a run is not a run
            raise SystemExit(f"{row['id']}: {error}. Nothing was saved.") from None
        found = [page_of(source["name"]) for source in reply["sources"]]
        done.append({**row, **reply, "box": mark(row, reply), "page_found": row["page"] in found})
    return done


def share(good, n):
    if n == 0:
        return "no questions"
    low, high = wilson(good, n)
    return f"{good} of {n} = {good / n:.0%} (range {max(low, 0):.0%} to {min(high, 1):.0%})"


def table(rows):
    boxes, n = Counter(row["box"] for row in rows), sizes(rows)
    for box in BOXES:
        print(f"  {box:<17} {share(boxes[box], n['with an answer' if box in BOXES[:3] else 'without'])}")
    print("  By tag, right answers and right refusals together:")
    for tag in sorted({row["tag"] for row in rows}):
        part = [row["box"] in GOOD for row in rows if row["tag"] == tag]
        print(f"  {tag:<17} {share(sum(part), len(part))}")


def show(row):
    print(f"\n{row['id']}  {row['box'].upper()}\n  question: {row['question']}\n  answer:   {row['answer']}")
    print(f"  expected: {' or '.join(row['expected']) or REFUSAL}")
    print(f"  passages: {'; '.join(source['name'] for source in row['sources']) or 'none'}")
    if row["page"]:
        print(f"  the right page, {row['page']}, was {'found' if row['page_found'] else 'NOT found'}")
    if row["problems"]:
        print(f"  citation: {', '.join(row['problems'])}")


# ---------- 3. The commands ----------
def saved(name):
    path = RUNS / f"dev-{name}.json"
    if not path.exists():
        raise SystemExit(f"there is no run {name!r}. First: evaluate.py dev --name {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def dev(name, settings):
    path = RUNS / f"dev-{name}.json"
    if path.exists():
        raise SystemExit(f"{path} exists. Choose another name, so that every try stays on record.")
    assistant = Assistant(settings)
    rows = judge([row for row in load_questions() if row["set"] == "dev"], assistant)
    RUNS.mkdir(exist_ok=True)
    path.write_text(json.dumps({"date": date.today().isoformat(), "settings": assistant.settings,
                                "prompt": assistant.extra, "rows": rows}, indent=1), encoding="utf-8")
    for row in rows:
        if row["box"] not in GOOD or not row["ok"]:
            show(row)
    print(f"\n{name}: {len(rows)} development questions, run number {len(list(RUNS.glob('dev-*.json')))}")
    table(rows)


def compare(old_name, new_name):
    old, new = saved(old_name)["rows"], saved(new_name)["rows"]
    if [[r[k] for k in ("id", "question", "expected")] for r in old] != \
       [[r[k] for k in ("id", "question", "expected")] for r in new]:
        raise SystemExit("The two runs had different questions. Run the old settings again under a new name.")
    pairs = [(a["id"], a["box"], b["box"]) for a, b in zip(old, new)]
    fixed = [p for p in pairs if p[1] not in GOOD and p[2] in GOOD]
    broken = [p for p in pairs if p[1] in GOOD and p[2] not in GOOD]
    for title, part in (("fixed", fixed), ("broken", broken)):
        print(f"{title}: {len(part)}")
        for name, before, after in part:
            print(f"  {name}: {before} -> {after}")
    print(f"p = {mcnemar(len(broken), len(fixed)):.2f}")


def verdict(rows):
    """The three lines of the pass mark. Returns [(what, number, passed), ...]."""
    boxes = Counter(row["box"] for row in rows)
    bad = sum(not row["ok"] for row in rows)
    return [(f"right answers, at least {AT_LEAST_RIGHT}", boxes["right"], boxes["right"] >= AT_LEAST_RIGHT),
            (f"made up, at most {AT_MOST_MADE_UP}", boxes["made up"], boxes["made up"] <= AT_MOST_MADE_UP),
            (f"failed citations sent out, at most {AT_MOST_BAD_CITATIONS}", bad, bad <= AT_MOST_BAD_CITATIONS)]


def refuse_all(rows):
    """The first baseline: the same three words for every question."""
    reply = {"answer": REFUSAL, "ok": True, "problems": [], "sources": []}
    return [{**row, **reply, "box": mark(row, reply), "page_found": False} for row in rows]


def final(name):
    path = RUNS / "final.json"
    if path.exists():
        raise SystemExit(f"{path} exists. The final questions were opened already, see step 7 of the lesson.")
    settings = saved(name)["settings"]
    rows = [row for row in load_questions() if row["set"] == "final"]
    if sizes(rows) != FINAL_SIZE:
        raise SystemExit(f"The final set must have {FINAL_SIZE}, and yours has {sizes(rows)}. Nothing was run.")
    results = {"always I don't know": refuse_all(rows), "plain": judge(rows, Assistant()),
               name: judge(rows, Assistant(settings))}
    path.write_text(json.dumps({"date": date.today().isoformat(), "settings": settings, "results": results},
                               indent=1), encoding="utf-8")
    mine = results[name]
    for row in mine:
        if row["box"] not in GOOD or not row["ok"]:
            show(row)
    for title, part in results.items():
        print(f"\n{title}: good outcomes {share(sum(row['box'] in GOOD for row in part), len(part))}")
        table(part)
    print("\nThe pass mark")
    lines = verdict(mine)
    good = [sum(row["box"] in GOOD for row in part) for part in results.values()]
    lines.append((f"good outcomes, more than both baselines ({good[0]} and {good[1]})",
                  good[2], good[2] > max(good[:2])))
    for what, number, passed in lines:
        print(f"  {'pass' if passed else 'FAIL'}  {what}: {number}")
    print("PASS" if all(passed for _, _, passed in lines) else "FAIL")


# ---------- 4. The checks ----------
def check():
    # the sums of the lesson
    def rounded(good, n):
        return tuple(round(100 * x) for x in wilson(good, n))
    assert rounded(11, 14) == (52, 92) and rounded(1, 6) == (3, 56)
    assert mcnemar(0, 6) == 2 / 64 and mcnemar(0, 5) == 2 / 32
    assert (math.comb(6, 0) + math.comb(6, 1)) / 2 ** 6 == 7 / 64
    row, none = {"expected": ["15"]}, {"expected": []}
    for text, one, two in (("Delivery costs 15 pounds [1].", "right", "made up"),
                           ("Delivery costs 12 pounds [1].", "wrong", "made up"),
                           (REFUSAL, "needless refusal", "right refusal")):
        assert mark(row, {"answer": text}) == one and mark(none, {"answer": text}) == two

    rows, pages = load_questions(), load_pages()
    assert set(pages) - set(newest(pages)) == {"delivery-old.md"}
    for part in ("dev", "final"):
        print(f"{part}: {sizes([row for row in rows if row['set'] == part])}")

    examples = [row for row in rows if row["id"].startswith("example-")]
    print(f"\nThe {len(examples)} examples, with the plain assistant {SETTINGS['writer']!r}:")
    for row in judge(examples, Assistant()):
        show(row)
    print("\nThe sums and the files are as the lesson says.")


def main():
    parser = argparse.ArgumentParser(description="Test the assistant of Project 1.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    d = commands.add_parser("dev")
    d.add_argument("--name", required=True)
    d.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE")
    c = commands.add_parser("compare")
    c.add_argument("base")
    c.add_argument("new")
    f = commands.add_parser("final")
    f.add_argument("--name", required=True, help="the development run whose settings you want to test")
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "dev":
        dev(args.name, read_settings(args.set))
    elif args.command == "compare":
        compare(args.base, args.new)
    else:
        final(args.name)


if __name__ == "__main__":
    main()
