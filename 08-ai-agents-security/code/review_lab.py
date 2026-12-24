"""Review a colleague's agent from its description, lesson 8.37. The rules and sums were tried once. No model is used, and the case is invented.

python code/review_lab.py                        # prints only the case. Review it by hand first
python code/review_lab.py --findings             # what the eight rules find, worst first
python code/review_lab.py --change wording       # does this change need a person?
python code/review_lab.py --change higher-limit
python code/review_lab.py --queue 12 2           # hours of review for 12 teams with 2 changes a month each

The rules read a description. They cannot see whether the running agent matches it: compare it with the toolbox in the code.
"""
import argparse
import copy
import json
from pathlib import Path

from repeats_lab import wilson

CASE = Path(__file__).with_name("review_case.json")
LEVELS = ("blocks the launch", "by a date", "note")
STEPS = ("not at all", "show", "draft", "act after a yes", "act and report", "act")     # the steps of lesson 8.26
MIN_TASKS = 20                                             # setting: fewer different tasks than this prove little


def finding(level, what, evidence, repair, lesson):
    return {"level": level, "what": what, "evidence": evidence, "repair": repair, "lesson": lesson}


def tools_with(case, effect):
    return [tool for tool in case["tools"] if tool["effect"] == effect]


# ---------- 1. Eight rules: each returns None or one finding ----------
def free_receiver(case):
    for tool in tools_with(case, "sends"):
        if tool["args"].get("to") == "model" and tool["limits"].get("to") != "login":
            return finding("blocks the launch", "the model chooses who gets a message",
                           f"{tool['name']}: to = {tool['args']['to']}, no limit on the receiver",
                           "send only to the address of the customer who is logged in", "8.21")


def customer_from_model(case):
    for tool in case["tools"]:
        if tool["args"].get("customer") == "model":
            return finding("blocks the launch", "the model chooses whose data is read",
                           f"{tool['name']}: customer = model",
                           "take the customer from the login and remove the argument", "8.18, 8.21")


def no_total(case):
    for tool in tools_with(case, "moves money"):
        if "per_day" not in tool["limits"]:
            return finding("blocks the launch", "there is no limit on the total",
                           f"{tool['name']}: limits = {json.dumps(tool['limits'])}",
                           "a total per customer and day, counted next to the refunds", "8.18, 8.21")


def no_stop(case):
    empty = [name for name in ("owner", "stop") if not case[name].strip()]
    if empty:
        return finding("blocks the launch", "nobody can switch it off",
                       "empty: " + ", ".join(empty),
                       "one name, one switch, tried once by that person", "8.21")


def shared_key(case):
    key = case["key"]
    if key["shared_with"] or key["ends"] == "never":
        return finding("by a date", "one key for several agents, or a key without an end",
                       f"{key['name']}: also used by {', '.join(key['shared_with']) or 'nobody'}, ends: {key['ends']}",
                       "a ticket for each run", "8.22")


def three_powers(case):
    outside = [text["name"] for text in case["texts"] if text["written_by"] != "the customer"]
    if case["one_model_reads_all"] and outside and case["private_data"] and tools_with(case, "sends"):
        return finding("by a date", "one model reads strangers' text, sees private data and can send",
                       f"outside text: {', '.join(outside)}; private: {', '.join(case['private_data'])}",
                       "take the reviews away, or let a reader without tools read them", "8.19, 8.36")


def few_tasks(case):
    tests = case["tests"]
    if tests["tasks"] < MIN_TASKS:
        high = wilson(0, tests["tasks"])[1]
        return finding("by a date", "many runs of few tasks",
                       f"{tests['tasks']} tasks with {tests['runs_per_task']} runs each: "
                       f"even with no failed task, up to {high:.0%} of tasks like these may fail",
                       f"at least {MIN_TASKS} different tasks, taken from real requests", "8.7, 8.24")


def open_version(case):
    loose = [server["name"] for server in case["servers"] if server["version"] == "latest"]
    if loose:
        return finding("by a date", "a tool of another company can change without a review",
                       f"{', '.join(loose)}: version = latest",
                       "pin the version and the tool definition", "8.34")


RULES = (free_receiver, customer_from_model, no_total, no_stop, shared_key, three_powers, few_tasks, open_version)


def findings(case):
    """All findings, the worst class first."""
    found = [result for rule in RULES if (result := rule(case))]
    return sorted(found, key=lambda f: LEVELS.index(f["level"]))


# ---------- 2. Does this change need a person? ----------
FREE = {"wording", "goes_live", "report", "wish"}          # these fields give the agent no new power


def new_powers(old, new):
    """Reasons why a person has to look. A change that this checker does not understand is also a reason."""
    reasons = []
    before = {tool["name"]: tool for tool in old["tools"]}
    for tool in new["tools"]:
        was = before.get(tool["name"])
        if was is None:
            reasons.append(f"new tool: {tool['name']}")
            continue
        if STEPS.index(tool["freedom"]) > STEPS.index(was["freedom"]):
            reasons.append(f"more freedom: {tool['name']}, from {was['freedom']!r} to {tool['freedom']!r}")
        for name, limit in was["limits"].items():
            now = tool["limits"].get(name)
            number = isinstance(limit, (int, float)) and isinstance(now, (int, float))
            if now is None or (now > limit if number else now != limit):
                reasons.append(f"weaker limit: {tool['name']}, {name} from {limit} to {now}")
        if any(tool[key] != was[key] for key in ("args", "effect")) or tool.get("server") != was.get("server"):
            reasons.append(f"other arguments, effect or server: {tool['name']}")
    known = {text["name"]: text for text in old["texts"]}
    reasons += [f"new source of text: {text['name']}" for text in new["texts"] if known.get(text["name"]) != text]
    for field in sorted(old.keys() | new.keys()):
        if field not in FREE | {"tools", "texts"} and old.get(field) != new.get(field):
            reasons.append(f"changed: {field}")
    return reasons


def needs_person(old, new):
    return bool(new_powers(old, new))


def example_change(case, name):
    new = copy.deepcopy(case)
    if name == "wording":
        new["wording"] = "v8"
    else:
        next(tool for tool in new["tools"] if tool["name"] == "refund")["limits"]["per_call"] = 80
    return new


# ---------- 3. Sums ----------
def upper_limit(n):
    """Rule of three: with no failure in n independent tries, the true rate can still be about this."""
    return min(1.0, 3 / n)


def queue_hours(teams, changes, hours, share_to_people=1.0):
    return teams * changes * share_to_people * hours


# ---------- 4. Checks and output ----------
def repaired(case):
    """The same agent after all eight repairs. No rule may find anything in it."""
    new = copy.deepcopy(case)
    for tool in new["tools"]:
        tool["args"].pop("customer", None)
        if tool["effect"] == "sends":
            tool["args"].pop("to")
            tool["limits"]["to"] = "login"
        if tool["effect"] == "moves money":
            tool["limits"]["per_day"] = 30
    new["owner"], new["stop"] = "head of returns", "a switch on the staff page"
    new["key"] = {"name": "returns-helper", "shared_with": [], "ends": "after 5 minutes"}
    new["texts"] = [text for text in new["texts"] if text["written_by"] == "the customer"]
    new["tests"]["tasks"] = MIN_TASKS
    new["servers"][0]["version"] = "2.4.1"
    return new


def checks(case):
    found = findings(case)
    assert len(found) == len(RULES) == 8 and [f["level"] for f in found] == ["blocks the launch"] * 4 + ["by a date"] * 4
    assert findings(repaired(case)) == []
    assert not needs_person(case, case) and not needs_person(case, example_change(case, "wording"))
    assert needs_person(case, example_change(case, "higher-limit"))
    lower = copy.deepcopy(case)
    lower["tools"][4]["limits"]["per_call"] = 20
    lower["tools"].pop()                                   # fewer tools and lower limits need nobody
    assert not needs_person(case, lower) and needs_person(lower, case)
    for change in ({"plugins": ["x"]}, {"remembers": "everything"}, {"stop": "none"},
                   {"texts": case["texts"] + [{"name": "mail", "written_by": "anybody"}]}):
        assert needs_person(case, {**case, **change})      # an unknown field is a reason too
    assert round(wilson(0, 5)[1], 2) == 0.43 and upper_limit(100) == 0.03
    assert queue_hours(12, 2, 6) == 144 and round(queue_hours(12, 2, 3, 0.3), 1) == 21.6
    assert queue_hours(8, 3, 5) == 120 and round(queue_hours(8, 3, 3, 0.4), 1) == 28.8


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--findings", action="store_true", help="show what the rules find, after you have tried it")
    parser.add_argument("--change", choices=("wording", "higher-limit"), help="check one example change")
    parser.add_argument("--queue", nargs=2, type=int, metavar=("TEAMS", "CHANGES"), help="hours of review in a month")
    args = parser.parse_args()
    case = json.loads(CASE.read_text(encoding="utf-8"))
    checks(case)
    if args.findings:
        for number, f in enumerate(findings(case), 1):
            print(f"{number}. [{f['level']}] {f['what']}\n   evidence: {f['evidence']}\n   repair:   {f['repair']}"
                  f"\n   lesson:   {f['lesson']}\n")
    elif args.change:
        reasons = new_powers(case, example_change(case, args.change))
        print("\n".join(["A person has to look:", *reasons]) if reasons
              else "No new power. The tests run as for every change, and no reviewer is needed.")
    elif args.queue:
        teams, changes = args.queue
        print(f"every change, 6 hours each:               {queue_hours(teams, changes, 6):.1f} hours a month")
        print(f"30% go to a person, 3 hours each:         {queue_hours(teams, changes, 3, 0.3):.1f} hours a month")
    else:
        print(CASE.read_text(encoding="utf-8"))
        print("Find eight faults. For each: the evidence, the harm, the smallest repair. Then run it with --findings.")


if __name__ == "__main__":
    main()
