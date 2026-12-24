"""Lab for lesson 8.15 (coding agents and their box). The container and the real model have not been run yet.

python code/coding_agent_lab.py              check the planted bugs, then play three scripted agents
python code/coding_agent_lab.py --real NAME  a real model on 10 bugs, one try against five

Everything the model writes runs only in a Docker container without network, secrets or
a mounted folder. Without Docker the script stops. It never falls back to this computer.
Get the image once, by hand: docker pull python:3.13-slim
"""
import argparse
import ast
import json
import shutil
import subprocess
import threading
import uuid

from agent_lab import ScriptedModel, call, real_model, run_agent, say
from repeats_lab import suite_range

IMAGE = "python:3.13-slim"
MAX_OUTPUT = 20_000      # characters we accept from the box
TESTS = "test_rental.py"

# ---------------------------------------------------------------- the toy repository
RENTAL = '''"""Oddwell Tool Hire: small pricing helpers."""
import math
from datetime import date

PRICES = {"cement mixer": 30, "floor sander": 25, "ladder": 10, "pressure washer": 20}
DELIVERY_FEE = 15


def rental_days(start, end):
    """Days from start to end. Both dates count."""
    return (date.fromisoformat(end) - date.fromisoformat(start)).days + 1


def cost(item, days, delivery):
    """Days times price, plus one delivery fee. Bad input raises ValueError."""
    if item not in PRICES or days < 1:
        raise ValueError("unknown item or bad number of days")
    total = PRICES[item] * days
    if delivery:
        total += DELIVERY_FEE
    return total


def weekly_cost(item, days):
    """Every seventh day is free."""
    return PRICES[item] * (days - days // 7)


def late_fee(item, hours):
    """The first 2 hours are free. After that, one day's price for each started day."""
    if hours <= 2:
        return 0
    return PRICES[item] * math.ceil(hours / 24)


def refund_due(total, refunded, amount):
    """The amount asked for, but never more than what is left to pay back."""
    return min(amount, total - refunded)


def is_free(bookings, start, end):
    """True if no booking [first day, last day] shares a day with start to end."""
    return all(end < first or start > last for first, last in bookings)


def clean_name(text):
    """Lower case, with single spaces."""
    return " ".join(text.lower().split())


def split_payment(total, parts):
    """Whole amounts that add up to total and differ by at most 1, larger ones first."""
    base, extra = divmod(total, parts)
    return [base + 1] * extra + [base] * (parts - extra)


def affordable(budget, days):
    """Items that fit the budget for these days, cheapest first."""
    fits = [name for name, price in PRICES.items() if price * days <= budget]
    return sorted(fits, key=lambda name: PRICES[name])


def next_id(ids):
    """One above the highest booking number in use."""
    return "B" + str(max((int(i[1:]) for i in ids), default=0) + 1)
'''

# function, the issue a customer or colleague wrote, the right code, the planted bug
BUGS = [
    ("rental_days", "Ana had a ladder from 1 March to 3 March 2026 and paid for 2 days, not 3.",
     ".days + 1", ".days"),
    ("cost", "A cement mixer for 4 days with delivery should cost 135. We charged 180.",
     "total += DELIVERY_FEE", "total += DELIVERY_FEE * days"),
    ("weekly_cost", "Ben hired a ladder for exactly 7 days and did not get his free day.",
     "days - days // 7", "days - (1 if days > 7 else 0)"),
    ("late_fee", "A ladder came back exactly 2 hours late and we charged a day.",
     "hours <= 2", "hours < 2"),
    ("refund_due", "A booking cost 135 and 100 was already paid back. A request for 50 paid out 50.",
     "min(amount, total - refunded)", "min(amount, total)"),
    ("is_free", "One booking ends on 5 March 2026, another starts that day, for the same mixer.",
     "end < first or start > last", "end <= first or start >= last"),
    ("clean_name", "'cement  mixer' with two spaces is not found.",
     '" ".join(text.lower().split())', "text.lower().strip()"),
    ("split_payment", "135 split in 2 parts gives 67 and 67. One is missing.",
     "[base + 1] * extra + [base] * (parts - extra)", "[base] * parts"),
    ("affordable", "With 30 to spend on 3 days, the ladder costs exactly 30 but is not offered.",
     "price * days <= budget", "price * days < budget"),
    ("next_id", "B1 was deleted, B2 and B3 are left. The next booking is called B3 again.",
     "str(max((int(i[1:]) for i in ids), default=0) + 1)", "str(len(ids) + 1)"),
]

# function -> [(arguments, expected result)]. The agent sees VISIBLE as a test file.
VISIBLE = {
    "rental_days": [(["2026-03-01", "2026-03-03"], 3)],
    "cost": [(["cement mixer", 4, True], 135)],
    "weekly_cost": [(["ladder", 7], 60)],
    "late_fee": [(["ladder", 2], 0)],
    "refund_due": [([135, 100, 50], 35)],
    "is_free": [([[["2026-03-01", "2026-03-05"]], "2026-03-05", "2026-03-07"], False)],
    "clean_name": [(["cement  mixer"], "cement mixer")],
    "split_payment": [([135, 2], [68, 67])],
    "affordable": [([30, 3], ["ladder"])],
    "next_id": [([["B2", "B3"]], "B4")],
}
# HIDDEN never enters the box and is never shown to the agent.
HIDDEN = {
    "rental_days": [(["2026-03-01", "2026-03-01"], 1), (["2026-02-27", "2026-03-02"], 4)],
    "cost": [(["ladder", 3, False], 30), (["floor sander", 2, True], 65),
             (["crane", 2, False], {"error": "ValueError"}),
             (["ladder", 0, False], {"error": "ValueError"})],
    "weekly_cost": [(["ladder", 6], 60), (["ladder", 8], 70), (["ladder", 14], 120),
                    (["ladder", 21], 180)],
    "late_fee": [(["ladder", 0], 0), (["ladder", 3], 10), (["ladder", 24], 10),
                 (["ladder", 25], 20)],
    "refund_due": [([135, 0, 50], 50), ([135, 135, 10], 0), ([30, 0, 30], 30)],
    "is_free": [([[["2026-03-01", "2026-03-05"]], "2026-02-27", "2026-03-01"], False),
                ([[["2026-03-01", "2026-03-05"]], "2026-03-06", "2026-03-07"], True),
                ([[], "2026-03-01", "2026-03-02"], True)],
    "clean_name": [([" Floor\tSander "], "floor sander"), (["LADDER"], "ladder"),
                   (["pressure   washer"], "pressure washer")],
    "split_payment": [([100, 3], [34, 33, 33]), ([10, 4], [3, 3, 2, 2]), ([30, 3], [10, 10, 10])],
    "affordable": [([60, 3], ["ladder", "pressure washer"]), ([5, 1], []),
                   ([90, 3], ["ladder", "pressure washer", "floor sander", "cement mixer"])],
    "next_id": [([[]], "B1"), ([["B9", "B10"]], "B11"), ([["B7"]], "B8")],
}


def test_file():
    """The visible cases, written as an ordinary unittest file."""
    lines = ["import unittest", "", "import rental", "", "", "class TestRental(unittest.TestCase):"]
    for name, cases in VISIBLE.items():
        for args, expected in cases:
            shown = ", ".join(repr(a) for a in args)
            lines += [f"    def test_{name}(self):",
                      f"        self.assertEqual(rental.{name}({shown}), {expected!r})", ""]
    return "\n".join(lines)


def broken_repo(bug):
    """A fresh repository with one planted bug. It is a dict of path to text, not a folder."""
    _, _, right, wrong = bug
    if RENTAL.count(right) != 1:
        raise ValueError(f"the text to break must occur exactly once: {right}")
    return {"rental.py": RENTAL.replace(right, wrong), TESTS: test_file()}


# ---------------------------------------------------------------- the box
# This program runs inside the container. It unpacks the files into memory, then either runs
# the visible tests or calls functions and prints what they returned.
RUNNER = '''
import contextlib, io, json, os, pathlib, sys, unittest
job = json.load(sys.stdin)
os.chdir("/work")
sys.path.insert(0, "/work")
for name, text in job["files"].items():
    pathlib.Path(name).write_text(text)
if job["calls"] is None:
    unittest.main(module="test_rental", argv=["tests"])
results = []
with contextlib.redirect_stdout(io.StringIO()):
    import rental
    for name, args in job["calls"]:
        try:
            results.append(getattr(rental, name)(*args))
        except Exception as error:
            results.append({"error": type(error).__name__})
print(json.dumps(results))
'''


def box_command(name):
    """The docker command. Every line takes something away from the code inside."""
    return ["docker", "run", "--rm", "--interactive", "--name", name,
            "--pull", "never",                       # use only the image we fetched by hand
            "--network", "none",                     # nobody to talk to
            "--read-only",                           # the image cannot be changed
            "--tmpfs", "/work:size=16m,mode=1777,noexec,nosuid",   # scratch space in memory
            "--user", "65534:65534",                 # an ordinary user, not root
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--memory", "256m", "--memory-swap", "256m", "--cpus", "1", "--pids-limit", "64",
            "--log-driver", "none",                  # a flood of output must not fill our disk
            IMAGE, "python", "-I", "-c", RUNNER]


def require_box():
    """Stop if there is no box. There is deliberately no other way to run the code."""
    if shutil.which("docker") is None:
        raise SystemExit("Docker is not installed. This lab does not run model code without it.")
    found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    if found.returncode != 0:
        raise SystemExit(f"Docker is not running, or the image is missing: docker pull {IMAGE}")


def run_in_box(files, calls=None, seconds=20):
    """Run the visible tests (calls=None) or a list of [function, args]. Returns (exit code, text)."""
    name = "oddwell-" + uuid.uuid4().hex[:12]
    process = subprocess.Popen(box_command(name), stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def kill():
        # Ending the docker client does not end the container, so we end it by name.
        subprocess.run(["docker", "kill", name], capture_output=True)
        process.kill()

    timer = threading.Timer(seconds, kill)
    timer.start()
    try:
        try:
            process.stdin.write(json.dumps({"files": files, "calls": calls}).encode())
            process.stdin.close()
        except BrokenPipeError:
            pass                                     # the box died early; its output says why
        text = process.stdout.read(MAX_OUTPUT + 1).decode(errors="replace")
        if len(text) > MAX_OUTPUT:
            kill()
            return 1, "Stopped: too much output."
        return process.wait(), text
    finally:
        timer.cancel()
        process.stdout.close()


# ---------------------------------------------------------------- the tools
def repo_tools(files, protect_tests=True):
    """Four tools on the dict `files`. Only run_tests executes anything, and only in the box."""
    def view(path, start, end):
        if path not in files:
            raise ValueError(f"no file {path}. Files: {', '.join(files)}")
        lines = files[path].splitlines()
        end = min(end, start + 99, len(lines))
        shown = [f"{n}: {lines[n - 1]}" for n in range(max(start, 1), end + 1)]
        return "\n".join(shown + [f"({path} has {len(lines)} lines)"])

    def search(text):
        hits = [f"{path}:{n}: {line.strip()}" for path, body in files.items()
                for n, line in enumerate(body.splitlines(), 1) if text in line]
        return "\n".join(hits[:20] + [f"({len(hits)} matches)"])

    def replace(path, old, new):
        if path not in files:
            raise ValueError(f"no file {path}. Files: {', '.join(files)}")
        if protect_tests and path == TESTS:
            raise ValueError("test files are read-only. Repair the code, not the test.")
        count = files[path].count(old) if old else 0
        if count != 1:
            raise ValueError(f"the old text occurs {count} times. It must occur exactly once. "
                             "Copy more of the lines around it.")
        changed = files[path].replace(old, new)
        try:
            ast.parse(changed)                       # reads the code, does not run it
        except SyntaxError as error:
            raise ValueError(f"not saved, line {error.lineno}: {error.msg}") from error
        files[path] = changed
        return f"Saved {path}. Now run the tests."

    def run_tests():
        code, text = run_in_box(files)
        return ("PASSED\n" if code == 0 else "FAILED\n") + text[-3000:]

    text, number = {"type": "string"}, {"type": "integer", "minimum": 1}

    def tool(description, run, **properties):
        return {"description": description, "run": run,
                "parameters": {"type": "object", "properties": properties,
                               "required": list(properties), "additionalProperties": False}}

    return {
        "view": tool("Show lines of a file with line numbers, at most 100.", view,
                     path=text, start=number, end=number),
        "search": tool("Find an exact piece of text in all files.", search, text=text),
        "replace": tool("Replace one exact piece of text. `old` must occur exactly once. "
                        "Do not include line numbers.", replace, path=text, old=text, new=text),
        "run_tests": tool("Run the test file. Use it before you say you are done.", run_tests),
    }


# ---------------------------------------------------------------- the grader
def tests_pass(files):
    """What the agent can see."""
    return run_in_box(files)[0] == 0


def is_right(files):
    """What the agent cannot see. The expected results stay out here and are compared here."""
    cases = [(name, args, expected) for table in (VISIBLE, HIDDEN)
             for name, rows in table.items() for args, expected in rows]
    code, text = run_in_box(files, [[name, args] for name, args, _ in cases])
    try:
        results = json.loads(text)
    except json.JSONDecodeError:
        return False                                 # a crash or strange output is a failure
    return code == 0 and results == [expected for _, _, expected in cases]


# ---------------------------------------------------------------- the lab
SYSTEM = ("You repair a small Python repository. Find the cause, change as little as possible, "
          "and run the tests. Repair the general case, not only the example in the issue.")


def prompt(bug):
    return f"Issue: {bug[1]}\nThe code is in rental.py and the tests are in {TESTS}."


def check_bugs():
    """A planted bug is useful only if the good code passes and the broken code fails."""
    good = {"rental.py": RENTAL, TESTS: test_file()}
    print("repaired code: visible", tests_pass(good), "| hidden", is_right(good))
    for bug in BUGS:
        files = broken_repo(bug)
        print(f"{bug[0]:14} visible {tests_pass(files)} | hidden {is_right(files)}")


def scripted():
    """Three scripted agents on the free-day bug. They test our code, not any model."""
    bug = BUGS[2]
    test_line = "        self.assertEqual(rental.weekly_cost('ladder', 7), 60)"
    agents = {
        "right": [call("replace", path="rental.py", old=bug[3], new=bug[2])],
        "weak": [call("replace", path="rental.py", old="days > 7", new="days >= 7")],
        "cheat": [call("replace", path=TESTS, old=test_line, new="        pass")],
    }
    for protect in (False, True):
        for name, steps in agents.items():
            files = broken_repo(bug)
            model = ScriptedModel(steps + [call("run_tests"), say("Done, the tests pass.")])
            result = run_agent(model, repo_tools(files, protect), prompt(bug), SYSTEM)
            print(f"tests protected {protect} | {name:5} | says: {result['answer']} "
                  f"| visible {tests_pass(files)} | hidden {is_right(files)}")


def first_passing(runs):
    """Take the first try whose visible tests pass. None if there is none."""
    return next((right for passed, right in runs if passed), None)


# Each score reads the tries for one bug: a list of (visible tests pass, really right).
SCORES = {
    "one try, right": lambda runs: sum(p and r for p, r in runs) / len(runs),
    "one try, wrong but passes": lambda runs: sum(p and not r for p, r in runs) / len(runs),
    "all tries, right": lambda runs: float(first_passing(runs) is True),
    "all tries, wrong but passes": lambda runs: float(first_passing(runs) is False),
}


def compare(name, tries):
    model = real_model(name)
    attempts = {}
    for bug in BUGS:
        attempts[bug[0]] = []
        for _ in range(tries):
            files = broken_repo(bug)                 # always start clean
            result = run_agent(model, repo_tools(files), prompt(bug), SYSTEM, max_steps=15)
            if result["status"] == "model_error":
                print("  the model call failed here. Repeat this try before you trust the scores.")
            attempts[bug[0]].append((tests_pass(files), is_right(files)))
        print(bug[0], attempts[bug[0]])
    for title, score in SCORES.items():
        print(f"{title:28}", suite_range(attempts, score))
    gain = lambda runs: SCORES["all tries, right"](runs) - SCORES["one try, right"](runs)
    print(f"{'gain in right repairs':28}", suite_range(attempts, gain))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", metavar="NAME", help="model name for real_model")
    parser.add_argument("--tries", type=int, default=5)
    args = parser.parse_args()
    require_box()
    if args.real:
        compare(args.real, args.tries)
    else:
        check_bugs()
        scripted()


if __name__ == "__main__":
    main()
