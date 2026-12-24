"""Lesson 8.16: check a written spec, the code built from it, and the diff. Tried once on the toy example below, never on a real project.

    python code/spec_check.py                                     # the late fee example, with five wrong versions
    python code/spec_check.py --spec SPEC.md                      # is this spec ready to hand over?
    python code/spec_check.py --spec SPEC.md --function pricing:late_fee    # does the code give the results in the spec?
    git diff main...HEAD | python code/spec_check.py --spec SPEC.md --diff -   # does the change stay inside the spec?

--function imports and runs code from the current folder. Do that in the box of lesson 8.15 if nobody has read it.
"""
import argparse
import ast
import fnmatch
import importlib
import re
import sys
from pathlib import Path

SPEC = """# Late fee

Goal: a customer who brings an item back late pays for the extra time.
May change: pricing.py, tests/test_pricing.py
Not in this job: sending the bill, changing a booking, damaged items.

## Rules

R1. Up to 2 hours late costs nothing.
R2. After that, every started day costs one daily price.
R3. The fee is never more than 5 daily prices.
R4. Hours below zero are a mistake of the caller and raise ValueError.

## Examples

| Rule | item | hours_late | Result |
|---|---|---|---|
| R1 | "ladder" | 0 | 0 |
| R1 | "ladder" | 2 | 0 |
| R2 | "ladder" | 3 | 10 |
| R2 | "ladder" | 24 | 10 |
| R2 | "ladder" | 25 | 20 |
| R3 | "ladder" | 120 | 50 |
| R3 | "ladder" | 121 | 50 |
| R4 | "ladder" | -1 | ValueError |
"""

VAGUE = ("properly", "correctly", "appropriate", "reasonable", "as needed", "user-friendly", "robust", "etc")


# ---------- 1. Read the spec ----------
def read_spec(text):
    """Rules, examples and the files that may change. An example is (rule, args, result)."""
    rules = dict(re.findall(r"^(R\d+)\.\s+(.+)$", text, re.MULTILINE))
    allowed = re.search(r"^May change:\s*(.+)$", text, re.MULTILINE)
    examples = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.lstrip().startswith("|") and re.fullmatch(r"R\d+", cells[0]):
            *args, result = cells[1:]
            examples.append((cells[0], [ast.literal_eval(a) for a in args],
                             result if result.endswith("Error") else ast.literal_eval(result)))
    return {"text": text, "rules": rules, "examples": examples,
            "allowed": [p.strip() for p in allowed.group(1).split(",")] if allowed else []}


def check_spec(spec):
    """What is missing before an agent, or a colleague, can start."""
    problems = []
    for rule in spec["rules"]:
        count = sum(name == rule for name, _, _ in spec["examples"])
        if count == 0:
            problems.append(f"{rule} has no example, so nobody can check it")
    for name in sorted({name for name, _, _ in spec["examples"]} - set(spec["rules"])):
        problems.append(f"an example belongs to {name}, and there is no such rule")
    if not spec["rules"]:
        problems.append("there are no rules (R1., R2., ...)")
    if not spec["allowed"]:
        problems.append("the line 'May change:' is missing")
    if "Not in this job:" not in spec["text"]:
        problems.append("the line 'Not in this job:' is missing")
    for word in VAGUE:
        if re.search(rf"\b{re.escape(word)}\b", spec["text"], re.IGNORECASE):
            problems.append(f"{word!r} cannot be checked. Say what you would look at")
    return problems


# ---------- 2. The examples are the judge ----------
def run_examples(spec, function):
    """Call the function for every example. Returns the ones that differ."""
    wrong = []
    for rule, args, expected in spec["examples"]:
        try:
            got = function(*args)
        except Exception as error:                         # any error is a result here
            got = type(error).__name__
        if got != expected or type(got) is not type(expected):
            wrong.append(f"{rule}: {tuple(args)} should give {expected!r}, got {got!r}")
    return wrong


# ---------- 3. Does the change stay inside the job? ----------
def is_test(path):
    name = path.rsplit("/", 1)[-1]
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def check_diff(diff, allowed, max_lines=200):
    """Read a git diff as text. It finds places to look at. It cannot say that a change is good."""
    problems, path, changed, removed, added = [], None, 0, 0, 0
    old = None
    in_hunk = False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            path, in_hunk = None, False
            names = re.fullmatch(r"diff --git a/(.+) b/(.+)", line)       # also there for renamed and binary files
            if not names:
                problems.append(f"cannot read the file name, look yourself: {line}")
            for name in dict.fromkeys(names.groups() if names else ()):
                if not any(fnmatch.fnmatch(name, pattern) for pattern in allowed):
                    problems.append(f"{name} is not in 'May change'")
        elif not in_hunk and line.startswith("--- "):
            old = line[4:].removeprefix("a/")
        elif not in_hunk and line.startswith("+++ "):
            path = line[4:].removeprefix("b/")
            path = old if path == "/dev/null" else path
        elif line.startswith("@@"):
            in_hunk = True
        elif in_hunk and line[:1] in "+-" and line:
            changed += 1
            text = line[1:].strip()
            if path and is_test(path):
                counts = text.startswith("assert ") or "pytest.raises" in text
                removed += line[0] == "-" and counts
                added += line[0] == "+" and counts
                if line[0] == "+" and re.search(r"\b(skip|skipif|xfail)\b", text):
                    problems.append(f"{path}: a test is skipped: {text}")
            elif line[0] == "+" and re.match(r"except(\s+(Base)?Exception\b.*)?\s*:", text):
                problems.append(f"{path}: this can hide an error: {text}")
    if removed:
        problems.append(f"{removed} checks were removed from tests and {added} added. Read each one")
    if changed > max_lines:
        problems.append(f"{changed} changed lines. Can this be two changes?")
    return problems


# ---------- 4. The toy example: one right version and five wrong ones ----------
PRICES = {"ladder": 10}


def late_fee(item, hours_late):
    if hours_late < 0:
        raise ValueError("hours_late must be zero or more")
    if hours_late <= 2:
        return 0
    started_days = -(-hours_late // 24)                    # round up
    return min(started_days, 5) * PRICES[item]


def full_days_only(item, hours_late):
    if hours_late < 0:
        raise ValueError
    return 0 if hours_late <= 2 else min(max(hours_late // 24, 1), 5) * PRICES[item]


def days_after_the_free_hours(item, hours_late):
    if hours_late < 0:
        raise ValueError
    return min(-(-max(hours_late - 2, 0) // 24), 5) * PRICES[item]


def two_hours_cost(item, hours_late):
    return 0 if hours_late < 2 and hours_late >= 0 else late_fee(item, max(hours_late, 3) if hours_late >= 0 else -1)


def no_highest_fee(item, hours_late):
    if hours_late < 0:
        raise ValueError
    return 0 if hours_late <= 2 else -(-hours_late // 24) * PRICES[item]


def hides_the_mistake(item, hours_late):
    return 0 if hours_late < 0 else late_fee(item, hours_late)


WRONG = [full_days_only, days_after_the_free_hours, two_hours_cost, no_highest_fee, hides_the_mistake]

BAD_DIFF = """diff --git a/pricing.py b/pricing.py
--- a/pricing.py
+++ b/pricing.py
@@ -10,2 +10,8 @@
+def late_fee(item, hours_late):
+    try:
+        return fee_for(PRICES[item], hours_late)
+    except Exception:
+        return 0
diff --git a/tests/test_pricing.py b/tests/test_pricing.py
--- a/tests/test_pricing.py
+++ b/tests/test_pricing.py
@@ -4,3 +4,3 @@
-    assert weekly_cost("ladder", 14) == 120
+    assert weekly_cost("ladder", 14)
diff --git a/billing.py b/billing.py
--- a/billing.py
+++ b/billing.py
@@ -1,1 +1,1 @@
-ROUND_TO = 1
+ROUND_TO = 5
"""


def demo():
    spec = read_spec(SPEC)
    assert check_spec(spec) == [] and run_examples(spec, late_fee) == []
    no_example = read_spec(SPEC.replace('| R4 | "ladder" | -1 | ValueError |\n', ""))
    assert any("R4 has no example" in p for p in check_spec(no_example))
    assert check_diff("", spec["allowed"]) == []
    moved = "diff --git a/pricing.py b/prices/pricing.py\nsimilarity index 100%\n"
    assert check_diff(moved, spec["allowed"]) == ["prices/pricing.py is not in 'May change'"]
    print("The spec is complete, and the right version passes.\n")
    for function in WRONG:
        print(f"{function.__name__}:")
        for line in run_examples(spec, function) or ["  no example notices it. Which one is missing?"]:
            print(f"  {line}")
    print("\nThe diff:")
    for line in check_diff(BAD_DIFF, spec["allowed"]):
        print(f"  {line}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--function", metavar="MODULE:NAME")
    parser.add_argument("--diff", help="a file with the output of git diff, or - for standard input")
    args = parser.parse_args()
    if not args.spec:
        if args.function or args.diff:
            parser.error("--function and --diff need --spec")
        demo()
        return
    spec = read_spec(args.spec.read_text(encoding="utf-8"))
    problems = check_spec(spec)
    if args.function:
        module, name = args.function.split(":")
        sys.path.insert(0, "")
        problems += run_examples(spec, getattr(importlib.import_module(module), name))
    if args.diff:
        diff = sys.stdin.read() if args.diff == "-" else Path(args.diff).read_text(encoding="utf-8")
        problems += check_diff(diff, spec["allowed"])
    for problem in problems:
        print(problem)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
