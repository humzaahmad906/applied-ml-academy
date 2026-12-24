"""Lesson 10.18: from a change to the jobs that must run. Tried on toy inputs, never inside GitHub Actions.

    python code/changes_lab.py                                  the lab: examples, costs and a forgotten link
    git diff --name-only --no-renames -z HEAD~1 HEAD | python code/changes_lab.py --trigger push
                                                           one line per job, as model_ci.yml uses it

Standard library only, so that CI can start it before anything is installed.
"""

import argparse
import ast
import sys
from fnmatch import fnmatchcase

# What each job costs in minutes. Example values.
MINUTES = {"unit": 1, "small_train": 2, "service": 2, "data_checks": 2, "full_train": 36, "gate": 2,
           "release": 1}

# A job is useless without the jobs behind it.
NEEDS = {"small_train": {"unit"}, "service": {"unit"}, "full_train": {"data_checks"},
         "gate": {"full_train"}}

EVERYTHING = {"unit", "small_train", "service", "data_checks", "full_train", "gate"}

# The first pattern that fits decides. "*" also matches "/".
RULES = [
    ("docs/*", set()),
    ("*.md", set()),
    ("tests/*", {"unit", "small_train", "service"}),
    ("service/*", {"service"}),
    ("features/*", {"small_train", "service", "gate"}),
    ("training/*", {"small_train", "gate"}),
    ("config/*", {"small_train", "gate"}),
    ("data/*.key", {"gate"}),              # small made-up data cannot test new real data
]                                          # uv.lock, .github and all unknown files: EVERYTHING

# The same table as somebody first wrote it. The lab shows what is missing.
FIRST_TRY = [(p, jobs - {"service"} if p == "features/*" else jobs) for p, jobs in RULES]


def with_needs(jobs):
    """Add everything that the chosen jobs depend on."""
    jobs, waiting = set(jobs), list(jobs)
    while waiting:
        for needed in NEEDS.get(waiting.pop(), ()):
            if needed not in jobs:
                jobs.add(needed)
                waiting.append(needed)
    return jobs


def rule_for(path, rules=RULES):
    for pattern, jobs in rules:
        if fnmatchcase(path, pattern):
            return jobs
    return EVERYTHING                      # we do not know this file, so we take no risk


def jobs_for(paths, trigger="pull_request", rules=RULES):
    """trigger: pull_request, push, schedule or workflow_dispatch (GitHub's names)."""
    if trigger == "workflow_dispatch":
        return {"release"}                 # move an alias. Nothing is trained.
    if trigger == "schedule":
        return with_needs({"unit", "gate"})
    if trigger not in ("pull_request", "push"):
        raise ValueError(f"unknown trigger: {trigger!r}")
    jobs = set()
    for path in paths:
        jobs |= rule_for(path, rules)
    jobs = with_needs(jobs)
    if trigger == "pull_request":          # unreviewed code never meets real data
        jobs -= {"data_checks", "full_train", "gate"}
    return jobs


# ---------- is the table complete? ----------

def imports_of(source, files):
    """The files of this project that a source text imports."""
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names |= {node.module} | {f"{node.module}.{alias.name}" for alias in node.names}
    return {name.replace(".", "/") + ".py" for name in names} & set(files)


def forgotten(files, rules=RULES):
    """files: path -> source text. Returns (changed, user, jobs) for each missing link.

    If user.py imports changed.py, then a change in changed.py must start every job that
    a change in user.py starts. Checking direct imports is enough: chains follow.
    """
    missing = []
    for user, source in sorted(files.items()):
        for changed in sorted(imports_of(source, files)):
            lost = with_needs(rule_for(user, rules)) - with_needs(rule_for(changed, rules))
            if lost:
                missing.append((changed, user, sorted(lost)))
    return missing


def weekly_minutes(requests, full, small, nights=7):
    """Machine time per week: (full training on every request, small on requests and full at night)."""
    return requests * full, requests * small + nights * full


TOY_PROJECT = {
    "features/spend.py": "import pandas as pd\n",
    "training/train.py": "from features.spend import spend_90d\n",
    "service/app.py": "from features import spend\n",
}


def lab():
    changes = {
        "a typo in the docs": ["docs/setup.md"],
        "a new time limit in the service": ["service/app.py"],
        "spend without returns": ["features/spend.py"],
        "a new data key": ["data/orders.key"],
        "new library versions": ["uv.lock"],
        "a file nobody thought of": ["tools/export.sh"],
    }
    for trigger in ("pull_request", "push"):
        print(f"\n{trigger}")
        for name, paths in changes.items():
            jobs = jobs_for(paths, trigger)
            print(f"  {name:32s} {sum(MINUTES[j] for j in jobs):3d} min  {', '.join(sorted(jobs)) or '-'}")
    print("\nnightly:", ", ".join(sorted(jobs_for([], "schedule"))))
    print("minutes per week, always full against small plus nightly:", weekly_minutes(20, 40, 3))
    print("\nmissing links in the first table:", forgotten(TOY_PROJECT, FIRST_TRY))
    print("missing links in the repaired table:", forgotten(TOY_PROJECT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trigger", help="write job=true or job=false lines for GitHub")
    trigger = parser.parse_args().trigger
    if not trigger:
        return lab()
    paths = [p for p in sys.stdin.read().split("\0") if p]
    chosen = jobs_for(paths, trigger)
    for job in sorted(MINUTES):            # only our own names are printed, never a file name
        print(f"{job}={'true' if job in chosen else 'false'}")


if __name__ == "__main__":
    main()
