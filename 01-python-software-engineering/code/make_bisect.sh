#!/usr/bin/env bash
# Build a practice repository for lesson 1.39: one of 16 commits broke the filter.
# Checked only in an empty folder, with git 2.54.
#
#   bash code/make_bisect.sh ~/git-practice/bisect      the folder must be new
#
# The tag "good" is the last version that is known to work. check_filter.py is not in any commit.
# Do not read on before you have found the commit.
set -euo pipefail

folder="${1:-}"

if [[ -z "$folder" ]]; then
    echo "usage: bash make_bisect.sh NEW_FOLDER" >&2
    exit 2
fi
if [[ -e "$folder" ]]; then
    echo "$folder already exists. Choose a new folder." >&2
    exit 1
fi

mkdir -p "$folder"
cd "$folder"
if git rev-parse --git-dir > /dev/null 2>&1; then
    echo "$folder is inside another repository. Choose a place outside it." >&2
    rmdir "$PWD"
    exit 1
fi

git init --quiet -b main
git config user.name "Practice"             # these settings belong to this folder only
git config user.email "practice@example.com"
git config commit.gpgsign false

save() {                                    # save MESSAGE: commit every file here
    git add .
    git commit --quiet -m "$1"
}

help_line() {                               # help_line TEXT: one more line of help, one commit
    echo "$1" >> help.txt
    save "Help: $1"
}

cat > filter.py <<'PY'
def wanted(entries, category):
    name = category.strip().lower()
    found = []
    for entry in entries:
        if entry["category"] == name:
            found.append(entry)
    return found
PY
echo "Spendlog, help" > help.txt
save "Filter entries by category"
git tag good

help_line "Amounts have two decimals."                                           # 1
help_line "A day looks like 2026-03-21."                                         # 2
cat > filter.py <<'PY'
def wanted(entries, category):
    """Return the entries of one category."""
    name = category.strip().lower()
    found = []
    for entry in entries:
        if entry["category"] == name:
            found.append(entry)
    return found
PY
save "Describe the filter"                                                       # 3
help_line "Notes are private."                                                   # 4
help_line "Ask for a new key if you lose yours."                                 # 5
cat > filter.py <<'PY'
def wanted(entries, category):
    """Return the entries of one category."""
    name = category.strip().lower()
    return [entry for entry in entries if entry["category"] == name]
PY
save "Use a list comprehension in the filter"                                    # 6
help_line "A page holds 50 entries."                                             # 7
help_line "Limits are per month."                                                # 8
cat >> filter.py <<'PY'


def in_month(entries, month):
    """Return the entries of one month, such as 2026-03."""
    return [entry for entry in entries if entry["day"].startswith(month)]
PY
save "Filter by month"                                                           # 9
help_line "An export is a CSV file."                                             # 10
cat > filter.py <<'PY'
def wanted(entries, category):
    """Return the entries of one category."""
    return [entry for entry in entries if entry["category"] == category.strip()]


def in_month(entries, month):
    """Return the entries of one month, such as 2026-03."""
    return [entry for entry in entries if entry["day"].startswith(month)]
PY
save "Shorten the category filter"                                               # 11
help_line "The health page needs no key."                                        # 12
cat >> filter.py <<'PY'


def between(entries, first, last):
    """Return the entries from the day `first` to the day `last`, both included."""
    return [entry for entry in entries if first <= entry["day"] <= last]
PY
save "Filter by two days"                                                        # 13
help_line "Totals are in euros."                                                 # 14
help_line "The newest entry comes last."                                         # 15
help_line "Write to us if a number looks wrong."                                 # 16

cat > check_filter.py <<'PY'
"""Exit code 0: this version is good. 1: it is bad. 125: it cannot be tested."""

import sys

sys.dont_write_bytecode = True  # no old compiled copy while git changes the files

ENTRIES = [
    {"day": "2026-03-01", "category": "food", "cents": 1250},
    {"day": "2026-03-02", "category": "transport", "cents": 300},
    {"day": "2026-03-02", "category": "food", "cents": 480},
]

try:
    from filter import wanted

    found = wanted(ENTRIES, "Food")
except Exception as error:  # a version that crashes tells us nothing about this fault
    print(f"cannot test: {error!r}")
    sys.exit(125)

print(f"entries found for 'Food': {len(found)} of 2")
sys.exit(0 if len(found) == 2 else 1)
PY

echo "Ready: $folder"
