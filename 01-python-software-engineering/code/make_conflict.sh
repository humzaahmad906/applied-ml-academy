#!/usr/bin/env bash
# Build a practice repository for lesson 1.15. Checked only in an empty folder, with git 2.54.
#
#   bash make_conflict.sh conflict ~/git-practice/conflict    both sides change one line
#   bash make_conflict.sh silent   ~/git-practice/silent      the merge is clean, the program is not
#
# The script never merges. That is your job.
set -euo pipefail

kind="${1:-}"
folder="${2:-}"

if [[ "$kind" != "conflict" && "$kind" != "silent" ]] || [[ -z "$folder" ]]; then
    echo "usage: bash make_conflict.sh conflict|silent NEW_FOLDER" >&2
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

echo "__pycache__/" > .gitignore
cat > sums.py <<'PY'
def total(amounts):
    return sum(amounts.values())
PY
save "Add the total function"                # commit A

if [[ "$kind" == "conflict" ]]; then
    cat > report.py <<'PY'
from sums import total

amounts = {"food": 4500, "transport": 600, "home": 6400, "fun": 1500}


def show(name, cents):
    print(f"{name} {cents}")


for name, cents in amounts.items():
    show(name, cents)
PY
    save "Add the report"                    # commit B

    git switch --quiet -c layout
    sed 's/{name} {cents}/{name:<10}{cents:>8}/' report.py > new.py
    mv new.py report.py
    save "Line up the columns"               # commit D
    printf '\nshow("total", total(amounts))\n' >> report.py
    save "Add a total line"                  # commit E

    git switch --quiet main
    sed 's/{cents}"/{cents \/\/ 100}.{cents % 100:02d}"/' report.py > new.py
    mv new.py report.py
    save "Show amounts with two decimals"    # commit C
else
    cat > report.py <<'PY'
from sums import total

print(total({"food": 4500, "transport": 600}))
PY
    save "Add the report"                    # commit B

    git switch --quiet -c largest
    cat > largest.py <<'PY'
from sums import total

amounts = {"food": 4500, "transport": 600, "home": 6400, "fun": 1500}
name = max(amounts, key=amounts.get)
print(name, amounts[name], "of", total(amounts))
PY
    save "Show the largest category"         # commit D

    git switch --quiet main
    for file in sums.py report.py; do
        sed 's/total(/total_cents(/; s/import total/import total_cents/' "$file" > new.py
        mv new.py "$file"
    done
    save "Rename total to total_cents"       # commit C
fi

echo "Ready: $folder"
