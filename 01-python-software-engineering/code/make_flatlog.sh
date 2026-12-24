#!/usr/bin/env bash
# Build the practice repository for lessons 1.20 and 1.21. Checked only in an empty folder, with git 2.54.
#
#   bash code/make_flatlog.sh ~/git-practice/flatlog      the folder must be new
#
# It makes six commits by an invented colleague. Author and dates are fixed, so the commits have
# the same names on every machine. The files come from the folder flatlog/ beside this script.
set -euo pipefail

folder="${1:-}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "$folder" ]]; then
    echo "usage: bash code/make_flatlog.sh NEW_FOLDER" >&2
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
mkdir -p src/flatlog tests

copy() {                                    # copy FILE...: take the finished version of each file
    for file in "$@"; do
        cp "$here/flatlog/$file" "$file"
    done
}

save() {                                    # save DATE MESSAGE [BODY]: commit every file here
    git -c core.autocrlf=false add --force .
    GIT_AUTHOR_NAME="Colleague" GIT_AUTHOR_EMAIL="colleague@example.com" GIT_AUTHOR_DATE="$1" \
    GIT_COMMITTER_NAME="Colleague" GIT_COMMITTER_EMAIL="colleague@example.com" GIT_COMMITTER_DATE="$1" \
        git -c commit.gpgsign=false commit --quiet -m "$2" ${3:+-m "$3"}
}

# 1
cat > README.md <<'MD'
# flatlog

People who share a flat write down what they buy in one file. flatlog says who owes whom.

One purchase per line: `date,category,amount,note,payer`. The note may be empty.
MD
copy .gitignore pyproject.toml src/flatlog/__init__.py src/flatlog/model.py src/flatlog/reader.py
copy tests/test_reader.py
save "2026-02-02T10:00:00+00:00" "Read the shared file"

# 2: the version of shares.py that was right
cat > src/flatlog/shares.py <<'PY'
"""Who has to carry how much of each purchase."""

from collections.abc import Iterable, Sequence

from flatlog.model import Purchase


def split_evenly(cents: int, people: Sequence[str]) -> dict[str, int]:
    """Split an amount between people. Return name -> share in cents."""
    share, left_over = divmod(cents, len(people))
    result = {}
    for place, name in enumerate(people):
        result[name] = share + 1 if place < left_over else share
    return result


def balances(purchases: Iterable[Purchase], people: Sequence[str]) -> dict[str, int]:
    """Return name -> what this person paid minus what they should carry."""
    result = dict.fromkeys(people, 0)
    for purchase in purchases:
        result[purchase.payer] += purchase.cents
        for name, share in split_evenly(purchase.cents, people).items():
            result[name] -= share
    return result
PY
copy tests/test_shares.py
save "2026-02-03T10:00:00+00:00" "Split a purchase so that the shares add up" \
    "The cents that are left over go to the first people in the list, one each."

# 3
copy src/flatlog/settle.py tests/test_settle.py
save "2026-02-04T10:00:00+00:00" "Settle with few payments"

# 4
copy src/flatlog/report.py src/flatlog/cli.py tests/test_cli.py shared.csv
save "2026-03-16T10:00:00+00:00" "Print the report"

# 5
copy src/flatlog/shares.py
save "2026-03-17T10:00:00+00:00" "Shorten split_evenly" \
    "The remainder was hard to read. All tests pass."

# 6
copy README.md
save "2026-03-18T10:00:00+00:00" "README: how to start the command"

echo "Ready: $folder"
