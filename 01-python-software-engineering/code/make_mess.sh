#!/usr/bin/env bash
# Build one git accident for lesson 1.16. Checked only in an empty folder, with git 2.54.
#
#   bash make_mess.sh 1 ~/git-practice/mess1      NUMBER is 1 to 6, the folder must be new
#
# Number 5 also makes a second folder, NEW_FOLDER-remote.git, which plays the shared server.
set -euo pipefail

number="${1:-}"
folder="${2:-}"

if [[ ! "$number" =~ ^[1-6]$ ]] || [[ -z "$folder" ]]; then
    echo "usage: bash make_mess.sh 1|2|3|4|5|6 NEW_FOLDER" >&2
    exit 2
fi
if [[ -e "$folder" || -e "$folder-remote.git" ]]; then
    echo "$folder or $folder-remote.git already exists. Choose a new folder." >&2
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

food_limit() {                              # food_limit AMOUNT: change the first line
    sed "s/^food .*/food $1/" limits.txt > new.txt
    mv new.txt limits.txt
}

printf 'food 40.00\ntransport 10.00\n' > limits.txt
save "Add the first limits"
echo "Limits are per month." > README.txt
save "Explain the limits"

case "$number" in
    1)
        food_limit 45.00
        git add limits.txt
        : > limits.txt
        story="You staged a new food limit. Then a wrong command emptied limits.txt."
        ;;
    2)
        echo "fun 20.00" >> limits.txt
        save "Add a limitt for fun"
        echo "The fun limit was agreed in March." > decisions.txt
        story="The last commit has a typing mistake, and decisions.txt was left out. Nothing was pushed."
        ;;
    3)
        echo "fun 20.00" >> limits.txt
        save "Try a limit for fun"
        echo "home 70.00" >> limits.txt
        save "Try a limit for home"
        story="Your last two commits belong on a branch called more-limits, not on main. Nothing was pushed."
        ;;
    4)
        echo "fun 20.00" >> limits.txt
        save "Add a limit for fun"
        echo "home 70.00" >> limits.txt
        save "Add a limit for home"
        git reset --quiet --hard HEAD~2
        story="You ran git reset --hard HEAD~2 in the wrong folder. The limits for fun and home are gone."
        ;;
    5)
        food_limit 4.00
        save "Change the food limit"
        echo "Ask before you change a limit." >> README.txt
        save "Say who decides"
        git init --quiet --bare -b main "../$(basename "$PWD")-remote.git"
        git remote add origin "../$(basename "$PWD")-remote.git"
        git push --quiet -u origin main
        story="The food limit should be 40.00, not 4.00. The mistake is pushed, with a good commit after it."
        ;;
    6)
        git switch --quiet -c higher
        food_limit 60.00
        save "Raise the food limit"
        git switch --quiet main
        food_limit 30.00
        save "Lower the food limit"
        git merge higher > /dev/null 2>&1 || true
        story="A merge stopped in the middle. You do not know which limit is right, and you want to go back."
        ;;
esac

echo "Accident $number: $story"
echo "Folder: $PWD"
