# Homework: Course 02, Command Line & Git

One block per lesson. Read the lesson first, then do the task.

## 01. The Terminal and Shell

Lesson: [01-terminal-and-shell.md](01-terminal-and-shell.md)

Open your terminal and, without using your mouse:

1. Run `pwd` and note where you start.
2. `cd` into your home directory with the shortcut, then list everything including hidden files.
3. Create a directory called `sandbox`, `cd` into it, and confirm with `pwd`.
4. Go back up one level, then use the shortcut to jump straight back into `sandbox`.
5. Return home and remove the empty `sandbox` directory.

If every step printed what you expected, you can now navigate a filesystem entirely by keyboard. That's the foundation for everything else.

## 02. Files and Text Tools

Lesson: [02-files-and-text-tools.md](02-files-and-text-tools.md)

Create a file with a few lines, then practice the pipeline pattern:

1. Run `echo "apple"`, then use `>>` three times to build a file `fruits.txt` containing `apple`, `banana`, `apple`.
2. `cat fruits.txt` to confirm the contents.
3. Count how many lines mention `apple` using `grep` and `wc -l` connected by a pipe.
4. Build a frequency report: pipe `fruits.txt` through `sort`, then `uniq -c`, then `sort -rn`. Which fruit appears most?
5. Use a wildcard to `grep` for `apple` across every `.txt` file in the directory at once.

## 03. Bash Scripting Basics

Lesson: [03-bash-scripting.md](03-bash-scripting.md)

Write a script called `count.sh` that:

1. Starts with the correct shebang.
2. Takes a directory name as its first argument (`$1`).
3. Prints an error and stops if no argument was given.
4. Prints an error if the argument isn't an existing directory (`[ -d ... ]`).
5. Loops over every file in that directory and prints the filename plus its line count.
6. At the end, prints how many files it processed.

Make it executable and run it against a folder with a few files. Then run it with no argument to confirm your error message fires.

## 04. Git Fundamentals

Lesson: [04-git-fundamentals.md](04-git-fundamentals.md)

Build a repo from nothing:

1. Create a new folder, `cd` into it, and run `git init`.
2. Create a `README.md` with a title, check `git status`, then stage and commit it with a clear message.
3. Add a second line to the README, run `git diff` to see the change, then commit it separately.
4. Create a `.gitignore` that ignores `*.log`, then create a file `debug.log` and confirm `git status` does *not* show it.
5. Run `git log --oneline` and read your project's history back. You built that timeline yourself.

## 04b. Undoing Changes and GitHub Authentication

Lesson: [04b-undoing-changes-and-github-auth.md](04b-undoing-changes-and-github-auth.md)

Practice undoing in a throwaway repo so mistakes cost nothing:

1. In a test repo, edit a tracked file, then run `git restore <file>` and confirm the edit is gone.
2. Edit the file again, `git add` it, then `git restore --staged <file>` — check `git status` shows it unstaged but still modified.
3. Make a change, run `git stash`, confirm the working directory is clean, then `git stash pop` to bring it back.
4. Commit something, run `git reset --soft HEAD~1`, and observe the change sitting back in staging (nothing lost).
5. Run `git reflog` and read the trail of everywhere HEAD has been — that's your safety net.
6. Set up authentication for real: run `gh auth login`, or generate an `ed25519` key and add it to GitHub, then `git push` and watch it succeed without a password prompt.

## 05. Branching and Merging

Lesson: [05-branching-and-merging.md](05-branching-and-merging.md)

Create a conflict on purpose and resolve it:

1. In a repo, commit a file `notes.txt` containing the single line `original`.
2. Create a branch `edit-a`, change the line to `version A`, and commit.
3. Switch back to `main`, change the same line to `version B`, and commit.
4. Merge `edit-a` into `main`. When the conflict appears, open the file and read the markers.
5. Edit it to a final version of your choosing, remove all markers, then `git add` and `git commit` to finish. Confirm with `git log --oneline` that the merge landed.

## 05b. Rebase and Working on Remote Machines

Lesson: [05b-rebase-and-remote-work.md](05b-rebase-and-remote-work.md)

Practice the remote-work reflexes locally (no server needed for the tmux part):

1. Run `echo $PATH` and read the list of directories out loud — that's your command search order.
2. Set a variable: `export GREETING=hello`, then `echo $GREETING`. Open a new terminal and run `echo $GREETING` again — notice it's empty, because `export` didn't persist.
3. Start a tmux session with `tmux new -s practice`, run a slow command like `sleep 300`, then detach with `Ctrl-b` `d`. Run `tmux ls` to see it still alive, then `tmux attach -t practice` to reattach.
4. In a scratch repo, make two commits on a branch, then run `git rebase -i HEAD~2` and squash them into one. Confirm with `git log --oneline` that two commits became one — all while the work is still local and unpushed.

## 06. GitHub and Pull Requests

Lesson: [06-github-and-pull-requests.md](06-github-and-pull-requests.md)

If you have a GitHub account, run the full loop on a practice repo:

1. Create an empty repo on GitHub, then `clone` it to your machine.
2. On `main`, create a `README.md`, commit it, and `git push -u origin main`.
3. Create a branch `add-feature`, add a small file, commit, and push the branch with `-u`.
4. Open a pull request on GitHub from `add-feature` into `main`; write a title and a short description of the change.
5. Merge the PR on GitHub, then locally switch to `main`, `git pull`, and delete the merged branch. Confirm the new file is now on `main`.
