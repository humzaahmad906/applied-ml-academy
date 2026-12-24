# 1.16 Undo in Git

Git has many commands that undo something, and they look alike. Some are harmless. A few destroy work without asking. This lesson gives you two questions, and the answers lead you to the right command. Then you repair six accidents made by a script.

By the end you will be able to:

- find out where a piece of work is stored before you touch anything
- say what `git reset` does to the branch, the index and your files, in each of its three forms
- undo a commit that other people already have
- find commits that no branch points at
- say when work is gone for good

**You need:** [lesson 1.14](14-what-a-commit-stores.md) (commits and the index) and [lesson 1.15](15-branches-and-merges.md) (branches and the merge rule). **Time:** about 2 hours with the lab.

## 1. The problem

"I lost my work."

It is the most common cry for help about git, and it can mean very different things:

- You edited a file for two hours, then ran a command that put the old version back.
- You committed, then ran a command, and the commit is no longer in `git log`.

They feel the same but are opposites. In the second case, the work is almost certainly on your disk. In the first, git never had a copy.

The usual reaction is to try commands from the web, one after another. Each one changes the state again, and one of them may destroy what was still intact.

So the first rule is: **stop, and look.** These commands change nothing in your work:

```bash
git status
git log --oneline --graph --all
git diff                   # files against index
git diff --staged          # index against the last commit
```

## 2. Two questions

### Question 1: where is the work now?

Your work can be in four places. Each is safer than the one before:

| Place | How it got there | Can git find it again? |
|---|---|---|
| Only in your files | you saved the file | no |
| In the index | `git add` | often, with some effort |
| In a commit on your computer | `git commit` | yes, for weeks at least |
| In a commit that you pushed | `git push` | yes, and it is on another computer too |

**Once something is committed, it is hard to lose.** So the best undo command is the commit you made ten minutes ago.

### Question 2: does anybody else have it?

A commit cannot be changed, because its name is calculated from its content. Commands that seem to change a commit make a new one and move the branch name.

If others have the old commit, they keep it while you have a new one, and the two histories disagree. You saw this with rebase in lesson 1.15. So:

- **Not pushed:** you may replace commits, with `--amend`, `reset` or `rebase`.
- **Pushed to a shared branch:** you may only add. Use `git revert`.

### The decision table

| What happened | Pushed? | Command | What is lost |
|---|---|---|---|
| I do not want these edits to a file | no | `git restore FILE` | the edits, for good |
| I staged a file too early | no | `git restore --staged FILE` | nothing in your files |
| The last commit has a wrong message or lacks a file | no | `git commit --amend` | nothing; the old commit stays in the reflog |
| I want to divide or redo the last commits | no | `git reset --soft` or `git reset` | nothing in your files |
| I want the last commits and all edits gone | no | `git reset --hard` | uncommitted edits, for good |
| A shared commit is wrong | yes | `git revert COMMIT` | nothing |
| I must do something else for a moment | no | `git stash -u` | nothing |
| I do not want these new, untracked files | no | `git clean` | the files, for good |
| A merge or rebase is stuck | no | `git merge --abort`, `git rebase --abort` | the conflicts you already solved |
| A commit has disappeared | no | `git reflog`, then `git branch NAME COMMIT` | nothing |

Three rows say "for good". All three remove work that was never committed.

## 3. Files and index: `git restore`

`git restore` copies a file from one place to another.

```bash
git restore report.py                  # index -> your file
git restore --staged report.py         # last commit -> index
git restore --source=HEAD~2 report.py  # an older commit -> your file
```

The first line hides a detail that many guides get wrong. Without other options, the file comes **from the index**, not from the last commit. If you have staged nothing, the index holds the same content as the last commit, and you see no difference. But if you staged a good version and then spoiled the file, plain `git restore` gives you the good staged version back.

It overwrites your file without asking. Run `git diff report.py` first, and read what you are about to lose.

The second line changes the index and leaves your file alone.

The third line brings back an old version of one file. `HEAD~2` means "two commits before the current one".

### New files: `git clean`

`git restore` works on files that git knows. Untracked files, which you never added, need another command:

```bash
git clean -n               # list what would be deleted, delete nothing
git clean -f               # delete those files
```

Always run the first line before the second. The files do not go to a waste bin. By default, folders and ignored files stay. `-d` includes folders and `-x` includes ignored files, so `-x` can delete your `.env` file with its settings.

## 4. The last commit: `--amend`

You committed, and then you see a typing mistake in the message, or a file that you forgot.

```bash
git add decisions.txt
git commit --amend -m "Add a limit for fun"
```

The name says "amend", but the commit is not repaired. Git makes a **new** commit from the index, with the same parent as the old one, and points the branch at it. The old commit still exists, and no branch leads to it.

That explains the rule from question 2. If you had pushed the old commit, others would still have it.

## 5. Moving the branch: three kinds of reset

`git reset COMMIT` moves the name of your branch to another commit. The three kinds differ in what else they change.

**Work it out by hand.** A repository has one file, `limit.txt`, and three commits. In A the file says 10, in B it says 20, in C it says 30. You are on C. You have also edited the file to say 35, and you did not stage that.

Before the reset, the branch points at C, the index holds 30, and the file holds 35. Now reset to B:

| | Branch | Index | File | What `git status` tells you |
|---|---|---|---|---|
| before | C (30) | 30 | 35 | one unstaged change |
| `git reset --soft B` | B (20) | 30 | 35 | one staged change (20 to 30) and one unstaged (30 to 35) |
| `git reset --mixed B` | B (20) | 20 | 35 | one unstaged change (20 to 35) |
| `git reset --hard B` | B (20) | 20 | 20 | nothing to commit |

![How far each kind of reset reaches](../images/reset-reach.svg)

Read the table as a ladder. `--soft` moves the branch. `--mixed` also makes the index match. `--hard` also makes your files match. `--mixed` is what you get when you give no option.

Now ask what became of 30 and 35 after `--hard`:

- **30** was committed in C. The branch no longer leads to C, but C is on your disk. You can get it back.
- **35** was only in your file. Nothing has a copy. It is gone.

**When to use which**

- `--soft`: the content was right, but you want one commit where you made three. Go back three with `git reset --soft HEAD~3`, then commit.
- `--mixed`: you want to choose again what goes into each commit.
- `--hard`: you want everything to look exactly like that commit. Run `git status` first. If it lists any change you want to keep, commit it or stash it.

There is a more careful form of the last one. `git reset --keep B` also moves the branch and your files, but it stops with an error if that would overwrite an uncommitted edit. In our example it refuses, and 35 survives.

## 6. Undoing what others already have: `git revert`

A wrong commit is on the shared `main`, and there is a good commit after it. You must not take the wrong one out of the history. You add a new commit that does the opposite:

```bash
git log --oneline          # find the name of the wrong commit
git revert COMMIT
```

How does git work out "the opposite", when other changes came later? With the merge rule from lesson 1.15, used backwards. The base is the wrong commit. "Ours" is what we have now. "Theirs" is the state **before** the wrong commit.

Say the limit was 40, the wrong commit set it to 4, and a later commit changed another file. For the limit:

- base (the wrong commit): 4
- ours (now): 4
- theirs (before the wrong commit): 40

We did not change it since, so git takes the other side: 40. The later commit is kept, because for its file only "ours" differs from the base.

Suppose instead that someone changed the limit from 4 to 50 in the meantime. Then the base is 4, ours is 50 and theirs is 40. Both sides differ, so `git revert` stops with a conflict. That is correct. Git cannot know whether the 50 was chosen in reaction to the mistake. Solve it as in lesson 1.15, then run `git revert --continue`, or leave with `git revert --abort`.

The wrong commit stays visible in the history, and so does the repair. Later, someone can see what happened and when.

## 7. Putting work aside: `git stash`

You have unfinished edits and must look at another branch.

```bash
git stash push -u -m "columns, half done"
git stash list
git stash pop
```

A stash is stored as a commit outside your branches. `pop` puts the edits back and then removes the stash. If putting them back causes a conflict, git keeps the stash, so you do not lose it.

**The `-u` matters.** Plain `git stash` takes only files that git already tracks. A new file that you never added stays in your folder. If you believe it is safe in the stash and delete it, it is gone.

A stash is easy to forget, because it is on no branch. For anything longer than an hour, a commit on a branch with the message "Unfinished: columns" is better.

## 8. The safety net: the reflog

Each time `HEAD` moves, git writes one line into a local diary: the commit it now points at, and the command that moved it. This is the **reflog**.

```bash
git reflog
```

The newest line is on top. `HEAD@{0}` is where you are now, and `HEAD@{1}` is where you were one move ago. After an unlucky `reset --hard`, the line below the reset is the place you want to go back to.

Do not jump there at once. First give the lost commit a name:

```bash
git branch rescue 'HEAD@{1}'
git log --oneline rescue
```

The quotes stop some shells from reading the braces. Creating a branch changes no file, so it cannot make things worse. Look at `rescue`. If it holds what you missed, merge it.

**The limits of the net**

- It knows only commits. An edit that you never committed has no line in it.
- It is local. A new clone starts with an empty diary, and the server does not send you one.
- It does not last forever. By default, lines are removed after 90 days, but only after **30 days** if the commit cannot be reached from the present tip of the branch. A commit that you dropped with `reset` is of the second kind ([git gc](https://git-scm.com/docs/git-gc), checked on 23 December 2026). Once no line and no branch leads to a commit, git may delete it.

One more place to look: `git add` already stores the content of a file. If you staged a version and then lost it, `git fsck --lost-found` can write such pieces into `.git/lost-found/other`. They have no file names, so you must open them to see what they are.

## 9. The lab: six accidents

[`code/make_mess.sh`](../code/make_mess.sh) builds a small repository and causes one accident in it.

> Run it yourself: `bash code/make_mess.sh 1 ~/git-practice/mess1`, then the same with 2 to 6 and a new folder each time.

Work in the same order each time:

1. **Diagnose.** Use only the commands from section 1, plus `git reflog`. Where is the work? Was it pushed?
2. **Make a safety net.** `git branch safe` names the present commit. If there are uncommitted edits, copy the folder too, because a branch does not protect them.
3. **Repair.**
4. **Check** with the test in the table, then delete the branch `safe` with `git branch -D safe`.

| | The accident | It is repaired when |
|---|---|---|
| 1 | A good limit was staged, then the file was emptied | the file says `food 45.00`, and the change is still staged |
| 2 | The last commit has a wrong message and lacks a file | the newest commit holds both files, and there are 3 commits on `main` |
| 3 | Two commits are on `main` but belong on `more-limits` | `main` has 2 commits, and `more-limits` has 4 |
| 4 | `reset --hard` removed two commits | `limits.txt` has four lines again |
| 5 | A wrong limit was pushed, with a good commit after it | the limit is 40.00, the good commit is still there, and an ordinary `git push` is accepted |
| 6 | A merge stopped in the middle | `git status` reports nothing to do, and the branch `higher` still exists |

If a check fails, do not add more commands on top. Go back to your safety net, or build the accident again in a new folder.

<details>
<summary>Full answers</summary>

**1.** `git status` lists `limits.txt` twice, as staged and as changed. `git diff --staged` shows the good limit, so it is in the index. `git restore limits.txt` copies it back into the file. Going back to `HEAD` would have been wrong: that version has the old limit.

**2.** Not pushed, so you may replace it: `git add decisions.txt`, then `git commit --amend -m "Add a limit for fun"`. If you made the branch `safe`, `git log --graph --all` shows the old commit beside the new one.

**3.** A branch is only a name, so nothing needs to be copied. `git branch more-limits` names the newest commit. Check that `git status` shows no edits. Then `git reset --hard HEAD~2` moves `main` back. The order matters: name first, move second.

**4.** `git reflog` shows the reset on top and "Add a limit for home" below it. Run `git branch rescue 'HEAD@{1}'` and look at `rescue`. If you created nothing else since, `git merge --ff-only rescue` moves `main` forward to it. `--ff-only` refuses to do anything except move the name forward.

**5.** It was pushed, so only add. `git log --oneline` shows that the wrong commit is the second from the top. `git revert HEAD~1`, accept the message, then `git push`. With `reset` instead, the next push would be refused, because the server has commits that you no longer have. The next lesson explains why.

**6.** `git status` names the unfinished merge, and `git merge --abort` ends it. Both limits are still in their commits.
</details>

## 10. Where it breaks

**`reset --hard` with edits in your files.** The most expensive mistake in this lesson. Make `git status` a reflex before any command with `--hard`.

**Giving up too early.** Many editors keep a local history of saved files. If uncommitted work is gone, look there.

**A secret in a commit.** You committed a password or an API key and pushed it. Neither `reset` nor `revert` helps. After a revert, the key is still in the old commit. After a reset and a forced push, it may still be in other people's clones and in copies on the server. Treat the key as known to strangers. **Cancel it first**, where it was created, and make a new one. GitHub's own guide says that after this you usually do not need to rewrite the history at all ([removing sensitive data](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository), checked on 23 December 2026). [Lesson 1.23](../intermediate/23-settings-secrets-logs.md) shows how to keep keys out of the code.

**Reverting a merge.** A merge commit has two parents, so git asks which one counts as "before". `git revert -m 1 COMMIT` takes the first, the branch you were on. Afterwards, merging the same branch again does not bring its changes back, because git sees those commits as already merged. You must revert the revert.

## Exercises

**1. Predict.** Same history as section 5: A 10, B 20, C 30. This time you edited the file to 35 **and** staged it. What do the branch, the index and the file hold after `--soft`, `--mixed` and `--hard` to B? Is 35 lost in the last case?

<details>
<summary>Answer</summary>

`--soft`: branch 20, index 35, file 35. `--mixed`: 20, 20, 35. `--hard`: 20, 20, 20. In the last case 35 is out of the index and the file, but `git add` had stored its content, so `git fsck --lost-found` can probably find it. Without the `git add` it would be gone.
</details>

**2. Choose the command.** (a) You staged `notes.txt` by mistake and want to keep the file. (b) Yesterday's commit on the shared `main` is wrong. (c) Your last three commits, not pushed, should be one. (d) A test program left 40 untracked files in the project folder.

<details>
<summary>Answer</summary>

(a) `git restore --staged notes.txt`. (b) `git revert` with that commit's name. (c) `git reset --soft HEAD~3`, then `git commit`. (d) `git clean -n`, read the list, then `git clean -f`. If the files come back with each test, add them to `.gitignore`.
</details>

**3. Repair these instructions.** A colleague's note for moving the newest commit from `main` to a new branch says:

```bash
git reset --hard HEAD~1
git switch -c feature
```

What goes wrong, and how do you repair both the note and the damage?

<details>
<summary>Answer</summary>

The reset moves `main` back first. The new branch then starts from the older commit, so `feature` does not contain the work. Right order: `git branch feature`, check `git status` for uncommitted edits, `git reset --hard HEAD~1`, `git switch feature`. To repair the damage, find the lost commit in `git reflog` and run `git reset --hard` with its name while you are on `feature`. That is safe only if there are no uncommitted edits.
</details>

**4. Work out a revert.** A commit changed a limit from 60 to 80. For each present value, use the merge rule to say what `git revert` does: (a) 80, (b) 60, (c) 90.

<details>
<summary>Answer</summary>

The base is 80 and "theirs" is 60. (a) Ours is 80, unchanged, so the result is 60. (b) Ours is 60, the same as theirs, so the result is 60. Someone already repaired it, and git makes no commit because nothing changes. (c) Ours is 90. All three differ: conflict.
</details>

**5. Write a check.** Write a small shell script `safe_reset.sh COMMIT` that refuses to do a hard reset if there are uncommitted changes, and otherwise makes a branch called `before-reset` first.

<details>
<summary>Answer</summary>

```bash
#!/usr/bin/env bash
set -euo pipefail
target="${1:?usage: safe_reset.sh COMMIT}"

if [[ -n "$(git status --porcelain)" ]]; then
    echo "You have uncommitted changes. Commit or stash them first." >&2
    exit 1
fi
git branch before-reset
git reset --hard "$target"
```

`git status --porcelain` gives a short list in a fixed format, and nothing at all when the folder is clean. If `before-reset` already exists, `git branch` fails and `set -e` stops the script before the reset. So the older safety net is never overwritten.
</details>

**6. Explain.** A colleague says: "Git never loses anything, so I do not need to be careful." Correct this in three sentences.

<details>
<summary>Answer</summary>

One good answer: Git keeps what you commit, and for some weeks it keeps even commits that no branch points at. It has no copy of edits that you never added or committed, and `restore`, `reset --hard` and `clean` remove those without asking. So commit often, and read `git status` before any of those three.
</details>

## Check yourself

<details>
<summary>Which two questions do you ask before you undo anything?</summary>

Where is the work now (files, index, commit, pushed)? Does anybody else have it?
</details>

<details>
<summary>Why is <code>git revert</code> right for a shared branch, and <code>git reset</code> wrong?</summary>

Revert adds a commit, so everyone's history stays valid. Reset takes commits off your branch while others still have them, so the histories disagree.
</details>

<details>
<summary>You ran <code>git reset --hard HEAD~1</code>. What can you get back?</summary>

The commit, through the reflog. Not the edits that were never committed or staged.
</details>

## Summary

- First look, then act. `git status`, `git log --all` and `git reflog` change nothing in your work.
- Ask where the work is, and whether others have it. The answers choose the command.
- `reset --soft` moves the branch, `--mixed` also the index, `--hard` also your files.
- On shared branches, only add: use `git revert`.
- Commits that seem lost are in the reflog for weeks. Edits that were never committed are not. Commit early.
- A secret that was pushed must be cancelled.

**Next: [1.17 GitHub, SSH Keys and Pull Requests](17-github-and-pull-requests.md).** So far your history lives on one computer. Next you send it to another one, find out why the first push is refused, and ask someone to review your change.

## Further reading

Links opened on 23 December 2026.

- Chacon and Straub, *Pro Git*: [Reset Demystified](https://git-scm.com/book/en/v2/Git-Tools-Reset-Demystified). The three areas, with many drawings.
- The manual pages for [`git restore`](https://git-scm.com/docs/git-restore), [`git reset`](https://git-scm.com/docs/git-reset), [`git revert`](https://git-scm.com/docs/git-revert) and [`git stash`](https://git-scm.com/docs/git-stash).
