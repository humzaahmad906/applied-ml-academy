# 1.15 Branches, Merges and Rebase

In lesson 1.14 your history was one straight line of commits. That works until you have two jobs at once. This lesson shows how git keeps two lines of work apart and how it joins them again. Most of it rests on one small rule about three versions of the same thing, and you can read that rule in ten lines of Python.

By the end you will be able to:

- say what a branch is on your disk
- predict whether a merge will be a fast-forward, a merge commit or a conflict
- solve a conflict by finding out what each side wanted
- choose between merge and rebase, and say when a rebase does harm
- explain why a merge with no conflict can still give a broken program

**You need:** [lesson 1.13](13-the-shell.md) (the shell) and [lesson 1.14](14-what-a-commit-stores.md) (commits, the index, `HEAD`). **Time:** about 2 hours with the lab.

## 1. The problem

You are changing the Spendlog report. You want straight columns and a line with the total. The columns are done, the total is not, and the program is in pieces.

Then someone finds a mistake in the version that people use. The report prints `4500` for food where it should print `45.00`. That needs a fix today.

Without branches, you have three bad choices:

- **Finish first.** The mistake stays in use until your work is ready.
- **Fix it now, in the same files.** The fix goes out together with half a feature.
- **Copy the whole folder**, fix the copy, and later move the changes over by hand. This is `report_final_v2_REALLY.py` again, and now you must remember which lines you changed in which copy.

You want to go back to the last good version, fix it there, and return to your unfinished work. Then the computer should combine the two changes. A branch gives you the first part, and a merge the second.

## 2. A branch is one small file

A commit stores a snapshot and the name of its parent, the commit before it. So if you know the newest commit, you can walk back through all the others.

**A branch is a name for one commit.** In a normal small repository it is a text file that holds that commit's name, 40 characters long, and nothing else. No files are copied when you create one.

```bash
git branch layout
cat .git/refs/heads/main
cat .git/refs/heads/layout
```

The two `cat` commands show the same 40 characters, because both names point at the same commit. (Git can also store these names in other ways. If a file is missing, `git rev-parse layout` gives the same answer.)

How does git know which branch you are on? There is one more file:

```bash
cat .git/HEAD
```

It holds the text `ref: refs/heads/main`. **`HEAD` is the name of the branch you are on.** When you commit, git does this:

1. It makes the new commit. Its parent is the commit that `HEAD` leads to.
2. It writes the new commit's name into the branch file that `HEAD` names.

The other branch files are not touched, so the other branches stay where they were.

### Moving between branches

```bash
git switch layout          # go to a branch that exists
git switch -c layout       # create it here, then go to it
git branch                 # list the branches; a star marks yours
```

`git switch` does two things. It writes the new branch name into `HEAD`, and it makes the index and your files match that branch's commit. A file that exists only on the other branch disappears from your folder. It is not lost. It is stored in a commit, and it comes back when you switch back.

What about edits that you have not committed? Git carries them along if the file is the same on both branches. If switching would overwrite your edits, git refuses and names the files. Commit them first, or put them aside with `git stash` ([lesson 1.16](16-undo-in-git.md)).

Older guides use `git checkout`, which also restores files. `git switch` does only one job.

### The urgent fix

Now the problem from section 1 is easy:

```bash
git switch layout          # the unfinished work is here
git add report.py
git commit -m "Line up the columns"
git switch main            # the last good version is back in the folder
```

Fix the mistake on `main`, commit it, and go back to `layout`. A branch may hold half-finished commits. `main` should always hold a program that works. That agreement, more than the command, is why teams use branches.

## 3. Joining two lines: the easy case

Merging always happens **into the branch you are on**. To bring `layout` into `main`, go to `main` first:

```bash
git switch main
git merge layout
```

Suppose nobody committed to `main` since you left it. Then `main` is an ancestor of `layout`: walk back from `layout` and you reach it. There is nothing to combine. Git writes the name of the newest `layout` commit into the `main` file and updates your folder. This is a **fast-forward**. No new commit is made.

Now suppose `main` did move. Use letters for the commits:

- `main` has A, then B, then C (the urgent fix).
- `layout` left `main` at B, and has D (columns) and E (total).

Neither branch contains the other. The result needs C **and** D and E, so git has to make a new snapshot from two old ones.

## 4. The rule with three versions

Compare only the two newest versions of a line. Yours says 10, theirs says 20. Which one is right?

You cannot know. Perhaps they changed 10 to 20. Perhaps you changed 20 to 10.

So git looks at a third version: the newest commit that both branches have in their past. It is called the **merge base**. Here it is B, and `git merge-base main layout` finds it. Now each side can be compared with the starting point. This is called a **three-way merge**.

Take a limit stored in a file:

| Base | Ours | Theirs | Result | Why |
|---|---|---|---|---|
| 10 | 10 | 20 | 20 | only they changed it |
| 10 | 15 | 10 | 15 | only we changed it |
| 10 | 15 | 15 | 15 | both made the same change |
| 10 | 15 | 20 | conflict | both changed it, in different ways |

"Ours" is the branch you are on. "Theirs" is the branch you are merging in. The rule in one sentence: **if one side did not change it, take the other side.**

### The rule in Python (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

```python
class Conflict(Exception):
    """Both sides changed the same thing in different ways."""


def merge_value(base, ours, theirs):
    if ours == theirs:
        return ours
    if ours == base:
        return theirs
    if theirs == base:
        return ours
    raise Conflict
```

If none of the three tests succeeds, all three versions are different. The function does not guess. It raises.

A commit is a set of files, so apply the rule to each file name. A file that does not exist on one side counts as `None`:

```python
def merge_files(base, ours, theirs):
    """Each argument is a dict from file name to content. A missing name is None."""
    merged, conflicts = {}, []
    for name in sorted(base.keys() | ours.keys() | theirs.keys()):
        try:
            content = merge_value(base.get(name), ours.get(name), theirs.get(name))
        except Conflict:
            conflicts.append(name)
            continue
        if content is not None:
            merged[name] = content
    return merged, conflicts
```

Follow four files by hand, with short made-up contents:

| File | Base | Ours | Theirs | What the function does |
|---|---|---|---|---|
| `a.py` | 1 | 2 | 1 | keeps 2 |
| `b.py` | 1 | 1 | missing | only they changed it, by deleting it, so it stays deleted |
| `c.py` | 1 | 2 | 3 | conflict |
| `d.py` | missing | missing | 1 | only they changed it, by adding it, so it is added |

Deleting and adding needed no extra code.

### From whole files to lines

A commit is a set of files, so the rule is used for each file. A file that one side added or deleted counts as changed by that side. Real git adds one more level. If both sides changed the same file, it splits the file into regions of lines and applies the same rule to each region. So you may change line 3 while a colleague changes line 80, and there is no conflict. Changes to lines that touch each other are treated as one region, and those do conflict.

When all regions are decided, git writes the result as a **merge commit**. It differs from other commits in one way: it has two parents, C and E.

## 5. When git asks you

If a region cannot be decided, git stops. No commit is made. It puts both versions into your file, between markers:

```text
def show(name, cents):
<<<<<<< HEAD
    print(f"{name} {cents // 100}.{cents % 100:02d}")
=======
    print(f"{name:<10}{cents:>8}")
>>>>>>> layout
```

Above the `=======` is our version, from the branch in `HEAD`. Below it is theirs. Everything outside the markers is already merged.

The markers are plain text in your file, so Python reports a syntax error until you remove them.

**The common mistake is to choose one half.** Keep the top, and the columns are gone. Keep the bottom, and the urgent mistake is back in the report. The right line often appears in neither version. Ask two questions:

1. What did our side want? Show cents as an amount with two decimals.
2. What did their side want? Put the name in 10 places and the amount in 8, to the right.

A line that does both:

```python
def show(name, cents):
    amount = f"{cents // 100}.{cents % 100:02d}"
    print(f"{name:<10}{amount:>8}")
```

You often cannot see the wish in the code alone. Git can show you more:

```bash
git diff                             # the open conflicts
git log --oneline --merge            # the commits on both sides that touched them
git show :1:report.py                # the file in the merge base
git show :2:report.py                # ours
git show :3:report.py                # theirs
```

During a conflict, the index holds three versions of the file: the three columns of our table. If you would like to see the base between the markers too, set `git config merge.conflictStyle diff3` in that repository.

When the file is right, **run the program**. Then:

```bash
git add report.py          # tells git: this one is solved
git commit                 # makes the merge commit
```

`git add` does not check your work. It accepts a file with the markers still inside. To search for leftovers, run `git diff --check` before `git add`.

You can also leave. `git merge --abort` puts your branch and files back as they were before the merge. Commit everything before you start a merge, so that nothing else is mixed in.

## 6. Rebase: copy the work to a new place

There is a second way to join the lines:

```bash
git switch layout
git rebase main
```

A **rebase** takes the commits that are only on your branch, here D and E, and makes them again on top of the other branch:

1. Find the commits on `layout` that are not on `main`: D, then E.
2. Start from C, the newest commit on `main`.
3. Work out what D changed compared with its parent, make that change here, and commit. Call the result D'.
4. Do the same with E. The result is E'.
5. Point the name `layout` at E'.

![The same work after a merge and after a rebase](../images/merge-and-rebase.svg)

**Why are D' and E' new commits?** In lesson 1.14 you saw that a commit's name is calculated from its content, and the content includes the parent's name. D had the parent B. D' has the parent C. A different parent gives a different name, even if the change and the message are the same.

Count the commits you can reach in each picture:

- After the merge, from `main`: A, B, C, D, E and M. That is 6.
- After the rebase, from `layout`: A, B, C, D' and E'. That is 5, with no merge commit.

After the rebase, `main` still points at C. Switch to it and run `git merge layout`, and you get a fast-forward.

### Conflicts in a rebase

A rebase applies commits one at a time, so it can stop more than once. Edit the file, run it, then:

```bash
git add report.py
git rebase --continue      # or: git rebase --abort
```

One detail confuses nearly everyone. In a rebase, the top half of the markers (`HEAD`) is **the other branch**, and the bottom half is **your own commit**. Git is standing on C and bringing your commits in one by one, so your work is the part that comes in.

### Which one?

| | Merge | Rebase |
|---|---|---|
| Old commits | stay as they are | replaced by copies |
| History | shows that two lines existed | one straight line |
| Conflicts | solved once, for the final result | may come once per commit |
| Safe if others have the commits | yes | no |

A good working rule: rebase your own private branch to bring it up to date, and merge when the work goes into a shared branch. If you are unsure, merge.

### Tidy your own commits first (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Private branches collect commits such as "fix typo" and "really fix it". An **interactive rebase** lets you edit that list before anyone reads it:

```bash
git rebase -i main
```

Git opens your editor with one line per commit, the **oldest first**. (`git log` shows the newest first, so the order looks reversed.) To choose the editor, run this once before, here for VS Code: `git config --global core.editor "code --wait"`. Say you see this:

```text
pick 657a15b Add the total line
pick c0a7b04 Add a limit
pick 902bdce Fix typo in total
```

The third commit belongs to the first. Move its line up and change the word in front:

```text
pick 657a15b Add the total line
fixup 902bdce Fix typo in total
pick c0a7b04 Add a limit
```

Save and close. Git makes the commits again in this order, and two remain. The words you need most:

| Word | What happens to the commit |
|---|---|
| `pick` | it is kept |
| `reword` | it is kept, and git asks for a new message |
| `squash` | it is joined to the line above, and you edit both messages |
| `fixup` | the same, but its own message is thrown away |
| `drop` | it is left out |

Deleting a line also drops the commit, without a warning. If you moved commits that touch the same lines, you can get a conflict, as in any rebase. `git rebase --abort` leaves everything as it was.

When it is done, run `git diff ORIG_HEAD`. That is git's name for the place where your branch was before. If `main` had no new commits and you only moved and joined yours, the difference must be empty: you changed the story, not the files.

### Never rebase what others have

Suppose you gave D and E to Ben, and Ben added F on top. Ben's line is A, B, D, E, F. Now you rebase and share D' and E'.

To git, D and D' are two unrelated commits. When Ben merges your new version, the history holds D, E, D' and E': every change twice, with the same messages. If Ben wants a clean line, F must be moved by hand onto E'.

So rebase only commits that nobody else has built on. [Lesson 1.17](17-github-and-pull-requests.md) shows how to be careful when you have already pushed your own branch.

## 7. The lab: solve a conflict, then test it

[`code/make_conflict.sh`](../code/make_conflict.sh) builds a small practice repository with exactly the history of this lesson: A, B, C on `main` and D, E on `layout`. It refuses to use a folder that exists, or one inside another repository.

> Run it yourself: `bash code/make_conflict.sh conflict ~/git-practice/conflict`

**Before you merge,** go to the new folder and draw the history on paper. Then check your drawing with `git log --oneline --graph --all`. Run `uv run report.py` on each branch and write down what each version does well and what it lacks.

**Predict.** Which commits touch the same line? Will the total line from commit E conflict too? Use the three-version rule for each region.

**Merge.** On `main`, run `git merge layout`. Read `git status`, then the file. Solve it, run the program, and only then `git add` and `git commit`.

**How to judge the result.** The merge is right if all three wishes are in it. Check them one at a time:

- food appears as an amount with two decimals (the fix)
- the amounts end in the same column (the layout)
- there is a last line with the total, and it agrees with the hand sum 45.00 + 6.00 + 64.00 + 15.00 = 130.00

If the amounts have decimals but the columns are ragged, you kept our half. If the columns are straight but the amounts are whole cents, you kept their half. If Python reports a syntax error, look for a marker.

**Now do it with a rebase.** Build a second folder. Write down the names that its graph shows, switch to `layout`, and run `git rebase main`. Look at which half is on top this time. At the end, look at the graph again. A, B and C keep their names, and D and E have new ones. If D and E kept theirs, the rebase did not happen: read `git status`.

## 8. Where it breaks: a clean merge can be wrong

Git compares lines of text. It does not know what a function is.

Say the base has a function `total`. On `main`, you rename it to `total_cents` and change every place that calls it. On the branch `largest`, a colleague adds a new file that imports `total`.

Use the rule. You changed `sums.py` and `report.py`; they did not touch them. They added `largest.py`; you did not touch it. There is no conflict, and git makes the merge commit. The new file now asks for a name that no longer exists.

Both branches worked. The merge does not.

> Run it yourself: `bash code/make_conflict.sh silent ~/git-practice/silent`

Run the program on each branch first: `report.py` on `main`, `largest.py` on `largest`. Merge `largest` into `main`, then run **both** files.

A worse kind gives a wrong number and no error. Imagine that one side changes a function to return whole units where it returned cents, and the other side adds a new call that still expects cents.

So "no conflicts" means only that no two people edited the same lines. The defence is to **test the merged result**, not only each branch. Lessons [1.19](19-tests.md) and [1.22](../intermediate/22-automatic-checks.md) make that automatic.

**Other things that go wrong**

- **Long-lived branches.** The longer two lines stay apart, the more regions both sides have changed. Merge small pieces often.
- **Reformatting a whole file on a branch.** Every line counts as changed, so it conflicts with every other edit to that file. Put formatting in its own commit, at a quiet moment.
- **Deleting a branch too early.** `git branch -d layout` removes only the name, and it refuses if the commits are not merged. `-D` skips that check. The commits then have no name, and you need lesson 1.16 to find them.

## Exercises

**1. Predict.** Use the three-version rule. Give the result or say "conflict". (a) base 7, ours 7, theirs 7. (b) base 7, ours 9, theirs 7. (c) base 7, ours 9, theirs missing. (d) base missing, ours 4, theirs 4.

<details>
<summary>Answer</summary>

(a) 7. Nobody changed it. (b) 9. Only we changed it. (c) Conflict: we changed it and they deleted it. (d) 4. Both added the same thing. If you read the optional part, check them with `merge_value`, using `None` for "missing".
</details>

**2. Change the program (optional).** Extend `merge_files` so that it also returns, for each conflict, the three versions. Someone who solves the conflict needs them.

<details>
<summary>Answer</summary>

Make `conflicts` a dict and store the versions under the file name:

```python
def merge_files(base, ours, theirs):
    merged, conflicts = {}, {}
    for name in sorted(base.keys() | ours.keys() | theirs.keys()):
        versions = (base.get(name), ours.get(name), theirs.get(name))
        try:
            content = merge_value(*versions)
        except Conflict:
            conflicts[name] = versions
            continue
        if content is not None:
            merged[name] = content
    return merged, conflicts
```

This is what git's index holds during a conflict: versions 1, 2 and 3 of the file.
</details>

**3. Repair a broken one (optional).** A colleague wrote this version. Find an input for which it silently loses work, and say which case it forgets.

```python
def merge_value(base, ours, theirs):
    if ours != base:
        return ours
    return theirs
```

<details>
<summary>Answer</summary>

Base 10, ours 15, theirs 20 returns 15. Their change to 20 disappears, with no message. The function forgets the case where both sides changed the value in different ways. For the other three rows of the table it gives the right answer, so a few quick tests would not show the fault.
</details>

**4. Solve one with a different wish.** Base: `LIMIT = 4000`. On `main` someone wrote `LIMIT = 5000`, with the message "Raise the limit: new prices". On the branch, the line became `LIMIT_CENTS = 4000`, with the message "Say the unit in the name". Write the merged line. What else must you check?

<details>
<summary>Answer</summary>

`LIMIT_CENTS = 5000`. One side changed the value and the other changed the name, and both wishes fit in one line. Then search the whole project for the old name, for example with `grep -rn "LIMIT\b" .`. Code that was added on `main` may still use `LIMIT`, and git reports no conflict for it. That is the clean but wrong merge of section 8.
</details>

**5. Explain.** You have a private branch with 12 small commits. `main` has moved, and the same function was edited on both sides. A colleague says: "Always rebase, it is cleaner." Give one reason for and one against in this case, and choose.

<details>
<summary>Answer</summary>

For: nobody else has the commits, so copying them harms no one, and the result is one straight line. Against: if several of the 12 commits touch that function, the rebase may stop at each of them, and you solve almost the same conflict again and again. A merge asks once. A fair choice is to merge, or first to combine the 12 commits into a few good ones and then rebase. "Always" is wrong in both directions.
</details>

## Check yourself

<details>
<summary>Why does git need the merge base? Why not compare the two branches directly?</summary>

Two versions show that something differs, but not which side changed it. The base tells who changed what.
</details>

<details>
<summary>You are in a rebase and see a conflict. Which half is your own work?</summary>

The bottom half. Git stands on the other branch and brings your commits in one at a time.
</details>

<details>
<summary>The merge had no conflicts. Can you share the result?</summary>

Not yet. Run the program and its tests on the merged version. Git checked lines of text, not meaning.
</details>

<details>
<summary>Why does a rebase give commits new names?</summary>

A commit's name is calculated from its content, and that includes its parent. A new parent means a new name.
</details>

## Summary

- A branch is a name for one commit. `HEAD` names the branch you are on, and a new commit moves that branch.
- If your branch is an ancestor of the other, a merge moves the name forward. Otherwise git compares both sides with the merge base.
- If only one side changed a region, take that side. If both changed it differently, a person must decide, after asking what each side wanted.
- A rebase makes copies of your commits in a new place. Do it only with commits that nobody else has built on.
- A clean merge can still be a broken program. Run it before you share it.

**Next: [1.16 Undo in Git](16-undo-in-git.md).** You have moved branch names forward. Next you move them backwards, learn which commands can destroy work, and find commits that seem to be lost.

## Further reading

Links opened on 23 December 2026.

- Chacon and Straub, *Pro Git*: [Basic Branching and Merging](https://git-scm.com/book/en/v2/Git-Branching-Basic-Branching-and-Merging) and [Rebasing](https://git-scm.com/book/en/v2/Git-Branching-Rebasing). Free online.
- [`git merge`](https://git-scm.com/docs/git-merge) and git's own [guide to conflicts](https://git-scm.com/docs/gitmergeconflicts).
- [`git rebase`](https://git-scm.com/docs/git-rebase). See the interactive mode for combining small private commits.
