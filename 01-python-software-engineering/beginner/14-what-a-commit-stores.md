# 1.14 What a Commit Stores

Git keeps the history of a project. Many people learn five git commands by heart and then get stuck the first time something looks odd. This lesson goes the other way: first what git writes on your disk, then the commands. There are only three kinds of object to know, and you can build them yourself in Python.

By the end you will be able to:

- say what a blob, a tree and a commit hold, and count how many a change creates
- work out the name git gives to a file, with 10 lines of Python
- predict what `git diff`, `git diff --staged` and `git commit` will use
- make small commits with messages that help the next reader
- keep files out of the history, and say why deleting a leaked password is not enough

**You need:** [lesson 1.13](13-the-shell.md) (the shell) and [Project 1](09-project-spendlog-script.md). **Time:** about 2 hours with the lab.

Check that you have git with `git --version`. If not, the [download page](https://git-scm.com/downloads) has steps for each system.

## 1. The problem

A folder looks like this:

```text
report.py
report_final.py
report_final_v2.py
report_final_v2_REALLY.py
```

Last Tuesday someone sent a table made with one of these. Which one? What is different between the last two, and why was it changed? Can any of them be deleted?

Copying files does keep old versions, but it loses everything else:

- **What belongs together.** `report_final.py` needed an older version of the data file, and nobody wrote that down.
- **Order and reason.** A file name has no room for "changed because the bank uses commas".
- **Trust.** Anyone can edit `report_final.py` tomorrow, and it will still be called final.

We want to save the **whole folder** at a moment that we choose, with a reason, a date and a link to the version before it. It should be impossible to change such a version without anyone noticing. And it should not cost a full copy each time.

## 2. Blobs: content with a name made from itself

Git solves "is this the same content?" with a **hash**: a function that turns any bytes into a short, fixed-length value. The same bytes always give the same value. If you change one letter, you get a completely different one. Git normally uses a hash called SHA-1, which gives 40 characters from `0-9` and `a-f`.

Git stores the content of a file as an object called a **blob**, and the name of the blob is the hash of its content. To be exact, git puts a small header in front first:

```text
blob <length in bytes><one zero byte><content>
```

**By hand.** A file holds the word `hello` and a line end. That is 5 letters plus 1 = 6 bytes. So git hashes these 13 bytes: `blob 6` (6 bytes), a zero byte (1), and the content (6). The name that comes out starts with `ce013625`.

You will not do SHA-1 on paper, but Python has it:

```python
def object_bytes(kind: str, content: bytes) -> bytes:
    return f"{kind} {len(content)}".encode() + b"\x00" + content


def object_name(kind: str, content: bytes) -> str:
    return hashlib.sha1(object_bytes(kind, content)).hexdigest()
```

Now you can check yourself against the real thing. `git hash-object` prints the name that git would give:

```bash
echo hello | git hash-object --stdin
uv run --directory code python -c 'from tiny_git import object_name; print(object_name("blob", b"hello\n"))'
```

> Run it yourself: both lines, in the course folder

The two lines should be equal in all 40 characters. If they differ, the content differs. The usual cause is the line end: `b"hello"` has 5 bytes, not 6.

This way of naming has two results:

- **Equal content is stored once.** Two files with the same bytes, or the same file in a hundred versions, are one blob.
- **A change cannot hide.** If a stored byte changes, the content no longer fits its name. Git can notice, because it can compute the name again.

Look at what is **not** in the blob: the file's name. That has to be somewhere else.

## 3. Trees and commits

A **tree** is one folder. It is a list, with one row for each thing in it: a mode, a name, and the name of a blob or of another tree.

A **commit** is a short text with these lines:

```text
tree <name of the top folder's tree>
parent <name of the commit before this one>
author <name, email, time>
committer <name, email, time>

<your message>
```

The first commit has no parent line. A merge has two of them (lesson 1.15, [Branches and merges](15-branches-and-merges.md)).

So **a commit is a snapshot**. It points to a tree, and the tree leads to the complete content of every file at that moment. It does not store "line 12 was changed". When git shows you a difference, it takes two snapshots and works the difference out at that moment.

### Is that not a waste of space?

Work out an example. A folder holds `README.md`, `spending.csv` and `spendlog.py`. You commit it. Git makes 3 blobs, 1 tree and 1 commit: 5 objects.

Now you change only `spendlog.py` and commit again.

| Object | New? | Why |
|---|---|---|
| blob of `README.md` | no | same content, same name |
| blob of `spending.csv` | no | same content, same name |
| blob of `spendlog.py` | **yes** | the content changed |
| tree | **yes** | one row now names another blob |
| commit | **yes** | another tree, parent, time and message |

That is 3 new objects, and two blobs are shared. After two commits there are 5 + 3 = 8 objects, not 10.

![Two commits that share two of their three blobs](../images/shared-blobs.svg)

The new blob is a complete second version of `spendlog.py`, even if one letter changed. Git compresses each object. Later it also collects objects into **pack files**, where similar versions are [stored as differences](https://git-scm.com/book/en/v2/Git-Internals-Packfiles). That saves space, but it does not change the model: you always ask for a snapshot and get a snapshot.

This works well for text. A 200 MB video that you edit five times is a different matter. Such versions often have little in common, so the repository grows by about the full size each time, and everyone who copies it gets all five.

### One name fixes the whole past

The commit holds the name of its parent, and its own name is the hash of its text. Suppose someone changes one letter in an old commit A, in a history A, B, C. Then A gets a new name. B contains A's name, so B's text changes, so B gets a new name, and then so does C.

So if two people have the same 40 characters for their newest commit, they have the same files **and** the same history. This is also why "changing" a commit in git always means making a new one (lesson 1.16, [Undo in git](16-undo-in-git.md)).

Two limits. A commit name does not prove **who** wrote it: name and email are whatever the author typed into the settings. And SHA-1 is old. Researchers showed a real collision, two contents with the same hash, in 2017. Git now uses a version that is protected against that attack, and it [can use SHA-256 instead](https://git-scm.com/docs/hash-function-transition) (checked on 23 December 2026).

## 4. Build it (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

[`code/tiny_git.py`](../code/tiny_git.py) writes real objects. They go into a temporary folder, in the same layout that git uses: the first 2 characters of the name are a folder, the other 38 are the file.

```python
def write_object(store: Path, kind: str, content: bytes) -> str:
    name = object_name(kind, content)
    path = store / name[:2] / name[2:]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(zlib.compress(object_bytes(kind, content)))
    return name
```

The `if` is where the saving happens. If an object with this name exists, the content is already there, so there is nothing to do. No comparison of versions is needed.

`tree_content` builds the rows of a tree, and `commit_content` builds the text shown above. The rows of a tree must be sorted. Otherwise the same folder could give two different names, depending on the order in which the files were read.

> Run it yourself: `uv run code/tiny_git.py`

The program makes the two commits of our example. Compare the number of objects after each with the 5 and 8 from the table. Then look at the text of the second commit, and find the name of the first one in it. Run the program twice: the names must be the same both times, because the script uses fixed times. With the current time, every run would give other commit names, but the same trees.

## 5. The index: your next snapshot

If a commit is a snapshot of the folder, why is there a separate `git add`? Because your folder is often not in a state worth saving. You fixed a bug, and you also have a half-written idea in another file.

So git keeps a list between the two, called the **index** or **staging area**. It holds the snapshot that your next commit will store. There are three versions of each file to think about:

1. your **files**, as they are on disk now
2. the **index**, which `git add` fills from your files
3. **`HEAD`**, the last commit on your branch

`git add` copies the content **at that moment**: it writes the blob and puts its name in the index. It is not a mark that says "follow this file".

**By hand.** `spendlog.py` is committed as version 1. You change it to version 2 and run `git add spendlog.py`. Then you change it again, to version 3.

| Place | Holds |
|---|---|
| `HEAD` | version 1 |
| index | version 2 |
| your file | version 3 |

Now you can predict every command, because each one compares two rows:

| Command | Compares | Shows |
|---|---|---|
| `git diff` | index with your file | from 2 to 3 |
| `git diff --staged` | `HEAD` with index | from 1 to 2 |
| `git diff HEAD` | `HEAD` with your file | from 1 to 3 |
| `git commit` | nothing, it stores the index | version 2 is saved |

The last row surprises people. The version you see in your editor is **not** what was committed. `git status` tells you: it lists the same file twice, as "to be committed" and as "not staged". When you see that, run `git add` again, or decide that you meant it.

## 6. The daily commands

First, once per computer, tell git who you are:

```bash
git config --global user.name "Sam Example"
git config --global user.email "sam@example.com"
```

Both are stored in every commit, and visible to everyone who gets a copy. You cannot take them back later without making new commits.

Then, for each project:

```bash
git init -b main
```

This makes a hidden folder `.git`, where all the objects go. That folder **is** the history. If you delete it, your files stay and the past is gone. `-b main` names the first branch. Without it, the name depends on your version and settings.

The normal round is short:

```bash
git status                # which files differ, and where
git diff                  # read what you changed
git add spendlog.py       # choose it for the next snapshot
git diff --staged         # read what you are about to save
git commit -m "Refuse amounts with three decimals"
git log --oneline         # the history, newest first
```

Read `git diff --staged` before **every** commit. It is the last cheap moment to find a forgotten debug line or a password. `git add .` takes everything below the current folder, so name the files when you can. `git add -p` lets you choose single pieces of a file.

### One idea per commit

A commit should hold one change that makes sense alone. The test is whether you can describe it without the word "and". There are practical reasons:

- You can undo one idea without losing another (lesson 1.16).
- When something broke, you can search through the history for the commit that did it. If that commit changes 5 lines, you are nearly done. If it changes 900, you have only started.
- Someone who reviews your work can follow it.

For the same reasons, the program should work after each commit.

### The message says why

The snapshot already shows **what** changed. Only you know why. The first line is a short instruction, as if you tell the code what to do. If more is needed, leave one empty line and explain:

```text
Refuse amounts with three decimals

In some countries 1.234 means one thousand two hundred and thirty-four.
Guessing would give a wrong total without any error, so stop instead.
```

Compare that with "fix" or "changes". In a year, the message may be the only explanation left.

## 7. Files that do not belong in the history

A file called `.gitignore` lists patterns for files that git should leave alone:

```text
__pycache__/
.venv/
.env
*.log
/private.csv
```

A slash at the end means "only folders". A slash at the front means "only here, not in folders below". Commit the `.gitignore` file itself, so that everyone has the same rules. Leave out what a program can make again, what is private, and what is only for your machine. `git check-ignore -v some-file` tells you which line ignores a file.

**Trap 1: it only works for files that git does not know yet.** Suppose `.env` was committed last week and you add it to `.gitignore` today. Nothing changes. The file is in the index, and git keeps following it. You have to take it out of the index, which leaves your own copy on disk:

```bash
git rm --cached .env
git commit -m "Stop tracking .env"
```

**Trap 2: it is still in the history.** The new snapshot has no `.env`. But the old commit still points to its old tree, and that tree points to the blob with your password. Anyone with a copy of the repository can read it. Take the name of a commit from before the removal:

```bash
git log --oneline -- .env          # which commits touched it
git show <commit>:.env             # the full old content
```

You know why now: a new commit adds objects and changes none of the old ones. So a leaked key has one real repair: **cancel it where it was made, and make a new one.** Do that first. [GitHub's guide](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository) says the same, and adds that after this you usually do not need to rewrite the history. How to give a program its secrets without a file in git is part of lesson 1.23 ([Settings, secrets and logs](../intermediate/23-settings-secrets-logs.md)).

## 8. Lab: give Project 1 a history

You will commit your Spendlog script in four steps, count the objects, and look inside. The prediction comes first.

**Set up.** Use a new folder outside the course folder. A repository inside another repository causes confusion.

```bash
mkdir ~/spendlog
cd ~/spendlog
git init -b main
```

**Commit four times.** Copy your code from Project 1 in pieces. After each step, check that `uv run python -c "import spendlog"` gives no error. Then read the staged diff and commit.

1. `.gitignore`, `spending.csv` with the eight example lines, and a `spendlog.py` with only the functions for amounts
2. the function that reads one line
3. the functions that read a file and add up the totals
4. the report and `main`

**Predict.** How many objects will there be? Step 1 makes 3 blobs, 1 tree and 1 commit: 5. Each later step changes one file: 1 blob, 1 tree, 1 commit. So 5 + 3 × 3 = **14**.

```bash
git count-objects
```

How to read it:

- **14.** Your model and git agree.
- **More than 14.** You probably ran `git add`, changed the file again, and added it once more. The first version's blob is stored too, although no commit uses it.
- **Fewer.** Look at `git log --oneline`. Is a commit missing?

**Look inside.** `git cat-file -p` prints any object in readable form:

```bash
git cat-file -p HEAD                 # the commit
git cat-file -p 'HEAD^{tree}'        # its top folder
git cat-file -p HEAD:spendlog.py     # one file in that snapshot
git rev-parse HEAD:spending.csv HEAD~3:spending.csv
```

`HEAD~3` means three commits before the newest. The last line prints the blob names of `spending.csv` in the first and the last snapshot. They should be equal. That is one blob, shared by four commits. Do the same for `spendlog.py`, and you should get two different names.

## 9. Where this model has edges

- **Empty folders are not stored.** The index lists files, so a folder without files never gets into a commit.
- **Permissions are mostly not stored.** For a normal file, git keeps only whether it can be executed. The 640 from lesson 1.13 is not kept.
- **A rename is a guess.** Git stores no "renamed" note. It sees that one name is gone, another is new, and the content is the same or similar.
- **What was never added is not in git.** Git can bring back any committed version. It knows nothing about an edit that you never added or committed. So commit early and often. On your own machine it costs almost nothing.
- **It is not a backup.** Everything is in `.git` on one disk, until you push it to another computer (lesson 1.17, [GitHub and pull requests](17-github-and-pull-requests.md)).

## Exercises

**1. Count.** A repository has the file `src/spendlog/core.py` and a `README.md` at the top. You change `core.py` and commit. How many new objects? (Answer: 5. One blob, three trees and one commit. The tree of `spendlog` changes, so the tree of `src` changes, so the top tree changes.)

**2. Rename.** You rename `README.md` in a flat folder and commit, with no other change. How many new objects? (Answer: 2. A tree with a new row and a commit. The content is the same, so there is no new blob.)

**3. Header.** Which bytes does git hash for a file that holds `café` and a line end, in UTF-8? (Answer: `blob 6`, a zero byte, and the 6 content bytes. The é takes 2 bytes, so 3 + 2 + 1 = 6. The length counts bytes, not characters.)

**4. Three places.** `notes.txt` is committed with the text "a". You change it to "b" and add it. Then you change it back to "a". What do `git diff --staged`, `git diff` and `git diff HEAD` show? (Answer: from "a" to "b", from "b" to "a", and nothing. If you commit now, "b" is saved.)

**5. Harder: a damaged object (optional).** In a copy of `tiny_git.py`, store a blob, then replace the file with `zlib.compress(object_bytes("blob", b"other\n"))` under the old name. What does `read_object` do? Why could a normal file system not notice this? (Answer: it raises `ValueError`, because the hash of the content is not the name. A normal file name has no connection with the content.)

## Check yourself

<details>
<summary>Does a commit store the changes or the files?</summary>

The files: it points to a tree with the complete content. The changes are worked out when you ask for them. Pack files store differences to save space, but you never see that.
</details>

<details>
<summary>You ran <code>git add</code>, then fixed one more line, then committed. Is the fix in the commit?</summary>

No. The commit stores the index, and the index holds the content from the moment of `git add`.
</details>

<details>
<summary>You committed a password and removed it in the next commit. Nothing was pushed. Is it safe?</summary>

It is still in the old commit, so it will leave your computer with your first push. Cancel the password, or at least remove that commit before you push (lesson 1.16). If it was pushed, cancel it at once.
</details>

<details>
<summary>Why do two people with the same newest commit name have the same history?</summary>

Each commit's name is a hash of a text that holds its parent's name. Any difference in the past would change every name after it.
</details>

## Summary

- A blob holds content, a tree holds names, and a commit holds a tree, a parent and a reason. Each is named by the hash of its bytes.
- A commit is a snapshot. Unchanged files are shared, so a small change in a flat folder costs three objects.
- `git add` copies the content into the index, and `git commit` saves the index, not your folder.
- One idea per commit, with a message that says why.
- `.gitignore` works only for files that git does not follow yet. A committed secret stays in the history, so cancel it.

**Next: [1.15 Branches, Merges and Rebase](15-branches-and-merges.md).** So far your history is one straight line. Next you work on two things at once, and join them again.

## Further reading

- [Git Internals: Git Objects](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects), from the free book *Pro Git*. The same three objects, made with git's own low-level commands.
- [The gitignore manual](https://git-scm.com/docs/gitignore). All pattern rules, with examples.
- [A collection of `.gitignore` files](https://github.com/github/gitignore) for many languages. Read one before you copy it.
