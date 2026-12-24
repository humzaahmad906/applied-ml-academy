# 1.17 GitHub, SSH Keys and Pull Requests

Until now your history has lived on one computer. Now you send it to another one, bring back what others sent, and ask someone to check your work.

By the end you will be able to:

- tell from the message why a push was refused, and repair it
- explain `fetch`, `pull` and `push` as copying commits and moving names
- set up an SSH key, and explain why the server never needs your private file
- open a small pull request with a useful description
- review a change and find mistakes that a quick look misses

**You need:** [lesson 1.15](15-branches-and-merges.md) (branches, merge, rebase) and [lesson 1.16](16-undo-in-git.md) (undo). A GitHub account is useful, but the first lab needs none. **Time:** about 2 hours.

## 1. The problem

You made an empty repository on GitHub's website. On your computer you type:

```bash
git remote add origin https://github.com/YOUR-NAME/spendlog.git
git push -u origin main
```

Git asks for your name and password. You type the ones you use on the website, and the push is refused. Nothing is wrong with your commits or your password. GitHub accepts no account password for git. When git asks for one, it wants a token ([about remote repositories](https://docs.github.com/en/get-started/git-basics/about-remote-repositories), checked on 23 December 2026).

A week later you can push, and it is refused again. This time the message contains the words `rejected` and `fetch first`.

These are two different problems:

| The message speaks of | The question behind it | Where to look |
|---|---|---|
| authentication, permission denied, `publickey` | who are you, and may you do this? | sections 4 and 5 |
| `rejected`, `fetch first`, `non-fast-forward` | does your history contain the server's history? | sections 2 and 3 |

## 2. A remote is another complete repository

**A remote is a name for the address of another copy of the repository.** The usual name is `origin`. The copy on GitHub holds the same kinds of objects as yours: blobs, trees, commits and branch names. GitHub is a website that stores repositories and adds pages for discussing them.

```bash
git remote -v              # list the remotes and their addresses
git clone ADDRESS          # copy a repository, and call its address origin
```

Your computer now has three things to keep apart:

| Name | Where it is | What it says |
|---|---|---|
| `main` | your computer | your newest commit |
| `origin/main` | your computer | where `main` was on the server **when you last asked** |
| `main` on the server | the server | the shared newest commit |

People miss the middle row. `origin/main` is a note on your own disk. It changes only when your git talks to the server.

- **`git fetch`** downloads commits that you lack and updates the notes such as `origin/main`. It does not touch your branches or your files, so it is always safe.
- **`git push`** uploads commits that the server lacks, and asks it to move its branch to your commit.
- **`git pull`** is a fetch, followed by joining `origin/main` into your branch.

`git push -u origin main` also stores the fact that your `main` belongs to `origin/main`. This is called **tracking**. After that, plain `git push` and `git pull` know where to go, and `git status` can say how many commits you are ahead or behind, as of the last fetch.

## 3. Why the server refuses a push

An ordinary push must be a fast-forward, a word from lesson 1.15: your new commit must have the server's present commit in its past. Then the server only moves a name forward.

Say the server's `main` is at A. You and Ben both clone it.

1. Ben commits B and pushes. The server moves from A to B.
2. You commit C, whose parent is A. You push.
3. If the server moved its name to C, B would be on no branch. Ben's work would disappear from the shared history.

So the server refuses. The repair is to include B in your history, and then push:

```bash
git fetch
git log --oneline --graph --all        # look before you join
git pull --rebase                      # copy C on top of B, as C'
git push
```

You could also run `git pull --no-rebase`, which makes a merge commit. The server accepts both, because in both cases B is in the past of the commit you push.

Plain `git pull` with two diverging histories stops and asks you to choose, because the two answers give different histories.

### Try it without an account

For git, a server can be a folder on your disk. In a new folder outside any repository:

```bash
git init --bare -b main server.git     # a repository without working files
git clone server.git ann
git clone server.git ben
```

The warning about an empty repository is fine. In each of `ann` and `ben`, set a practice name for this folder only:

```bash
git config user.name "Ann"
git config user.email "ann@example.com"
```

Then play both people:

1. As Ann, commit a file `limits.txt` and run `git push -u origin main`.
2. As Ben, run `git pull`, commit a file `fun.txt`, and push.
3. As Ann, do **not** pull. Commit a file `home.txt` and push.

Find the word in the message that places it in the table of section 1. Then run `git status` as Ann. It says nothing about being behind, because Ann's note `origin/main` is old. Run `git fetch` and `git status` again, and it knows. Repair the push with `git pull --rebase`, and check in the graph that all three commits are in one line. If Ben's commit is missing from the graph, you probably forced something.

### The dangerous way out

`git push --force` tells the server to move its name in any case. In the story above, B leaves the shared branch.

There is one good reason to force: you rebased or amended **your own** branch after pushing it, and nobody else uses it. Then write:

```bash
git push --force-with-lease --force-if-includes
```

`--force-with-lease` forces only if the server's branch is still where your note `origin/...` says it is. If someone pushed in the meantime, it refuses. It has a gap: some editors fetch by themselves, so your note may be fresh although you never looked at the new commit. The second option closes the gap by checking that your branch has included that commit ([git push](https://git-scm.com/docs/git-push)).

On a shared branch, use neither.

## 4. How an SSH key proves who you are

To prove that you know a password, you must send it, and the other side could copy it. A key pair avoids this. You have two files. The **private key** stays on your computer. The **public key** may be known to everyone, and you give it to GitHub. They belong together through a calculation that is easy in one direction. With the private key you can **sign** a message. With the public key anyone can check the signature, but not make one.

### A toy signature by hand (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

This uses RSA, an older method, with numbers so small that you can follow them. "mod 33" means: divide by 33 and keep the remainder.

- Public: $n = 33$ and $e = 3$.
- Private: $d = 7$.

The server sends the message 4. You sign it with the private number:

$$
4^7 \bmod 33
$$

Go in steps. $4^2 = 16$. $4^4 = 16^2 = 256$, and $256 - 7 \times 33 = 25$. Then $4^6 = 25 \times 16 = 400$, and $400 - 12 \times 33 = 4$. Last, $4^7 = 4 \times 4 = 16$. The signature is **16**.

The server knows only 33 and 3. It checks:

$$
16^3 \bmod 33
$$

$16^2 = 256$, which leaves 25. $25 \times 16 = 400$, which leaves **4**. That is the message, so the signature is good. Somebody without the 7 who guesses the signature 5 gets $5^3 = 125$, and $125 - 3 \times 33 = 26$. That is not 4, so it is refused.

The number 7 was never sent. In real SSH, the signed message includes a value that belongs to that one connection, the session identifier, so an old signature is worth nothing tomorrow ([RFC 4252](https://www.rfc-editor.org/rfc/rfc4252.html)).

**Why is this toy not safe?** $33 = 3 \times 11$, and whoever finds these two factors can calculate the 7. Real RSA numbers have hundreds of digits. Newer key types, such as ECDSA and Ed25519, use a different calculation. The idea is the same: the private part signs, and the public part checks.

## 5. Setting it up

Choose **one** of these. Pages change, so keep GitHub's guide open beside you. These steps were checked on 23 December 2026.

### Way A: SSH

**1. Look for an existing key.**

```bash
ls ~/.ssh
```

A pair looks like `id_ecdsa` and `id_ecdsa.pub`, or `id_ed25519` and `id_ed25519.pub`. If you have one, use it. A new key with the same file name would replace the old one.

**2. Make a key.** This is the command in [GitHub's guide](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent):

```bash
ssh-keygen -t ecdsa -b 384 -C "you@example.com"
```

The text after `-C` is only a label. The program asks for a **passphrase**. Set one. It encrypts the private file on your disk, so a person who copies the file cannot use it.

**3. Let the agent remember it.** The SSH agent is a small program that keeps the opened key in memory, so you do not type the passphrase for each push.

```bash
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ecdsa
```

On a Mac, GitHub's guide shows how to keep the passphrase in the keychain.

**4. Give GitHub the public file.** Print it, copy the whole line, and add it in your account settings, on the page for SSH keys:

```bash
cat ~/.ssh/id_ecdsa.pub
```

Look at the ending: **`.pub`**. The file without it is the private key. It never goes into a website, a chat, an email or a repository. If it ever does, remove its public half from GitHub and make a new pair.

**5. Test, and check the server too.**

```bash
ssh -T git@github.com
```

The first time, SSH shows the server's **fingerprint**, a short code for the server's own public key, and asks whether to continue. Compare the code with [GitHub's published fingerprints](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/githubs-ssh-key-fingerprints), and type `yes` only if they match. SSH stores the answer and warns you if the server's key changes later.

If it works, GitHub greets you by your user name and says that it gives no shell access. That is a success. If it says `Permission denied (publickey)`, GitHub knows none of the keys you offered. Check that the key is in the agent with `ssh-add -l`, and that you pasted that key's `.pub` file.

**6. Use the SSH address.** It has a different form from the web address:

```bash
git remote set-url origin git@github.com:YOUR-NAME/spendlog.git
```

A key does nothing if the remote still starts with `https://`.

### Way B: HTTPS with a token

With an `https://` address, git needs a token instead of a password. The easy way is GitHub's own command-line tool:

```bash
gh auth login
```

It opens a browser, you sign in, and it stores a token on your computer ([manual](https://cli.github.com/manual/gh_auth_login)). You can also make a **personal access token** on the website and paste it when git asks for a password. Choose the fine-grained kind, only the repositories you need, and an end date. Treat it like a password.

**Which one?** If a company network blocks SSH, take HTTPS. If you do not want to handle key files, take `gh`. With several git servers, SSH works the same way for all of them.

## 6. A pull request

In a team you should usually not push straight to `main`, because everyone builds on it. A **pull request** is a page that says: here is a branch, please check it and merge it.

```bash
git switch main
git pull
git switch -c monthly-limit
# edit, run the program, commit
git push -u origin monthly-limit
```

Then open the pull request on the website, or with `gh pr create`. If the reviewer asks for changes, commit on the same branch and push again.

The page shows the change from the merge base to your branch. You can see the same thing before anyone else does:

```bash
git diff main...monthly-limit
```

With three dots, git compares with the point where you left `main`, so new work by others on `main` does not appear. **Read this diff yourself first.** Look for a leftover `print` or a file that does not belong.

### Keep it small

A reviewer has to hold the change in mind. Google's published guide for its engineers calls 100 lines usually reasonable and 1,000 lines usually too large ([small changes](https://google.github.io/eng-practices/review/developer/small-cls.html), checked on 23 December 2026). A better test than counting is this: **can you describe it in one sentence without the word "and"?** "Rename the function and add a limit" is two pull requests.

### Write what the diff cannot show

The diff shows what changed. It cannot show why. A useful description answers four questions:

1. What problem does this solve?
2. What did you choose, and what did you reject?
3. How did you check it?
4. Where should the reviewer look hardest?

The fourth is the most helpful. You know which part you are unsure about. Say so.

A team can put these questions into a file, `.github/pull_request_template.md`. Once it is on the default branch, GitHub fills each new description with it. Keep it to a few questions. A form of 20 boxes is ticked without reading.

### Show it early: a draft

You have a plan for the limit, and you are not sure that the settings file is the right place for it. If you finish first, a reviewer may ask you to start again. So open the pull request after the first hour, as a **draft**:

```bash
gh pr create --draft
```

A draft says "look at the direction, not at the details". It [cannot be merged](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests), and GitHub does not yet ask the owners of the code for a review. Write into the description which question you want answered: "Is the settings file the right place? The tests are still missing." Your automatic checks can already run. When the work is done, press "Ready for review".

A draft is not a parking place. A branch that stays open for three weeks collects conflicts ([lesson 1.15](15-branches-and-merges.md)). Teams that take this seriously merge very small branches into `main` within a day or so and hide unfinished features behind a setting. This is called [trunk-based development](https://trunkbaseddevelopment.com/). It works only if the automatic checks are good, because `main` changes all the time.

### Review as a reader

As the reviewer, read the description, then the whole diff once, and only then comment. Work from the most expensive problems to the cheapest:

1. **Can it destroy or leak something?** Files opened for writing, deletes, secrets.
2. **Is it right?** Try an empty file, a zero, a comma, a repeated run.
3. **Can it fail in silence?** Look at each `except`.
4. **Does it do more than it says?**
5. **Will the next reader understand it?** Names, tests, structure.

Leave spaces and quotes to a tool ([lesson 1.22](../intermediate/22-automatic-checks.md)). Ask about the code, not the person: "What happens to a line with a note?" is better than "You forgot notes". Mark small wishes with "Nit:", which means that they do not block the merge.

### The three merge buttons

GitHub offers three ways to finish ([merge methods](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/about-merge-methods-on-github)). Take a branch with three commits:

| Button | New commits on `main` | Good when |
|---|---|---|
| Merge | your 3, plus a merge commit | each commit is worth keeping |
| Squash and merge | 1, with all changes together | the commits are "fix", "fix again" |
| Rebase and merge | 3 copies, no merge commit | each commit is good, and the team wants one line |

After a squash or a rebase, `main` holds a new commit or copies, not your originals. So `git branch -d monthly-limit` may refuse and say that the branch is not merged. Check that the change is on `main`, then use `-D`. Start the next piece of work on a new branch from the updated `main`.

### Protected branches

A team can make the rules above into settings: no direct push to `main`, at least one approval, and automatic checks that must pass. By default, a protection rule also blocks forced pushes and deletion. But also by default, it does not apply to administrators ([protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)).

## 7. The lab: improve one, review one

**Part 1.** A pull request has the title "fixes" and this description: "Some changes for the import. Works for me." Read the change below, then write a better title and description with the four questions.

**Part 2.** Review the change. The function should read a bank's file, with lines such as `2026-03-02,food,4.80,lunch`, and add them to an existing Spendlog file. `format_cents` turns 480 into `4.80`. Find at least four problems, put them in order of damage, and write each as a comment you would send.

```diff
-FOOD_LIMIT = 4000
+FOOD_LIMIT = 5000
+
+
+def import_bank_file(source, target):
+    """Add the lines of a bank file to the Spendlog file."""
+    added = 0
+    with open(target, "w", encoding="utf-8") as out:
+        for line in open(source, encoding="utf-8"):
+            try:
+                day, category, amount = line.strip().split(",")
+                cents = int(float(amount) * 100)
+                out.write(f"{day},{category},{format_cents(cents)}\n")
+                added += 1
+            except ValueError:
+                pass
+    return added
```

Before you open the answer, trace the example line through the function by hand.

<details>
<summary>Answer to part 2</summary>

**1. It destroys data.** Mode `"w"` empties the target before the first line is written. The function promises to add. All earlier purchases are lost. Comment: "What is in `target` after this runs on a file that already has entries? Should this be `"a"`?"

**2. It drops lines in silence.** The example line has four fields, but the code unpacks three. Python raises `ValueError`, and `pass` hides it. Every line with a note disappears, and the caller only sees a smaller number. Comment: "What happens to a line with a note? Could we stop with the line number, as `read_entries` does?" The `csv` module is also needed, because a note may contain a comma.

**3. Wrong amounts.** `int(float("19.99") * 100)` is 1998, as you saw in lesson 1.2. Comment: "Can we use `parse_amount` here?"

**4. A hidden change.** The food limit goes from 4000 to 5000, and the description does not mention it. Comment: "Is this meant to be here? If so, could it be its own pull request?"

Also worth saying: there is no test, and running the import twice would add everything twice once the mode is `"a"`.
</details>

<details>
<summary>One possible answer to part 1</summary>

**Title:** Import purchases from a bank file

**Why:** Typing purchases by hand takes time and causes mistakes. The bank offers a file with the same columns.

**What:** A function `import_bank_file` that adds each line to the Spendlog file. I considered reading the bank's file directly in the report, but then there would be two sources of entries.

**Checked:** Imported three lines, one with a note, into a file with two entries, and compared the totals with a hand sum.

**Please look at:** what should happen with a line that cannot be read. I am not sure that skipping is right.

Anyone who really made that check would have found problems 1 and 2. Never write that you checked something when you did not.
</details>

## Where it breaks

- **The new repository is not empty.** If you let the website create a README, the server has a commit that you do not have, and your first push is refused. Create it empty, or run `git pull --rebase origin main` once.
- **The right key, the wrong account.** If you have two accounts, run `ssh -T git@github.com` and read the name in the greeting.
- **A forced push to a shared branch.** Someone's clone still has the lost commits. That person can push them to a new branch, for example `git push origin HEAD:rescue`.
- **A secret in a pull request.** Closing the page does not remove the commit. Cancel the secret first, as in lesson 1.16.

## Exercises

**1. Predict.** The server's `main` is at B. Ann has A, B, C. Ben has A, B, D. Ann pushes, then Ben pushes. Which push is refused, and why? What do Ben's branch and the server hold after `git pull --rebase` and `git push`?

<details>
<summary>Answer</summary>

Ann's push is a fast-forward from B to C. Ben's is refused, because the server is now at C, and C is not in the past of D. After the rebase, Ben has A, B, C, D', and the push moves the server from C to D'.
</details>

**2. Change the sum (optional).** With the toy keys, sign the message 5. Then check the signature with the public number.

<details>
<summary>Answer</summary>

$5^2 = 25$. $5^4 = 625$, and $625 - 18 \times 33 = 31$. $5^6 = 31 \times 25 = 775$, and $775 - 23 \times 33 = 16$. $5^7 = 16 \times 5 = 80$, and $80 - 2 \times 33 = 14$. The signature is 14. Check: $14^3 = 2744$, and $2744 - 83 \times 33 = 5$. It matches.
</details>

**3. Repair.** A friend made a key, added it on the website, and `ssh -T git@github.com` greets them by name. But `git push` still asks for a password. What do you look at first?

<details>
<summary>Answer</summary>

`git remote -v`. The address probably starts with `https://`, so git does not use SSH at all. Repair it with `git remote set-url origin git@github.com:NAME/REPOSITORY.git`.
</details>

**4. Write.** You must rename `total` to `total_cents` in 14 files, add a limit per category, and correct a mistake in the date check. Plan the pull requests and their order.

<details>
<summary>Answer</summary>

Three. First the date check: it is small, useful at once, and depends on nothing. Then the rename alone: many files, but every line is the same kind of change, so it is quick to review. Merge it soon, because it conflicts with everybody's work. Last the limit, which can use the new name. Together, the few lines that need thought would hide among the many that do not.
</details>

**5. Explain.** A colleague suggests that the team shares one private key, "so that only one public key must be added". Give two reasons against it.

<details>
<summary>Answer</summary>

GitHub could not tell who pushed, because the key is the proof of identity. And if one laptop is stolen, the key must be replaced for everyone at once. With one key per person and computer, you remove one line and nobody else notices.
</details>

## Check yourself

<details>
<summary><code>git status</code> says you are up to date with <code>origin/main</code>. Can the server still have newer commits?</summary>

Yes. `origin/main` is only what you saw at the last fetch.
</details>

## Summary

- A refused push has one of two causes: the server does not know you, or your history lacks its newest commit.
- `origin/main` is a note on your disk. Only talking to the server updates it.
- A private key signs, and a public key checks. Only the `.pub` file leaves your computer.
- Never force a shared branch. On your own branch, use `--force-with-lease --force-if-includes`.
- A good pull request does one thing and explains why. A good review follows a real input through the code.

**Next: [1.18 Packages and Environments](18-packages-and-environments.md).** A colleague can now get your code. Next you make sure that it also runs on their machine.

## Further reading

Links opened on 23 December 2026.

- GitHub, [Connecting to GitHub with SSH](https://docs.github.com/en/authentication/connecting-to-github-with-ssh). The full steps for each system.
- Google, [What to look for in a code review](https://google.github.io/eng-practices/review/reviewer/looking-for.html) and [How to write review comments](https://google.github.io/eng-practices/review/reviewer/comments.html).
