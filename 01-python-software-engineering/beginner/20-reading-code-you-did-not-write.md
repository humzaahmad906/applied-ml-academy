# 1.20 Reading Code You Did Not Write

So far you have mostly read code that you wrote, or that a lesson explained line by line. At work it is the other way round. The program was there before you, the person who wrote it is busy or gone, and you have a question to answer today. This lesson gives you a method for that.

By the end you will be able to:

- run a strange program and check its result before you read it
- draw a map of its files and choose where to start reading
- follow one value through the program until it goes wrong
- ask the tests and the history what the code is supposed to do
- ask a person, or an assistant, a question that can be answered

**You need:** modules from [lesson 1.6](06-functions-and-modules.md), debugging from [lesson 1.7](07-errors-and-debugging.md), the shell from [lesson 1.13](13-the-shell.md), commits from [lesson 1.14](14-what-a-commit-stores.md), pull requests from [lesson 1.17](17-github-and-pull-requests.md), packages from [lesson 1.18](18-packages-and-environments.md) and tests from [lesson 1.19](19-tests.md). **Time:** about 3 hours with the lab.

## 1. The problem: three missing cents

It is your first week. You get a repository called **flatlog** and one ticket (a **ticket** is a short written request, and this one is an *example*):

> Ben is owed 26.41, but the two payments in the report add up to 26.38. Where are my three cents?

The colleague who wrote the program is away until Monday.

You could read every file from top to bottom. After an hour you would know a lot about dates and commas, and nothing about three cents.

So turn it round. **You do not want to know the program. You want to answer one question.** Read only what the question needs, and let the program tell you what that is.

flatlog is for people who share a flat. They write their purchases into one file. A line looks like a Spendlog line, with a fifth field for the person who paid:

```text
2026-03-01,food,12.50,groceries,Ann
2026-03-05,home,64.00,electricity,Ben
2026-03-08,food,21.30,"bread, milk",Ann
2026-03-14,fun,15.00,cinema,Cara
```

The program says who owes whom.

## 2. Run it before you read it

Build the practice repository, from the course folder. The script makes six commits by an invented colleague:

> Run it yourself: `bash code/make_flatlog.sh ~/git-practice/flatlog`

Then go there and do what any new person would do. Read the README, run the tests, run the program:

```bash
cd ~/git-practice/flatlog
cat README.md
uv run pytest
uv run flatlog shared.csv --people Ann,Ben,Cara
```

The first `uv run` needs the network, because it fetches pytest. It also writes a file `uv.lock`, which your colleague never committed. Leave it alone for now. It is not what you were asked about.

You have learned three things without opening a single `.py` file:

1. **It starts on your machine.** If it did not, that would be your first task, and the README would need a repair.
2. **What the tests say.** Are they green? If so, either the program is right, or nobody has tested the case in the ticket.
3. **What the result looks like.** First comes a line for each person with a **balance**: what this person paid, minus the share that they should carry. Then come the payments.

Now check the result with something that must be true. What one person is owed, the others owe. **So the balances must add up to zero.** Add the three numbers in the column by hand, and mind the minus signs.

If the sum is zero, the balances are fine and you should look at the payments. If it is not, the mistake is already there **before** any payment is worked out. Compare your sum with the three cents of the ticket. One addition has told you that the ticket is right, and which half of the program you can ignore for now.

## 3. Draw the map

Where does the program start? In a package, look into `pyproject.toml`:

```toml
[project.scripts]
flatlog = "flatlog.cli:main"
```

From lesson 1.18 you know what this means: the command calls `main` in `cli.py`.

Next, write down which file imports which. Open each file in `src/flatlog/` and read **only its import lines**. Leave out Python's own modules, such as `csv`:

| File | Imports from flatlog |
|---|---|
| `cli.py` | `reader`, `report`, `settle`, `shares` |
| `reader.py` | `model` |
| `shares.py` | `model` |
| `settle.py` | `model` |
| `report.py` | `model` |
| `model.py` | nothing |

That is 4 + 1 + 1 + 1 + 1 + 0 = 8 arrows.

![All arrows point towards model, and only cli knows everybody](../images/flatlog-map.svg)

Two boxes stand out, and they are the first two files to read:

- **The file that knows everybody**, `cli.py`. Its `main` is the story of the program in a few lines: read the purchases, work out the balances, settle them, print a report.
- **The file that nobody can avoid**, `model.py`. It says what a `Purchase` and a `Payment` are. All the other files use these words.

`settle` and `report` work on finished balances. The balances are already wrong, so both files can wait.

For six files a pencil is enough. For sixty, let a script read the import lines. Go back to the course folder:

> Run it yourself: `uv run code/import_map.py code/flatlog/src/flatlog`

Compare its rows with the table. The script reads the files with `ast`, a module of the standard library that turns Python code into a tree of objects. You do not need to understand it here.

If the script ever prints a line that starts with `circle:`, some files import each other in a ring, which is the fault from lesson 1.6.

## 4. Follow one value

This is the most useful tool of the lesson. **Take one real input and carry it through the program by hand.** Do not read every line of a function. Ask only: what goes in, and what comes out?

Take the first line of `shared.csv`, 12.50 paid by Ann. Keep the files open beside you, and find the line of code for each step:

| Step | Where | Value |
|---|---|---|
| 1 | the file | the text `12.50`, and the payer Ann |
| 2 | `parse_amount` in `reader.py` | 1250 |
| 3 | `split_evenly` in `shares.py`, for 3 people | 1250 // 3 = 416 for each |
| 4 | `balances` in `shares.py` | Ann +1250 − 416 = +834, Ben −416, Cara −416 |
| 5 | our check | 834 − 416 − 416 = **2**, and it should be 0 |

Two cents are missing after a single purchase. Where did they go? In step 3, three shares of 416 make 1248, and the purchase was 1250. The operator `//` cuts down to a whole number, and nobody gets the rest.

Do the same with the other three lines, now that you know which step to watch:

| Purchase | `cents // 3` | Three shares | Lost |
|---|---|---|---|
| 1250 | 416 | 1248 | 2 |
| 6400 | 2133 | 6399 | 1 |
| 2130 | 710 | 2130 | 0 |
| 1500 | 500 | 1500 | 0 |

2 + 1 = 3 cents. That is the ticket.

You read one short function with care and looked at the others from outside. Choose the value well: take one from the ticket, or the smallest input that goes wrong. With the cinema, 15.00, you would have found nothing.

## 5. Search, do not scroll

You suspect `split_evenly`. Who else uses it? In the flatlog repository:

```bash
git grep -n split_evenly
```

`git grep` searches the files that git follows, and `-n` adds the line numbers. So it does not look into `.venv`, where thousands of lines of other people's code would match.

Sort what you find into three groups:

- **The definition**: the line with `def`.
- **The callers**: every place that uses the function. **Read these first.** They show what the rest of the program expects. Here there is one, in `balances`. It subtracts one share for each name, and it relies on the shares adding up to the amount.
- **The tests**: what somebody wrote down about it.

The number of callers also tells you how careful a change must be. And if a ticket quotes a message, search for a part of its text. That often leads straight to the right file.

## 6. Read the tests as a promise

A test says what somebody wanted to be true, and it has been checked by running it. So read the tests **before** the comments. Open `tests/test_shares.py` and ask two questions.

**What do they promise?** 9.00 for three people is 3.00 each. The balances after one and after two purchases are given in cents.

**What do they leave out?** Look at the amounts: 900 and 3000. Divide them by three and look at the rest:

$$
900 = 3 \times 300 + 0 \qquad 3000 = 3 \times 1000 + 0
$$

No test has an amount with a rest. So the tests are green, and the program is wrong. As in lesson 1.19, a test can only notice what somebody thought of.

Write down the missing case now. You will need it in the next lesson.

## 7. Ask the history

You know what the code does. Is it a mistake, or did somebody want it like this? The README says that the shares always add up. A README can be old. The history has dates and reasons:

```bash
git log --oneline -- src/flatlog/shares.py
```

This lists only the commits that touched one file. There are two. Look at both, oldest first, with `git show` and the commit's name. The first of them, "Split a purchase so that the shares add up", has a second paragraph in its message:

```text
The cents that are left over go to the first people in the list, one each.
```

That is a rule, and the present code does not follow it. In the code of that commit there is a name `left_over`, which is gone today. When did it disappear? In a file with two commits you see it at once. In a file with two hundred you ask git:

```bash
git log -S left_over --oneline
```

`-S` lists the commits that [changed how often a text occurs](https://git-scm.com/book/en/v2/Git-Tools-Searching). One commit brought the word in, and one took it out. Run `git show` on the newer one. Its message is an honest one: "The remainder was hard to read. All tests pass."

Now you have the whole story. The rule was right, the code was made shorter, the rule got lost, and no test complained. You also know what the repair must do, and you did not have to guess.

`git blame src/flatlog/shares.py` gives the commit that [last changed each line](https://git-scm.com/docs/git-blame). In spite of its name, it leads you to a reason and not to a guilty person.

## 8. Predict, then look

You have an explanation. Test it, as in lesson 1.7. Put `breakpoint()` on a line of its own before the `return` in `split_evenly`, and **write down what you expect before you run**: for the first purchase, `cents` is 1250, `people` has three names, and `share` is 416.

> Run it yourself in the flatlog repository: `uv run flatlog shared.csv --people Ann,Ben,Cara`

Type `p cents, people, share`, and then `c` to go on to the next purchase.

If the values are what you wrote, your picture of the program is right at this point. If one is different, stop there, because **the surprise is the information**. Somewhere before this line the program does something that you did not know.

When you are done, take the line out and check that nothing is left:

```bash
git restore src/flatlog/shares.py
git status --short
```

Only `uv.lock` should be listed, as a new file.

## 9. An assistant as a guide

Many people now ask an AI assistant to explain a strange program. It reads faster than you, and it can be wrong in a calm and certain voice. So ask for things that you can check.

| Good question | Why |
|---|---|
| "Which functions touch the amount between the file and the report?" | gives a list that you can compare with the code |
| "What does `//` do here for a negative number?" | you can try it in the REPL |
| "Where is this function called?" | `git grep` gives the same answer or it does not |

"Is this right?" is a bad question. The assistant does not know what your team wants, and you get an opinion that you cannot check.

**Tie each claim to a line or a run.** Here is an *example* of a wrong claim: "`split_evenly` rounds each share to the nearest cent." It sounds sensible. But the line says `cents // len(people)`, and `//` cuts down. For 2000 cents and three people, the nearest cent would be 667, and the code gives 666. The claim is false, and it took one line to see it. If you find neither a line nor a run for a claim, treat it as a guess.

Before you paste code into such a tool, ask for your team's rules. Not all code may leave the company. How to let an assistant *change* code is the subject of [lesson 8.16](../../08-ai-agents-security/intermediate/16-working-with-a-coding-agent.md).

## 10. Ask a person well

Sometimes the answer is not in the code at all. Then ask, but do your part first. A good question has four parts:

1. **What I want to do.**
2. **What I expected.**
3. **What I saw**, as exact text, not "it does not work".
4. **What I have already checked.**

The fourth part saves the other person from repeating your work.

Give yourself a limit before you start, for example half an hour without progress. Then ask. Many new people wait for a day because they do not want to look slow. A day lost costs the team more than a question.

## 11. Where it breaks

- **Reading everything from the top.** You get tired before you reach the part that matters.
- **Repairing while you read.** You see an ugly line and fix it, then another. An hour later the program behaves differently, and you no longer know what it did before. Read first. Keep a list of things to come back to.
- **Believing words more than code.** Comments, names and READMEs are not run, so nothing stops them from being wrong. This README promises what the code does not do. That is useful too: a difference between the two is a clue.
- **Reading only the newest commit.** It shows the last change, not the reason for the code. Here the newest commit only touched the README.
- **Being too proud to run the program.** Running it takes seconds.

## Exercises

**1. Follow a value.** Carry the third purchase, 21.30 paid by Ann, through the program. Give the value after each step.

<details>
<summary>Answer</summary>

`parse_amount` gives 2130. `split_evenly` gives 2130 // 3 = 710 each, together 2130, so nothing is lost. Ann gets +2130 − 710 = +1420, Ben and Cara −710 each. The sum is 1420 − 710 − 710 = 0.
</details>

**2. By hand.** Four people share the same four purchases. How many cents are lost?

<details>
<summary>Answer</summary>

Look at the rest after dividing by four. 1250 % 4 = 2, 6400 % 4 = 0, 2130 % 4 = 2 and 1500 % 4 = 0. Together that is 4 cents.
</details>

**3. Read a function.** A colleague needs to print a balance and takes `format_cents` from Spendlog without its check for negative numbers:

```python
return f"{cents // 100}.{cents % 100:02d}"
```

What comes out for −381? Then read how `report.py` avoids this.

<details>
<summary>Answer</summary>

`//` cuts down, so −381 // 100 is −4, and −381 % 100 is 19, because −4 × 100 + 19 = −381. The text is `-4.19`. It should be `-3.81`. In `report.py` the sign is taken off first, and the two operators then work on 381.
</details>

**4. Use the map.** Somebody adds `from flatlog.cli import main` as the first import of `report.py`. Which arrow is new? What happens when you start the command?

<details>
<summary>Answer</summary>

The new arrow goes from `report` to `cli`. There was already one from `cli` to `report`, so the two close a circle. The command imports `cli`, which starts to import `report`, which asks for `main` from `cli`. But `cli` is still at its import lines, and `main` does not exist yet. Python stops with an `ImportError`, as in lesson 1.6.
</details>

**5. Write the question.** The person who sent the ticket had first written: "The report is wrong, can you look?" You want to ask your colleague on Monday. Write your question with the four parts of section 10.

<details>
<summary>One possible answer</summary>

**Want:** I am working on the ticket about three missing cents. **Expected:** the balances for `shared.csv` add up to zero, as the README says. **Saw:** they add up to 0.03. Ben is owed 26.41, and the payments to him are 26.38. **Checked:** `split_evenly` cuts each share down with `//`. The commit "Split a purchase so that the shares add up" gave the cents that were left over to the first people in the list. The commit "Shorten split_evenly" took that out, and no test has an amount with a rest. **Question:** is the rule from the older commit still what we want?

Your colleague can answer that with one word.
</details>

## Check yourself

<details>
<summary>Which two files do you read first, and how do you find them?</summary>

The one that imports nearly everything, where the program starts, and the one that nearly everything imports, which holds the shared words. A map of the imports shows both.
</details>

<details>
<summary>All tests are green, and a user reports a wrong number. Which do you believe?</summary>

Neither yet. Repeat the user's case. If it is wrong, both can be true: the tests are green because none of them has this case.
</details>

<details>
<summary>What does <code>git log -S word</code> find that <code>git grep word</code> cannot?</summary>

Commits in which the word came or went, so also a word that no longer exists in today's files.
</details>

<details>
<summary>Why write a prediction before you use the debugger?</summary>

So that you can be surprised. A difference between what you wrote and what you see shows where your picture of the program is wrong.
</details>

## Summary

- Start with a question, not with the first file. Run the program and check its result with something that must be true.
- Map the imports. Read the file that knows everybody, then the file that everybody needs.
- Follow one value by hand. The step where it goes wrong is the place to read with care.
- Tests show what was promised, and the history shows why. Comments and READMEs are only claims.
- Ask people with four parts: want, expected, saw, checked. Tie an assistant's claims to a line or a run.

**Next: [1.21 Project 2: Your First Change in Somebody Else's Code](21-project-first-change.md).** You know now where the three cents go. Next you repair it the way a team does: a failing test, a small change, and a pull request that somebody else can check.

## Further reading

Links opened on 24 December 2026.

- [Searching](https://git-scm.com/book/en/v2/Git-Tools-Searching), from the free book *Pro Git*: `git grep`, `git log -S`, and the history of a single function.
- [The git blame manual](https://git-scm.com/docs/git-blame).
- [The `ast` module](https://docs.python.org/3/library/ast.html), if you want to know how `import_map.py` reads code.
