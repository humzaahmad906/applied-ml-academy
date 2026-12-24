# 1.21 Project 2: Your First Change in Somebody Else's Code

In lesson 1.20 you found three missing cents in a program by somebody else. Now you repair them. The code is the small part. The larger part is to change one thing and nothing more, to prove it, and to explain it to a person who has little time.

By the end you will be able to:

- turn a ticket into a test that fails for the right reason
- make a small change in strange code, and show that the rest still works
- settle the open questions of a feature before you write it
- send two pull requests that are easy to review
- answer review comments: with yes, with no and a reason, or with "not here"

**You need:** lessons [1.14](14-what-a-commit-stores.md) to [1.20](20-reading-code-you-did-not-write.md), and the repository that you built in 1.20. If you do not have it, run `bash code/make_flatlog.sh ~/git-practice/flatlog` from the course folder. **Time:** one to two days.

## 1. The task

Your colleague is back and answers your question (an *example*, like all messages in this project):

> You are right, it was my commit. The rule from the second commit still holds: cents that are left over go to the first people in the list, one each. Can you repair it? And there is a second ticket.

**Ticket 1, a fault.** The shares of a purchase must add up to its amount. The rest goes to the first people in the list, one cent each. The list is the one after `--people`, in that order.

**Ticket 2, a feature.** "Ben was away in the middle of March. He should not pay for the cinema." A line may have a sixth field with the names of the people who were away, joined by `;`:

```text
2026-03-14,fun,15.00,cinema,Cara,Ben
```

Files without a sixth field work as before. An empty sixth field means that nobody was away.

Each ticket becomes one pull request. In one big change, the reviewer has to work out which line belongs to which ticket. And if the feature has a fault, you cannot undo it without losing the repair.

## 2. The pass mark, fixed before you start

| # | Check | Right behaviour |
|---|---|---|
| 1 | A fresh clone: `uv run pytest` | all green |
| 2 | The report on `shared.csv` | the numbers of the first table below |
| 3 | Every amount from 0.01 to 100.00, for 1 to 7 people | the shares add up, and no two differ by more than one cent |
| 4 | 10.00 for Ann, Ben, Cara | 334, 333, 333, in this order |
| 5 | Lines with five fields | as before |
| 6 | The cinema line with `Ben` as sixth field | the numbers of the second table |
| 7 | A name that is not in `--people` | exit code 1, with file, line and name |
| 8 | Everybody was away | exit code 1, with the line |
| 9 | The first pull request | touches `shares.py` and `test_shares.py`, nothing else |
| 10 | The new tests of each ticket | were red before the change |

### The sums by hand

Do them yourself first, on paper. They become the expected values of your tests.

**After ticket 1.** Divide each amount by three, and give the rest to the first people:

| Purchase | Rest | Ann | Ben | Cara |
|---|---|---|---|---|
| 12.50 | 2 | 417 | 417 | 416 |
| 64.00 | 1 | 2134 | 2133 | 2133 |
| 21.30 | 0 | 710 | 710 | 710 |
| 15.00 | 0 | 500 | 500 | 500 |
| Share | | 3761 | 3760 | 3759 |

Ann paid 12.50 and 21.30, which is 3380 cents.

| | Paid | Share | Balance |
|---|---|---|---|
| Ann | 3380 | 3761 | −381 |
| Ben | 6400 | 3760 | +2640 |
| Cara | 1500 | 3759 | −2259 |
| Sum | 11280 | 11280 | **0** |

Cara pays Ben 22.59 and Ann pays Ben 3.81. Together that is 26.40, which is exactly what Ben is owed. It is one cent less than the 26.41 in the ticket, because Ben now carries one of the lost cents.

**After ticket 2**, with Ben away from the cinema. The 1500 are now 750 for Ann and 750 for Cara:

| | Paid | Share | Balance |
|---|---|---|---|
| Ann | 3380 | 4011 | −631 |
| Ben | 6400 | 3260 | +3140 |
| Cara | 1500 | 4009 | −2509 |
| Sum | 11280 | 11280 | **0** |

Cara pays Ben 25.09 and Ann pays Ben 6.31, together 31.40.

## 3. Pull request 1: the fault

**Step 1. A branch, and the test first.**

```bash
cd ~/git-practice/flatlog
git switch -c shares-add-up
```

Add a test to `tests/test_shares.py`: 10.00 for the three people gives 334, 333 and 333. Run `uv run pytest` and **see it fail**. Then read why. It should say that every share is 333, which makes 999 and not 1000. If it fails because of a misspelt name, it is red for the wrong reason and proves nothing.

**Step 2. The smallest change that makes it green.** Change `split_evenly` and nothing else. Keep its name and its two arguments, `split_evenly(cents, people)`. You have met the two operators that you need in [lesson 1.2](02-names-and-objects.md), in "Split a bill fairly".

Read the old version in the history, but write your own. Your colleague found the old one hard to read. Say the rule in the docstring, so that the next person who makes the function shorter knows what must stay true.

**Step 3. A rule instead of examples.** One example made the test green. The ticket speaks about *every* purchase. Write a second test as in lesson 1.19, with a loop over the amounts from 1 to 10,000 cents, for 1 to 7 people. Two things must hold each time: the shares add up to the amount, and the largest and the smallest differ by at most one cent.

Why the second one? A function that gives the whole amount to Ann passes the first.

**Step 4. Prove that the tests were red.** Commit your work. The next commands put the old code under your new tests, and then bring yours back:

```bash
git restore --source=main src      # the old code, your tests
uv run pytest                      # must be red
git restore src                    # your code again
uv run pytest                      # must be green
```

A case that is green in both runs, such as an amount for one person, does no harm. But if **no** new test turns red, you have not tested the fault.

**Step 5. Read your own diff.**

```bash
git diff main...
```

It should show two files, `shares.py` and `test_shares.py`. Is `uv.lock` in it? Then you used `git add .` and took more than you meant. A lockfile belongs in the history ([lesson 1.18](18-packages-and-environments.md)), but not in this ticket. Offer it as a pull request of its own.

**Step 6. Write the description.** It answers the four questions of [lesson 1.17](17-github-and-pull-requests.md): what problem does this solve, what did you choose and reject, how did you check it, and where should the reviewer look hardest? "The balances for `shared.csv` now add up to 0" is a check that anybody can repeat.

### With or without a GitHub account

- **With an account:** push the repository to a new, empty and *private* repository of your own, first `main` and then your branch. Open the pull request there.
- **Without:** write the description into a file `pull_request_1.md` **outside** the repository. Wait a night. Then review your own diff with the five questions of lesson 1.17.

## 4. Answer a review

Your colleague has read pull request 1 and left three comments (*example*). For each one, decide between yes, no and "not here", and write your reply in full sentences before you open the answer.

**Comment 1.** "Simpler: `round(cents / len(people))` for everybody."

<details>
<summary>Compare your reply</summary>

A polite no, with a number: "I tried that by hand. 1000 / 3 rounds to 333, and three times 333 is 999, so a cent is still lost. With 500 it goes the other way: 167 three times is 501. It fails for every amount that does not divide by three, which is 6,667 of the 10,000 amounts from 0.01 to 100.00. Would another name for the rest make my version easier to read?"

The number settles whether it works. The question takes up what is right in the comment: somebody finds the code hard to read, and that is how the rule got lost the first time.
</details>

**Comment 2.** "Your test only has three people. What about one, and seven?"

<details>
<summary>Compare your reply</summary>

Yes. "Good point, added." Then add them. For one person, 1000 stays 1000. For seven, 1000 = 7 × 142 + 6, so six people pay 143 and one pays 142. Check: 6 × 143 + 142 = 858 + 142 = 1000.

Your loop already covers 1 to 7 people, but it does not check *who* pays the extra cents. So the examples are worth having.
</details>

**Comment 3.** "While you are here, please rename `cents` to `amount` in all files."

<details>
<summary>Compare your reply</summary>

Not in this pull request. "I would like to keep this one to the fault. The rename touches nearly every file, and the few lines that change the result would be hard to find among them. I can open a separate one. Before I do: the name `cents` tells the reader the unit. With `amount`, somebody may pass in 12.50. Shall we keep it?"

If your colleague still wants the rename, it is their program too. Then do it, in its own pull request.
</details>

Three habits help with any review. Answer every comment. Talk about the code and not about the person. And if something was hard to understand, change the code or its docstring, because a reply on the page does not help the next reader.

Then merge. On GitHub, use the button, and run `git switch main` and `git pull`. Without GitHub:

```bash
git switch main
git merge --no-ff --no-edit shares-add-up
```

`--no-ff` makes a merge commit even where git could simply move `main` forward, and `--no-edit` takes the usual message.

## 5. Pull request 2: the feature

Start a new branch from the updated `main`. Do not write code yet. A fault has a right answer. A feature has open questions, and if you do not ask them, your code answers them by accident.

**Step 1. Answer four questions in the description, before the code.** Write your own answers first.

1. What if the person who paid was away?
2. What if a name is misspelt?
3. What if everybody was away?
4. Who gets the rest when somebody was away?

<details>
<summary>The answers that the pass mark expects</summary>

1. **Allowed.** Ann may pay for a dinner that she misses. She gets the whole amount back.
2. **Refuse**, with exit code 1, file, line and name. If the program ignored an unknown name, `Bne` would mean that nobody was away, and Ben would pay. A typing mistake would become somebody's money.
3. **Refuse**, with exit code 1 and the line. Nobody could pay, and dividing by zero people would stop the program with a traceback.
4. **The first people who were there**, in the order of `--people`.
</details>

**Step 2. Find the places.** Use the map from lesson 1.20 and follow the new field through the program. Where is a line turned into a `Purchase`? What must a `Purchase` know? Where is it decided who shares? Which file already refuses unknown names? Write down the list of files. `settle.py` and `report.py` should not be on it. Why not?

<details>
<summary>Answer</summary>

They work on finished balances. How a balance came about is not their business. The new field reaches the reader, the model and the shares, and stops there.
</details>

**Step 3. Tests first, then code.** Take the second table and the four answers. You need at least: the cinema without Ben, a rest when Ann was away, a payer who was away, a misspelt name, everybody away, an empty sixth field. The tests with five fields exist already and must stay green **without a change**. If you have to edit an old test, you have changed something that people rely on.

One hint: a new field at the end of a dataclass can have a default value ([lesson 1.10](10-classes-and-types.md)). Then old code that makes a `Purchase` still works.

**Step 4. The README.** It lists the fields of a line. After this change it is wrong, so it belongs in the same pull request.

**Step 5.** Prove the red tests, read your diff, write the description and merge, as before.

## 6. Check it from outside

The checker brings cases that somebody else thought of. Run it from the course folder, with `main` checked out in flatlog:

> Run it yourself: `uv run code/check_flatlog.py ~/git-practice/flatlog`

It prints `yes` or `NO` for checks 2 to 9, and ends with exit code 0 only if all are met. It calls `split_evenly(cents, people)` and `main(argv)`, so both must keep their names. How to read it:

- **You run it after ticket 1.** The checks that use the sixth field, 5 to 8, must still fail. Checks 2, 3, 4 and 9 should be met.
- **A check says NO although your own tests are green.** This is the useful case. Write the missing test first, see it fail, and then repair.
- **Check 9 says NO.** Your first step on `main` after the six given commits touched another file. If you merged without a merge commit, the checker sees only your first commit, so look at the others yourself.

Checks 1 and 10 are yours. For check 1, be the stranger:

```bash
git clone ~/git-practice/flatlog ~/git-practice/flatlog-copy
cd ~/git-practice/flatlog-copy
uv run pytest
```

### A worked answer

My two changes are in [`code/flatlog_solution/`](../code/flatlog_solution/), as **patches**. A patch is a diff in a file. Open them after your own attempt, and compare the tests.

To try them, build a second repository with `make_flatlog.sh`, for example in `~/git-practice/flatlog-answer`. In that folder, with the path to your course folder in place of `COURSE`:

```bash
git apply --check COURSE/code/flatlog_solution/1-shares-add-up.patch    # does it fit? changes nothing
git apply COURSE/code/flatlog_solution/1-shares-add-up.patch
```

[`--check`](https://git-scm.com/docs/git-apply) only tells you whether the patch fits. The second patch fits after the first.

## 7. Your report

Fill it in from the fresh clone, not from memory.

| Question | Your answer |
|---|---|
| Checks 1 to 10: which are met? | |
| Which test was red for ticket 1, and what did its message say? | |
| Which tests were red for ticket 2? | |
| Files changed in pull request 1, and in pull request 2 | |
| Your replies to the three comments, in one line each | |
| What did the checker find that your tests had not? | |

Then give yourself points:

| Part | Points |
|---|---|
| Checks 1 to 8, 5 points each | 40 |
| The tests were red first, for the right reason | 20 |
| Two small pull requests, each with the four answers | 20 |
| The replies to the review: a reason in each, and a number in the first | 20 |

If the checker finds a fault after you said "done", it costs nothing, as long as you write down which test you had not thought of.

## 8. Where it breaks

- **Fixing and tidying in one commit.** You see an ugly line beside the fault and improve it. Now the reviewer cannot tell which line changes the result. One change should do [just one thing](https://google.github.io/eng-practices/review/developer/small-cls.html).
- **A test that was never red.** Perhaps it checks nothing.
- **Repairing the output and not the cause.** You could add the missing cents to the last person in the report. The column would look right, and the payments would still be wrong.
- **Agreeing with every comment.** Then `round` goes in, and the cents are lost again. A reviewer can be wrong, so say so with a reason.

## 9. Extensions

**1. One month.** Add `--month 2026-03`, as in Spendlog. Decide what happens to a bad line in another month, and write a test for your decision.

**2. Find the first difference.** A colleague has a branch in which each person's share is `cents / len(people)`, rounded to whole cents only at the end. For one purchase and three people, what is the smallest amount for which their shares differ from yours?

<details>
<summary>Answer</summary>

One cent. Yours gives 1, 0, 0. Theirs gives a third of a cent to each, which rounds to 0, 0, 0. A loop over the amounts from 1 upwards finds such a case for you. `Decimal` does not help: a third has no end in base ten either.
</details>

**3. How many payments?** With three people, `settle` needs at most two payments. Show that three are always enough for four people.

<details>
<summary>Answer</summary>

Each payment is as large as the smaller of the two amounts, so it brings at least one person to zero, and that person is finished. After two payments, at most two people are left. The balances add up to zero, so what one of them owes is exactly what the other is owed. The third payment finishes both. In the same way, n people need at most n − 1 payments. This only works if the sum is zero, and that is what ticket 1 repaired.
</details>

## Check yourself

<details>
<summary>Why must you see the new test fail before the repair?</summary>

Only then do you know that it notices the fault. A test that was always green may check something else, or nothing.
</details>

<details>
<summary>You find a second, unrelated fault while you work on a ticket. What do you do?</summary>

Write it down and tell somebody. Repair it in its own pull request, unless your ticket cannot be finished without it.
</details>

<details>
<summary>A reviewer proposes something simpler that is wrong. What makes a good reply?</summary>

One example with numbers that shows where it fails, and an offer that takes up what is right in the comment.
</details>

## Summary

- Fix the pass mark and work out the expected numbers by hand before you change anything.
- Test first, see it red for the right reason, then make the smallest change that turns it green.
- One ticket, one pull request. Everything else goes on a list.
- A feature has open questions. Answer them in words before the code answers them by accident.
- In a review, give reasons and numbers. Yes, no and "not here" are all good answers.

**Next: [1.22 Checks That Run by Themselves](../intermediate/22-automatic-checks.md).** You can now write a program from nothing, keep its history, test it, and make a small, checked change in code that somebody else wrote. This is the end of Beginner. You may stop here, or go on to Intermediate, where the checks run by themselves and your program becomes a service that other programs call.

## Further reading

Links opened on 24 December 2026.

- Google, [Small changes](https://google.github.io/eng-practices/review/developer/small-cls.html). How to split a large one.
- Google, [Handling reviewer comments](https://google.github.io/eng-practices/review/developer/handling-comments.html). What to do when you disagree.
- [The git apply manual](https://git-scm.com/docs/git-apply). `-R` takes a patch back.
