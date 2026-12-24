# 1.37 Changing Old Code Safely

Every month a program sends each person a report. It is one function in `old_report.py`, older than our package, and it has no tests. Now people want a report for a whole year. The person who wrote it has left. The last time somebody "cleaned it up", 41 people got a wrong total. (An example.)

You could write a better one this afternoon. That is what the last person did. The new version was cleaner, and it differed in ways that nobody had listed. This lesson is about making that list first.

By the end you will be able to:

- decide with two numbers which old code deserves work, and which to leave alone
- pin what a program does today, faults included
- find the smallest cut that lets a test in
- run old and new side by side, and explain each difference by its reason
- switch, delete the old code, and argue against a rewrite in one go

**You need:** lessons [1.19](../beginner/19-tests.md) (tests, `patch`, coverage), [1.23](../intermediate/23-settings-secrets-logs.md) (settings, logs) and [1.24](../intermediate/24-project-spendlog-package.md) (behaviour first, shape second). **Time:** about 2.5 hours with the lab.

The old module is [`code/old_report.py`](../code/old_report.py), about 90 lines, written badly on purpose. Read it now, for five minutes, and note what looks odd. The lab is [`code/old_code_lab.py`](../code/old_code_lab.py). Web pages were checked on 24 December 2026.

## 1. Should you touch it at all?

Old code that nobody has to change costs little, however ugly it is. Ugly code costs you when you must read it, and you read it when you change it. So multiply two numbers: how often a file changed in the last year, and how long it is.

Git knows the first number. In the top folder of a repository:

```bash
git log --since="1 year ago" --format= --name-only | sort | uniq -c | sort -rn | head
```

The empty `--format=` hides the commit messages, so only the file names are left. `wc -l` gives the second number.

| File (*example*) | Changes | Lines | Changes × lines |
|---|---|---|---|
| `report.py` | 41 | 620 | 25,420 |
| `core.py` | 18 | 160 | 2,880 |
| `export_old.py` | 1 | 1,400 | 1,400 |
| `settings.py` | 12 | 71 | 852 |

The longest file is not the problem. Start with the first and leave the third alone.

What would change my mind:

- **What a fault costs.** A file that moves money and changes twice a year can matter more than a page layout that changes each week.
- **What is coming.** The table shows last year. If the next three requests all touch `export_old.py`, its number will rise.
- **Why it changed.** Forty changes to a list of names are no sign of bad code. Read the commit messages first.

## 2. Write down what it does

In lesson 1.24 you fixed the behaviour of a script in tests before you moved a line. There you had a specification and hand sums. Here you have neither. **The old program is the specification.**

So the way of working changes:

1. Collect real inputs, or inputs of the same kind. Take ordinary ones and awkward ones.
2. Run the old program and save its answers as the expected values.
3. Measure which branches ran. For each one that did not, find an input that gets there.
4. If an answer looks wrong, save it too, with a note.

In step 2 you paste the output of the program into the test. In 1.24 that was forbidden, because it would fix the mistakes in place. Here that is the purpose. The tests ask only "is this still the same?".

Do the hand sums anyway. They tell you which answers need the note. Take our eight purchases and add a ninth, `2026-03-21,food,19.99,book`. By hand, food is 4500 + 1999 = 6499 cents. The old report says 64.98. The test:

```python
def test_a_cent_is_lost(tmp_path):
    """Looks wrong: 45.00 + 19.99 is 64.99. Kept, because it is what people get today."""
    text = old_on(write(tmp_path, EIGHT_LINES + BOOK), FIRST_OF_APRIL)
    assert "food               64.98\n" in text
```

(`old_on` calls the old report on a chosen day. Section 3 shows how.)

Do not repair the cent now. If you change the shape and an amount at the same time, a difference has two possible causes.

### Which inputs are missing?

Branch coverage from lesson 1.19 shows what you did not think of. The lab holds six tests, and they leave gaps on purpose.

> Run it yourself: `uv run --with pytest --with pytest-cov pytest --cov=old_report --cov-branch --cov-report=term-missing code/old_code_lab.py`

Look at the column `Missing`. A single number or a range is code that never ran. A pair such as `34->32` is a jump that never happened: from line 34, the program never went to line 32. Which input would go there? Exercise 1 asks for these tests.

Full coverage would still not mean that you know everything. A line such as `float(a)` has no branch, and it hides several habits: it cuts cents, and it accepts more texts than you would guess. **Coverage finds the forgotten branch. Awkward values find the hidden rule.**

Pin what somebody outside can see: the text, the exit code, the file it writes. Do not pin how `data` is filled inside, or each of your later steps will turn a test red for no reason.

## 3. Find a seam

The tests have a problem. In the middle of the function stands this line:

```python
d = date.today()
```

The report is always for the month before today. A test that is right in April fails in May. You need a **seam**: ["a place where you can alter behavior in your program without editing in that place"](https://martinfowler.com/bliki/LegacySeam.html). The word comes from Michael Feathers' book *Working Effectively with Legacy Code*. Here are two ways to get one.

**Cut one.** Add a parameter, and use the clock only if nobody gives a day:

```python
def report(path, w=14, today=None):
    d = today or date.today()
```

Old callers notice nothing, because the new parameter comes last and has a default. You make this change before you have tests, so keep it so small that you can check it by eye.

**Borrow one.** If you may not touch the file at all, `patch` from lesson 1.19 replaces the name `date` for a moment:

```python
def old_on(path, today):
    old_report.LAST.clear()
    with patch("old_report.date", wraps=date) as clock:
        clock.today.return_value = today
        return old_report.report(path)
```

`wraps=date` passes every other use on to the real `date`. Only `today()` is replaced. The line with `LAST` empties a dict that the module keeps between two calls. We come back to it in section 5.

**My choice:** the parameter, almost always. The smallest cut that lets a test in is the right one, and this one stays useful, because a caller can now ask for any day. `patch` breaks as soon as somebody imports `date` in another way. What would change my mind: the file is generated, belongs to another team, or will be deleted within weeks. The lab uses `patch`, so that `old_report.py` stays as you found it.

> Run it yourself: `uv run code/old_code_lab.py seam`

The same file is read on three different days. Check which month each report names, and why 1 January is worth a test of its own.

## 4. In place, or beside it?

Now you have tests. There are two ways to go on.

| | Small steps in place | A new version beside the old |
|---|---|---|
| Behaviour | stays the same | changes in places you will list |
| You trust | the tests | the tests and a comparison on real data |
| Wins when | the rules are right and the shape is bad | the rules themselves must change |
| Loses when | each step needs a change of behaviour | nobody finishes, and both stay |

### Small steps

Each step is one kind of change, then the tests, then a commit. For our function it could be:

1. add `today=None`
2. rename `t` to `total`, `x` to `cents`, `r` to `row`
3. take out the building of the month text as a function `month_before(day)`
4. take out the lines that make a row of text. They stand there twice, once for the categories and once for the total
5. take out the reading

Every step should leave every test green. Two rules keep this safe. **Never put two kinds of change into one commit.** A commit that renames and repairs hides the repair. And **if a step goes wrong, throw it away and take a smaller one.** Do not search for the mistake. The last green commit is close.

If a coding assistant does the steps, ask for one at a time, run the tests, and read the diff (lesson [8.16](../../08-ai-agents-security/intermediate/16-working-with-a-coding-agent.md)).

### Why we go beside it

The old report is built on `float`, and `spendlog_core.py` already has a tested `parse_amount`. We want to replace the wrong rule, not clean it up, and that changes totals. So we take the second way: `new_report(path, month)` uses the core, and the old function stays untouched until the end.

## 5. Old and new side by side

One setting decides who answers. Call it `SPENDLOG_NEW_REPORT`:

| Value | Runs | The person gets |
|---|---|---|
| `off` | old | old |
| `compare` | both | old. Each difference goes to the log |
| `on` | new | new |

In the middle state the new code meets real data, and it cannot hurt anybody yet:

```python
def report_for(path, today, mode):
    if mode == "on":
        return new_report(path, None, today)
    old_text = old_on(path, today)
    if mode == "compare":
        try:
            if new_report(path, None, today) != old_text:
                why = reason(path, month_before(today), today, old_text)
                logger.warning("reports differ: %s, %s: %s", path.stem, month_before(today), why)
        except Exception:
            logger.exception("the new report broke: %s", path.stem)
    return old_text
```

(The lab borrows the clock through `old_on`. In a real program call `report(path, today=today)`, because `patch` changes the module for all threads.)

Three details matter:

- **The old answer comes first and is returned in every case.** The new code runs inside `try`. If it crashes, that is a line in the log and not a missing report.
- **The log names the file, the month and the reason.** It holds no notes and no amounts.
- **Both functions only read.** If a function sends a mail or writes a row, running both does it twice. Compare what *would* be sent, and send once.

You do not have to wait for the first of the month. The old files are still there. For 100 people and 12 months you can make 100 × 12 = 1,200 reports in one go. Such a replay sees January and empty months, which one month in production does not.

### The number alone says nothing

How many differences should you expect? Work it out before you look. Of the 10,000 amounts from 0.01 to 100.00, `int(float(text) * 100)` gives one cent too little for 573. You can check that with one line of Python and `format_cents`. That is 5.73%.

Say each report has six purchases, and all amounts are equally likely. The chance that none of the six is cut is $0.9427^6 \approx 0.702$. So about 29.8% of the reports differ, and $0.298 \times 1{,}200 \approx 358$.

Now suppose you count 361. That could be 361 cut cents, or 356 cut cents and 5 faults that you have never seen. So do not stop at the count. **Sort the differences by reason, and accept a reason only if it rebuilds the old answer.** This is the core of `reason` in the lab:

```python
entries, bad = read_month(path, month)
as_old = [cut_by_float(entry) for entry in entries]
if render(month, as_old, []) != old_text:
    return "NOT EXPLAINED"
```

It takes the purchases that the new code found, cuts the cents as `float` would, and builds the report again. If the result is the old text, letter for letter, then the reason is proven for this report. "It is probably rounding" is not a reason.

The pile "NOT EXPLAINED" must be empty before you switch.

## 6. A fault or a promise?

Each reason now needs a decision. The old module has five habits:

| Habit | Example | Decision |
|---|---|---|
| Amounts go through `float` | 19.99 becomes 1998 | The new one is right. Tell the people whose totals change |
| A comma is accepted | `"12,50"` is refused by `parse_amount` | Keep it for this report, because two people write that way |
| A bad line is skipped in silence | The total is too low, and nobody knows | The new one names the line. This is new behaviour, so announce it |
| The month comes from the clock | The report for March can only be made in April | The month becomes an argument |
| The last result is kept in the dict `LAST`, by month only | The second person of the same month gets the first person's report | A real fault. Do not copy it |

**The first row, by hand.** With the book, the old food is 4500 + 1998 = 6498, the new one 6499. The new total is 13000 + 1999 = 14999, and that is right. Somebody may have used the old total elsewhere, so tell them on the day of the switch.

**The second row** is a habit that became a promise. Nobody wrote down that commas are allowed. Two people use them all the same. So `new_report` turns the comma into a point before it calls the core, and `parse_amount` stays strict for everybody else.

**The last row** never showed, because every report ran in a process of its own, and `LAST` was always empty. It would show on the first day on which a service makes two reports in one process. Old code is often correct only together with the way it is used. So before you move it, ask what else is new around it.

In general, ask three questions. Does somebody rely on it? (Search the inputs, not your memory. Here you can count the files with a comma.) Is the old answer wrong, or only different? (Repair and announce the wrong ones, keep most of the others.) Who owns the number? (If it goes to an accountant, you do not decide alone.)

People build on what they see, not on what you promised. With enough users, somebody depends on every habit of your program. This is known as [Hyrum's Law](https://www.hyrumslaw.com/).

## 7. Switch, then delete

The order of the last days:

1. `compare` for one whole period, here one month, with nothing unexplained.
2. Send the announcement. Then `on`.
3. Keep the old code for one more period. The way back is one setting.
4. Delete the old code, the setting and the comparison in one pull request. The ticket for it has a date, and it is written *before* step 2.

Step 4 is the one that gets forgotten, because nothing hurts. But every switch doubles the number of programs you have. With 3 such settings of two states each there are 2 × 2 × 2 = 8 versions, and you test one of them.

**How long to compare?** Long enough to see each kind of input once. A month sees every person. It does not see January, so the replay of section 5 must. What would change my mind: if the old files were not kept, I would compare for longer, or build January by hand.

The wish from the beginning comes last, in a change of its own. It is now small: the new code keeps the lines that start with `2026-03-`, and `new_report(path, "2026")` keeps those that start with `2026-`.

For a column in a database the steps are add, fill, move, remove (lesson [3.33](../../03-data-engineering/intermediate/33-shipping-a-pipeline.md)). For a public API, section 3 of lesson 1.36 has the steps for ending a version. For an old pipeline read section 7 of lesson [3.43](../../03-data-engineering/advanced/43-standards-reviews-self-service.md), and for a live system lesson [11.22](../../11-system-design/intermediate/22-migrations.md).

## 8. When to rewrite from the start

Almost never in one go. You have seen how many small decisions fit into 90 lines. And while you rewrite, the users of the old one go on having wishes.

If somebody proposes a rewrite, ask:

| Question | A good answer |
|---|---|
| Can both run at the same time? | "Yes, on the same input, and we compare" |
| Is there a way back? | "One setting, until we delete the old one" |
| What is finished after two weeks? | "One report, for all users". Not: "the foundation" |

If the answer to one of them is no, cut the piece smaller until all three are yes.

What would change my mind: a person can list all its behaviour in a day, or its base is going away and no part can be moved alone.

## 9. The lab: a hundred people, twelve months

First the ranking. Give it the top folder of a repository that you work in:

> Run it yourself: `uv run code/old_code_lab.py spots /path/to/your/repository`

It counts Python files only. Write down first which file you expect at the top. Without a folder, you get the example table of section 1.

Next, the awkward values:

> Run it yourself: `uv run code/old_code_lab.py pin`

For each amount you see the old and the new answer. Two of the values show habits that are *not* in the table of section 6. Find them, and decide for each: a fault or a promise?

Then the comparison. The script makes up 100 files with a fixed seed. Two people write commas, and five files have a typing mistake.

> Run it yourself: `uv run code/old_code_lab.py compare`

It makes the 1,200 reports twice. Guess both counts before you run it.

- **"One process for all"** leaves `LAST` as it is. Whose reports can be right? Here one loud reason covers all the others.
- **"A fresh start for each report"** empties `LAST` first. Compare the count for `float` with the 358 from section 5. It will not be exactly the same, because the amounts are drawn at random.
- **"NOT EXPLAINED"** should not appear. If it does, start with the example that is named.
- **The commas** should not appear either, because the new report keeps that habit.

Now plant a fault. In `render`, change the sort key to `row[1]`, so that the smallest category comes first, and run it again. Then undo it, and in `read_month` write `parse_line(line)`, without the repair of the comma. Predict each time which pile grows. A month with a single category cannot show the first fault. If a report that does show it lands in a pile with a harmless name, `reason` is too generous.

## Where it breaks

- **Tests that pin private details.** Each step turns them red, and after a week somebody deletes them.
- **"While I am here."** One more repair in the same commit, and the comparison has a reason that nobody expects.
- **Comparing only totals.** One category one cent too high and another one cent too low give the same total. Compare the whole answer.
- **A switch that nobody removes.** See the 8 versions above.

## Exercises

**1. Pin the rest.** Coverage names three gaps in the six tests. Which inputs fill them? Write the tests. Which gap is the most dangerous?

**2. Rank.** A fifth file has 6 changes and 3,000 lines. Where does it go in the table of section 1, and what do you do?

**3. Find the seam.** A function calls `smtplib.SMTP(...)` in its last line and sends a mail. Give two seams, and say which you would take.

**4. Sort.** In another comparison, 40 of 1,200 reports differ. In 38 of them the new total is exactly one cent higher. What do you do first?

**5. Decide.** An old module is changed once in three years, and nobody understands it. A new colleague wants to rewrite it "to learn the code". What do you answer?

<details>
<summary>Answers</summary>

**1.** A report made in January (it is for December of the year before), a line of another month, and a month without purchases.

```python
def test_in_january_the_report_is_for_december(tmp_path):
    path = write(tmp_path, "2026-12-24,fun,1.00\n")
    assert old_on(path, date(2027, 1, 1)).startswith("Report for 2026-12\n")


def test_other_months_do_not_count(tmp_path):
    path = write(tmp_path, EIGHT_LINES + "2026-04-01,food,1.00\n")
    assert "total             130.00\n" in old_on(path, FIRST_OF_APRIL)


def test_an_empty_month(tmp_path):
    path = write(tmp_path, "2026-02-01,food,1.00\n")
    assert old_on(path, FIRST_OF_APRIL) == "Report for 2026-03\nnothing spent\n"
```

The most dangerous gap is the line of another month. If a clean-up lost the comparison of the month, each report would add up the whole file, and all six tests would stay green.

**2.** 6 × 3,000 = 18,000, so it takes second place. Look at what the 6 changes were. If they were all in one function, take out that function, with tests, and leave the rest.

**3.** A parameter `send`, whose default is the real sending, or `patch` in the test. Take the parameter, because it stays useful: the comparison of section 5 can pass a function that only records the mail. Use `patch` if you may not edit the file.

**4.** Look at the other 2. The 38 have a likely reason that you can test: does each hold exactly one amount that `float` cuts? The 2 have no reason yet, so they are the ones that can hold a fault. Then test the 38 as well, and do not assume it.

**5.** No to the rewrite. Changed once in three years, the module costs almost nothing, and a rewrite risks what works. Let them write the tests that pin it. That teaches the same, and it leaves something of use for the next change.

</details>

## Check yourself

<details>
<summary>A pinned answer is wrong. Why do you keep it in the test?</summary>

So that the change of shape and the change of behaviour stay apart. First the test shows that nothing moved. Then you repair the fault in a change of its own, and that change edits this one test.
</details>

<details>
<summary>What makes a reason for a difference more than a guess?</summary>

It rebuilds the old answer. Apply the reason to the new result, and you must get the old text exactly.
</details>

## Summary

- Changes times lines shows where to start. Code that nobody changes can stay ugly.
- For code without a specification, the old program is the specification. Pin its answers, the wrong ones too.
- A seam lets a test in. Take the smallest cut, usually a parameter with a default.
- Run old and new side by side. Sort the differences by reason, and accept only reasons that rebuild the old answer.
- For each habit, decide between fault and promise. Then switch, and delete the old code on a date you set before.

**Next: [1.38 Making a Slow Service Fast](38-making-a-slow-service-fast.md).** The old code is safe to change now. Then somebody says that the service is slow, and you must find out where the time goes before you touch anything.

## Further reading

- [Legacy Seam](https://martinfowler.com/bliki/LegacySeam.html), Martin Fowler. Short, with examples of seams in a larger system.
- [Branch coverage](https://coverage.readthedocs.io/en/latest/branch.html). How to read the pairs of line numbers.
- [git log](https://git-scm.com/docs/git-log).
