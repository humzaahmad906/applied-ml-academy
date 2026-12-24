# 1.9 Project 1: Spendlog, the Script

You write down what you spend in a text file, one line per purchase. At the end of the month you want one number per category. This program reads the file, adds it up, and refuses to guess when a line is wrong.

By the end you will be able to:

- join the pieces from lessons 1.1 to 1.8 into one program that another person can use
- decide what a program does with bad input, and defend that decision
- check a program against a list of cases that you wrote before the code

**You need:** lessons [1.3](03-text.md) to [1.8](08-files-and-iterators.md). **Time:** about four hours if you write it yourself first, which you should.

The finished code is in [`code/project_script/`](../code/project_script/). It has not been run yet. Try each step yourself before you open it.

## 1. The task

The file `spending.csv` holds one purchase per line: the date, the category, the amount, and a note if you want one.

```text
2026-03-01,food,12.50,groceries
2026-03-02,transport,3.00,bus
2026-03-02,food,4.80,lunch
2026-03-05,home,64.00,electricity
2026-03-08,food,21.30,"bread, milk"
2026-03-09,transport,3.00,bus
2026-03-14,fun,15.00,cinema
2026-03-20,food,6.40,lunch
```

The program must do three things:

1. `uv run spendlog.py spending.csv` shows the total for each category, largest first, and then the total of everything.
2. `uv run spendlog.py spending.csv --month 2026-03` does the same for one month only.
3. If a line is wrong, it names the file, the line number and the reason, and shows **no totals at all**.

A first attempt could be five lines long:

```python
result = {}
for line in open("spending.csv"):
    day, category, amount, note = line.split(",")
    result[category] = result.get(category, 0) + float(amount)
print(result)
```

Line 5 contains `"bread, milk"`. Splitting on the comma gives five pieces, and Python cannot put five values into four names. The program stops with a `ValueError` that says nothing about line 5. A purchase without a note gives three pieces and stops it as well. The amounts are `float`, so they are not exact ([lesson 1.2](02-names-and-objects.md)). `Food` and `food` become two categories. And the file name is fixed inside the code.

A crash is annoying, but you see it. Two half totals for food look like a normal report, and that is worse.

## 2. The pass mark, fixed now

Work out the right answers by hand first. If you run the program first, you will tend to believe it.

| Category | Sum in cents | Total |
|---|---|---|
| home | 6400 | 64.00 |
| food | 1250 + 480 + 2130 + 640 = 4500 | 45.00 |
| fun | 1500 | 15.00 |
| transport | 300 + 300 = 600 | 6.00 |
| all | 13000 | 130.00 |

Your program passes when these ten inputs all behave as the table says.

| # | Input | Right behaviour | Exit code |
|---|---|---|---|
| 1 | The file above | Four categories in the order home, food, fun, transport, then the total 130.00 | 0 |
| 2 | An empty file | Only the total, which is 0.00 | 0 |
| 3 | A note with a comma, inside quotes | One entry. The comma stays in the note | 0 |
| 4 | An amount of `1.234` | Refused: file, line number, reason, no totals | 1 |
| 5 | `Food` on one line and `food` on another | One category, `food` | 0 |
| 6 | An amount of `-5.00` | Refused | 1 |
| 7 | The date `2026-02-30` | Refused, because that day does not exist | 1 |
| 8 | A blank line, and a bad line after it | The blank line is skipped, but it still counts in the reported line number | 1 |
| 9 | `--month 2026-02` on the file above | Only the total, 0.00 | 0 |
| 10 | A file name that does not exist | One short message, no traceback | 1 |

The **exit code** is a small number that every program hands back when it ends. Zero means "it worked", and anything else means "it did not". Other programs read it to know whether to go on ([lesson 1.13](13-the-shell.md)).

## 3. Build it

We go from the inside out. Each step is a function that you can try alone in the REPL.

### Step 1: one amount

`parse_amount` turns the text `"12.50"` into the whole number 1250. It must not pass through `float`, because `int(19.99 * 100)` is 1998.

Treat the text as two pieces around the point:

```python
whole, dot, part = text.strip().partition(".")
```

Then check the pieces and join them as whole numbers:

| `text` | `whole` | `dot` | `part` | Result |
|---|---|---|---|---|
| `"12.50"` | `"12"` | `"."` | `"50"` | 12 × 100 + 50 = 1250 |
| `"3"` | `"3"` | `""` | `""` | 3 × 100 + 0 = 300 |
| `"0.5"` | `"0"` | `"."` | `"5"` | 0 × 100 + 50 = 50 |
| `"1.234"` | `"1"` | `"."` | `"234"` | refused: three digits after the point |
| `"-1"` | `"-1"` | `""` | `""` | refused: `-` is not a digit |
| `".5"` | `""` | `"."` | `"5"` | refused: nothing before the point |

Look at the third row. The 5 in `0.5` means fifty cents, not five. `part.ljust(2, "0")` fills the text with zeros on the right until it is two characters long, so `"5"` becomes `"50"` and `""` becomes `"00"`.

A person would understand `.5`. We refuse it because a strict rule is easy to state, and you can always allow more later. Taking something back is harder, because people already have files full of it.

### Step 2: one line

`parse_line` returns one entry as a tuple: day, category, cents, note. It uses the `csv` module from lesson 1.8, because a comma inside quotes belongs to the note.

The number of fields, the date and the amount can each be wrong. All of them become one exception of our own, so the caller has one thing to catch:

```python
try:
    day = date.fromisoformat(day_text)
    cents = parse_amount(fields[2])
except ValueError as error:
    raise BadLine(str(error)) from error
```

`date.fromisoformat` comes from the standard library. It refuses days that do not exist, so we get case 7 for free. Since Python 3.11 it also accepts other forms, such as `20260301`. We want one form in our files, so `parse_line` turns the date back into text and compares it with what was typed.

The category is stripped and put in lower case here, at the door. After this point, no other function has to think about `Food`.

### Step 3: one file

`read_entries` is the generator from lesson 1.8. It holds one line in memory at a time. Its extra job is to add what `parse_line` cannot know, which is where the line came from:

```python
for number, line in enumerate(file, start=1):
    if not line.strip():
        continue
    try:
        entry = parse_line(line)
    except BadLine as error:
        raise BadLine(f"{path}, line {number}: {error}") from error
    yield entry
```

`enumerate` counts every line, and only then do we skip the blank ones. If you count entries instead, the line number in the message will not match your editor.

### Step 4: the report

`totals` is the function from [lesson 1.5](05-collections.md). Then we sort:

```python
sorted(summary.items(), key=lambda pair: (-pair[1], pair[0]))
```

`lambda pair: ...` is a small function without a name. For each pair it gives the value to sort by. Tuples are compared from left to right, so the amount decides first and the name breaks ties:

| Pair | `("food", 4500)` | `("transport", 600)` | `("home", 6400)` | `("fun", 1500)` |
|---|---|---|---|---|
| Key | `(-4500, "food")` | `(-600, "transport")` | `(-6400, "home")` | `(-1500, "fun")` |

The smallest key comes first, and that is -6400, so home leads. The minus sign turns "smallest first" into "largest first" for the amount, while names still run from a to z.

Each row is the layout from lesson 1.3: the name in 10 places, then the amount pushed to the right in 8.

`report` *returns* the text and does not print it, so you can test it in the REPL.

### Step 5: the command line

`argparse`, from the standard library, reads the command line. You describe what you expect:

```python
parser = argparse.ArgumentParser(description="Add up spending per category.")
parser.add_argument("file", help="a CSV file: date,category,amount,note")
parser.add_argument("--month", type=month_text, help="only this month, for example 2026-03")
args = parser.parse_args(argv)
```

A name without dashes is required. A name with dashes is an option. `type=month_text` hands the text to our own function, which refuses `march` or `2026-13`. `argparse` then prints a usage message and ends with exit code 2.

`main` takes `argv=None`. With `None`, `argparse` reads the real command line. With a list such as `["spending.csv", "--month", "2026-03"]` it reads the list, so `main` can be called from other code. Lesson 1.24 needs that.

Now the part that is easy to get wrong:

```python
try:
    entries = read_entries(args.file)
    if args.month:
        entries = in_month(entries, args.month)
    summary = totals(entries)
except (BadLine, OSError, UnicodeDecodeError) as error:
    print(f"spendlog: {error}", file=sys.stderr)
    return 1
```

Which line can raise `BadLine`? Not the first. Calling a generator only creates it. No line is read, and the file is not even open. The reading happens when `totals` asks for the first entry. If you move `summary = totals(entries)` below the `except`, the program looks tidier and every bad line gives a raw traceback.

The `except` names three kinds of error and no more. `OSError` covers a missing file or one you may not open. `UnicodeDecodeError` means that the file is not UTF-8. A plain `except Exception` would also catch our own bugs and blame your file for them.

The message goes to `sys.stderr`, a second channel for messages about the run. If someone saves the report to a file with `>`, the error still appears on the screen.

> Run it yourself: `uv run code/project_script/spendlog.py code/project_script/spending.csv`

Compare each number with your table in section 2. If one category differs, add its lines by hand. If only the order is wrong, look at the sort key.

## 4. Test it on a broken file

`broken.csv` has three mistakes planted in it:

```text
2026-03-01,food,12.50,groceries

2026-02-30,transport,3.00,bus
2026-03-02,food,4.80,lunch
2026-03-05,home,64.005,electricity
2026-03-08,food,21.30,bread, milk
2026-03-20,food,6.40,lunch
```

Find them on paper first, with line number and reason. Then:

> Run it yourself: `uv run code/project_script/spendlog.py code/project_script/broken.csv`

The program stops at the first one. Repair that line, run it again, and go on until you see a report. You should need three repairs. If the program names a line that is not on your list, look at the blank line 2 first: one of you may not have counted it.

<details>
<summary>The three mistakes</summary>

Line 3: 30 February does not exist. Line 5: `64.005` has three digits after the point. Line 6: the note contains a comma but has no quotes, so the line has five fields.
</details>

Now make a small file for each of the ten inputs in section 2. For each one, write down whether it behaved as the table says and, if not, what the cause was.

On macOS and Linux, `echo $?` straight after a run shows the exit code. In PowerShell it is `echo $LASTEXITCODE`.

## 5. Stop, or skip and report?

One typing mistake, and you get no report. Why not skip the bad line, warn, and show the rest?

Suppose the electricity line says `64,00` with a comma. It now has five fields, so it is bad. If we skip it, the report says:

$$
130.00 - 64.00 = 66.00
$$

The largest category is gone. If the warning scrolled off the screen, someone will use the 66.00.

| | Stop at the first | Skip and warn | Read everything, list all mistakes, show no totals |
|---|---|---|---|
| Can a wrong total come out? | No | Yes, if the warning is missed | No |
| Runs needed to repair three mistakes | Up to three | One | One |

For money that you typed yourself, stopping is right, and the third column is better still (extension 3). For a million lines from machines you do not control, one bad line should not block everything. Then you skip, count what you skipped, and stop when the count passes a limit that you set in advance. That is the subject of lesson 3.24 (Data checks and contracts).

## 6. Where it breaks

**A mistake that the program cannot see.** Many people write `1,50` for one and a half. Take this line, which has no note:

```text
2026-03-01,food,1,50
```

By our rules it has four fields: the date, the category `food`, the amount `1` and the note `50`. Everything is valid. The program adds 1.00 instead of 1.50 and says nothing. With a note at the end there would be five fields, and we would notice.

A note of `50` is allowed, so no strict rule can settle this. Extension 2 makes the mistake less likely. A program that accepts a line has shown that the line *can* be read, not that it was read as you meant it.

**A wrong month looks like a cheap month.** `--month 2062-03` is a valid month with no entries, so the total is 0.00. Showing the number of entries would help the reader notice.

## 7. Extensions

They get harder. The first two have full answers.

**1. Count the entries.** Show how many purchases each category has, next to its amount. *Hint:* you need two numbers per category. Do not read the file twice.

<details>
<summary>Worked answer</summary>

Keep a list of two numbers for each category:

```python
def totals_and_counts(entries):
    result = {}
    for _day, category, cents, _note in entries:
        pair = result.setdefault(category, [0, 0])
        pair[0] += cents
        pair[1] += 1
    return result
```

`setdefault` returns the list that is already there, or stores a new `[0, 0]` and returns that. Either way `pair` is a label on the list *inside* the dict, so changing `pair` changes the dict.

Why not call `totals(entries)` and then `counts(entries)`? Because `entries` is a generator, and it works once. The second function would get nothing and return `{}`, with no error.

By hand for the shared file: food 4, transport 2, home 1, fun 1. Together that is 8, the number of lines.
</details>

**2. Catch the decimal comma.** Refuse a line whose amount has no point and whose note is exactly two digits, as in section 6. Say in the message what you suspect. *Hint:* the test belongs in `parse_line`, after the fields are known.

<details>
<summary>Worked answer</summary>

Put this after the check on the number of fields:

```python
if len(fields) == 4:
    amount, note = fields[2].strip(), fields[3].strip()
    if "." not in amount and len(note) == 2 and note.isdigit():
        raise BadLine(f"did you mean {amount}.{note}? Write the amount with a point")
```

Check it by hand on four lines:

| End of line | Point in the amount? | Note of two digits? | Refused? |
|---|---|---|---|
| `food,1,50` | no | yes | yes, and rightly |
| `food,1.00,50` | yes | yes | no |
| `food,1,lunch` | no | no | no |
| `food,30,12` | no | yes | yes, even if 12 was a table number |

The last row is the price: a correct line is refused. The person can write `30.00` and go on. A wrong total that nobody notices costs more. The rule does not catch `1,5`, because the note has only one digit.

This changes what counts as a valid file, so the versions in 1.24 and 1.34 leave it out.
</details>

**3. List every mistake.** Build the third column of section 5: go through the whole file, print all bad lines, and show no totals if there are any. *Hint:* you cannot catch `BadLine` from `read_entries` and then ask it for more, because a generator that has raised an exception is finished. Write a function that calls `parse_line` itself and collects the messages in a list.

**4. Read from another program.** Let `-` as the file name mean "read what another program sends me". *Hint:* `sys.stdin` can be looped over like an open file. Split `read_entries` into one function that opens the file and one that goes over lines.

**5. Files from a spreadsheet.** Some spreadsheet programs put an invisible mark at the start of a UTF-8 file. The first date then fails, although it looks perfect on the screen. Show the mark with `repr`, then repair the reading. *Hint:* look up `utf-8-sig` in the Python documentation, and check that ordinary files still work.

## Check yourself

<details>
<summary>Why does the <code>try</code> block have to contain the call to <code>totals</code>?</summary>

`read_entries` is a generator. Calling it reads nothing. The lines are read, and errors are raised, only when `totals` loops over it.
</details>

<details>
<summary>A script saves your report every night and later sends it by mail. Which two things protect it from sending a broken report?</summary>

The exit code, which tells the script that the run failed, and the rule that no totals are printed after an error, so there is no half report to send.
</details>

## Summary

- Build from the inside out: amount, line, file, report, command line. Each function does one job and can be tried alone.
- Clean the data once, at the door, in `parse_line`.
- A wrong total that looks normal is worse than a crash. Stop, and name the file, the line and the reason.
- Errors from a generator appear where it is used, not where it is called.
- Work out the expected results by hand before the first run.

**Next: [1.10 Classes, Dataclasses and Type Hints](10-classes-and-types.md).** Our entries are tuples, so `entry[0]` means the day only as long as everyone remembers it. We give the parts names.

## Further reading

- [argparse tutorial](https://docs.python.org/3/howto/argparse.html). The official step by step guide.
- [csv](https://docs.python.org/3/library/csv.html). Read what `strict` does.
- [datetime.date.fromisoformat](https://docs.python.org/3/library/datetime.html#datetime.date.fromisoformat). The forms it accepts in each version.
