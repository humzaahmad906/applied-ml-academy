# 1.7 Errors and Debugging

A program that stops with an error is annoying. A program that keeps going with a wrong number is worse, because nobody looks for the mistake. This lesson is about both. You will learn what Python does when something goes wrong, how to read what it tells you, when to handle an error and when to leave it alone, and how to find a bug by method instead of by luck.

By the end you will be able to:

- read a traceback and say what failed, where, and who called it
- raise an error with a message that helps the next person
- catch an error only in the place that can do something about it
- pause a running program and look at its values
- find one bad line among a thousand in at most ten checks

**You need:** lessons [1.4](04-decisions-and-loops.md) to [1.6](06-functions-and-modules.md), above all the idea that each call gets a frame. **Time:** about 3 hours with the lab.

The lab is [`code/broken_shop.py`](code/broken_shop.py): five small programs with one bug each. Do not read it closely yet.

## 1. The error that was hidden

Someone writes a loop that adds up spending. One day a line has a typing mistake, and the program stops. They want it to "just work", so they wrap the line in `try` and `except`:

```python
def add_up(lines):
    total = 0
    for line in lines:
        try:
            total = total + parse_amount(line.split(",")[2])
        except:
            total = 0
    return total
```

`try` means "run this block, and if it fails, go to `except`". The program never stops again. Now follow it on our eight lines, where the electricity amount was typed as `64.OO`, with two letters O instead of zeros. `parse_amount` turns text into whole cents, as in lesson 1.3.

| Line | Amount | `total` after the line |
|---|---|---|
| 1 | 12.50 | 1250 |
| 2 | 3.00 | 1550 |
| 3 | 4.80 | 2030 |
| 4 | 64.OO | **0** |
| 5 | 21.30 | 2130 |
| 6 | 3.00 | 2430 |
| 7 | 15.00 | 3930 |
| 8 | 6.40 | 4570 |

The program reports 45.70. The right answer is 130.00. Nothing on the screen looks wrong, and 45.70 is a believable amount of money.

It gets worse. Suppose you later misspell `parse_amount` as `parse_amout`. That is a mistake in the program, not in the data. The bare `except:` swallows it as well, on every line, and the total is 0.

The error was not the problem. The error was the only messenger, and we silenced it. The rest of this lesson is about using the messenger well.

## 2. What an exception is

When Python cannot do what a line asks, it makes an object called an **exception**. Like every object it has a type, such as `ValueError`. It also carries a message, and a record of the places it passed through.

Making the exception and sending it off is called **raising** it. From that moment, normal line-by-line running stops. Python looks for a handler, like this:

1. Is the current line inside a `try` with a matching `except`, in this function? If so, jump there.
2. If not, end this function at once. Its frame is taken off the stack, and no value is returned. Go to the line in the caller that made the call, and ask question 1 again.
3. If there are no frames left, print a report and end the program with a failure code.

![An exception leaves one frame after another until a handler matches](images/exception-unwinding.svg)

This walk up the stack is called **unwinding**. It explains three things that surprise beginners:

- **The lines after the failing line do not run.** Not in this function, and not in any function that is unwound.
- **A name that was about to be assigned keeps its old value.** In `x = int("abc")`, the right side fails, so the label `x` never moves.
- **The place that notices is often not the place that is wrong.** `int` raises the error, but the bad text came from somewhere else, perhaps from a function that has already finished.

### One kind of error is different

If the text of your file breaks Python's grammar, for example a missing bracket, you get a `SyntaxError` before any line of that file runs. There is no unwinding, because nothing was called. Look at the line it names and also the line before it, since an unclosed bracket is often noticed one line late.

## 3. Reading a traceback

The report that Python prints is called a **traceback**. It always has the same shape. Here it is with placeholders instead of real values:

```text
Traceback (most recent call last):
  File "<file>", line <number>, in <module>
    <the source line that made the first call>
  File "<file>", line <number>, in <function>
    <the source line that made the next call>
  File "<file>", line <number>, in <function>
    <the source line that failed>
<ExceptionType>: <message>
```

Each `File` line and the source line under it stand for one frame. `<module>` means code that is not inside any function. Newer versions of Python also put small marks under the exact part of the line that failed.

**Read it from the bottom.** The order that saves time is:

1. **Last line.** What kind of error, and what does the message say? Read the whole message.
2. **Lowest frame that is in a file you wrote.** If you called a library, the lowest frames may be inside that library. The mistake is far more often in how you called it.
3. **Go up one frame at a time.** Ask: which values did this function receive, and should it have received them?

Step 3 is where the thinking happens. The bottom frame tells you where the program could not go on. The cause is where a wrong value was **made**, and that may be higher up, or in a function that no longer appears because it already returned.

> Run it yourself: `python broken_shop.py 1`
>
> You get a real traceback. Before you open the file, write down three things: the type, the message, and the names of the functions from the bottom to the top. Do not repair it yet.

### What the common types usually mean

| Type | Plain meaning | First thing to check |
|---|---|---|
| `NameError` | No such name here | Spelling, or a name made inside another function |
| `TypeError` | This operation does not work on this type, or wrong number of arguments | Is it text where you expected a number? Is it `None`? |
| `ValueError` | Right type, unacceptable value | Print the value with `repr` |
| `KeyError` | The dict has no such key | Capitals and spaces in the key |
| `IndexError` | The list has no such position | An off-by-one in the loop |
| `AttributeError` | This object has no such attribute or method | Is the object `None`? |
| `ModuleNotFoundError` | The import was not found | Is the package installed for this Python? (Lesson 1.18) |

If a message mentions `NoneType`, look for a function that forgot to `return`. As lesson 1.6 showed, such a function gives back `None`, and the program fails later, at the first line that tries to use it.

## 4. Raising your own errors

Your functions should refuse bad input in the same way as Python's own do:

```python
def monthly_average(total_cents, months):
    if months < 1:
        raise ValueError(f"months must be at least 1, got {months!r}")
    return total_cents // months
```

`raise` makes the exception and starts the unwinding. A good message answers two questions: what was expected, and what arrived. The `!r` puts the value through `repr`, so an empty text or a stray space is visible. "Invalid input" answers neither question.

**Why not return `None` or -1 instead?** Because the caller must then remember to check, and nothing happens if they forget. A returned -1 can be added to a total. An exception cannot be ignored by accident. This is called **failing loudly**: stop near the cause, while the evidence is still there.

Returning `None` is fine when "nothing found" is a normal answer, such as looking for the largest entry of an empty month. The question to ask is: is this an ordinary result, or does it mean that somebody made a mistake?

## 5. `try`, in full

The whole statement has four parts:

```python
try:
    cents = parse_amount(text)        # only the line that may fail
except ValueError as error:
    print("not a valid amount:", error)
else:
    total = total + cents             # only if nothing was raised
finally:
    print("line checked")             # always
```

- **`except ValueError as error`** runs only for that type. The name `error` is a label on the exception object, so you can show its message.
- **`else`** runs if the `try` block finished without an error. You could put that line inside `try`, but then a `ValueError` from that line would also be caught, and you would blame the wrong thing. Keep the `try` block as small as you can.
- **`finally`** runs on every way out: success, a handled error, an unhandled error, even a `return`. It is for cleaning up. Do not write `return` inside `finally`, because it throws away an exception that is on its way up. Since version 3.14, Python warns about this.

You may have several `except` blocks. Python tries them from top to bottom and takes the first that fits. You can also name several types in brackets: `except (KeyError, IndexError):`.

### The tree of types

Exception types form a family tree. This is a small part of the [full tree in the Python documentation](https://docs.python.org/3/library/exceptions.html#exception-hierarchy):

```text
BaseException
├── KeyboardInterrupt        you pressed Ctrl-C
├── SystemExit               the program asked to end
└── Exception
    ├── LookupError
    │   ├── IndexError
    │   └── KeyError
    ├── NameError
    ├── OSError
    │   ├── FileNotFoundError
    │   └── PermissionError
    ├── TypeError
    └── ValueError
```

An `except` for one type also catches every type below it. So `except LookupError` catches both `KeyError` and `IndexError`. This has two results you must know:

- **Order matters.** If `except Exception` comes first, a later `except ValueError` can never run.
- **A bare `except:` catches everything**, including Ctrl-C. A loop with a bare `except:` can be hard to stop.

`except Exception` leaves Ctrl-C alone, but it still catches your own spelling mistakes. It has one good use: at the very top of a long-running program, to record the full error before going on or ending. Lesson 1.21 shows how to record it.

### Where should you catch?

Ask one question: **what will this code do about it?** There are only a few honest answers.

| Answer | Example | Where |
|---|---|---|
| Use another value that is truly right | No settings file, so use the defaults | Close to the failure |
| Try again | The network dropped (lesson 1.24) | Around the one call |
| Add information and raise again | "line 4: bad amount" | Where that information is known |
| Tell the user and stop | "file not found: ..." | In `main` |
| Nothing | | **Do not catch it** |

`parse_amount` knows the amount is bad, but it does not know the line number, and it cannot decide whether the program should stop. So it should raise, and let someone higher up decide. Most functions contain no `try` at all.

## 6. Your own exception types

The caller often wants to separate "the data is bad" from "the program is bad". If both arrive as `ValueError`, it cannot. So we make our own type:

```python
class BadLine(ValueError):
    """A line that is not a valid entry."""
```

`class` makes a new type. Lesson [1.10](10-classes-and-types.md) explains it in full. For now, read it as "`BadLine` is a new kind of `ValueError`, placed below it in the tree". It needs no other code. Code that catches `ValueError` still catches it, and code that cares can catch only `BadLine`.

Now use it to add what the lower function did not know:

```python
def parse_entry(line, number):
    parts = split_line(line)
    if len(parts) < 3:
        raise BadLine(f"line {number}: expected at least 3 fields, got {len(parts)}: {line!r}")
    try:
        cents = parse_amount(parts[2])
    except ValueError as error:
        raise BadLine(f"line {number}: bad amount {parts[2]!r}") from error
    return parts[0], parts[1].strip().lower(), cents
```

Here `split_line` cuts at the first three commas only, so a comma in the note does no harm. Lesson 1.8 has the proper tool for that.

**What `from error` does.** It stores the first exception on the new one, as its **cause**. The traceback then has two parts, with this sentence between them: "The above exception was the direct cause of the following exception". The first part is the original failure. The second is yours. The user gets the line number, and the programmer keeps the detail.

If you leave out `from error`, Python still shows both, but the sentence becomes "During handling of the above exception, another exception occurred". That reads as if your handler itself broke. Use `from` to say that you did it on purpose.

At the top, one place decides:

```python
def main(lines):
    total = 0
    for number, line in enumerate(lines, start=1):
        try:
            _, _, cents = parse_entry(line, number)
        except BadLine as error:
            sys.exit(f"error: {error}")
        total = total + cents
    print(total)
```

`sys.exit` with a text (after `import sys`) prints that text and ends the program with a failure code, so other programs can see that it failed. A spelling mistake inside `parse_entry` would be a `NameError`. It is not a `BadLine`, so it passes straight through and gives a full traceback. That is what we want. Bad data gets a short message, and a bad program gets a loud one.

Compare this with section 1. The same bad line now stops the program and names line 4.

## 7. Look inside a running program

Reading code tells you what you *think* it does. To find out what it does, look at the values.

**First tool: `print` with `repr`.** One line such as `print(f"{category=} {amount=}")` shows each name and its value in `repr` form, so `'3'` and `3` look different. It is quick, and it is often enough. The weakness is that each new question means editing and running again.

**Second tool: the debugger.** Write `breakpoint()` on a line of its own. When Python reaches it, the program pauses and gives you a prompt, `(Pdb)`. All frames are still in memory, and you can ask anything:

| Type | Meaning |
|---|---|
| `p name` | Show a value. Any expression works, such as `p len(lines)` |
| `n` | Run the current line and stop at the next one in this function |
| `s` | Step into the function that this line calls |
| `c` | Continue until the next breakpoint or the end |
| `l` | List the source around this line |
| `w` | Show the stack of frames |
| `u`, `d` | Move up to the caller's frame, or down again |
| `q` | Quit |

`n` against `s` is the choice you will make most often. Use `n` to pass over a function you trust, and `s` to go inside one you do not.

In a loop, a plain `breakpoint()` stops on every pass. Put it under a condition to stop only where it matters:

```python
if amount == "":
    breakpoint()
```

**Third tool: start at the crash.** You do not have to guess where to pause. Run the whole script under the debugger:

```bash
python -m pdb broken_shop.py 1
```

It pauses before the first line. Type `c`. When an exception is not caught, the debugger opens at the line that failed, with all the values as they were. This is called **post-mortem** debugging. Now use `p` to see the local values and `u` to visit the caller. Type `q` to leave.

> Run it yourself: `python -m pdb broken_shop.py 1`, then `c`, then `p category`, then `p left`.
>
> Compare the value of `category` with the keys of `left`, letter by letter. Then type `u` and `l` to see the call that passed the list in.

Your editor has the same tools with buttons: a red dot in the margin is a `breakpoint()`, "step over" is `n` and "step into" is `s`. Learn the letters too. They work where there is no editor.

## 8. The method

Tools show values. A method tells you which values to look at. Use these five steps, in this order.

1. **Reproduce.** Find the exact command and input that fail every time. If you cannot make it fail, you cannot know that you repaired it.
2. **Shrink.** Remove input and code while it still fails. A failure on three lines is easier to think about than one on a thousand.
3. **Halve.** Check a point in the middle. Is everything still right there? Then the cause is in the second half. If not, it is in the first.
4. **Guess, in one sentence.** "I think `days[i + 1]` goes past the end on the last pass." A guess must be able to be wrong. "Something is off in the loop" is not a guess.
5. **Test the guess, changing one thing.** Predict what you will see, then look. If the prediction fails, undo the change and go back to step 4 with what you learned.

When it is repaired, run the failing input again, and then the inputs that worked before. In lesson 1.19 you will turn the failing input into a test, so that the bug cannot come back unnoticed.

### Halving, by hand

A list has 1,000 lines, and adding it up fails. The message does not say which line. Reading them all takes up to 1,000 looks. Halving takes ten.

Keep two numbers. `low` is a count of lines that is known to work, and `high` is a count that is known to fail. At the start, the first 0 lines work and the first 1,000 fail. Test the middle, and move one of the two. Suppose the bad line is number 637:

| Test | First ... lines | Result | `low` | `high` |
|---|---|---|---|---|
| 1 | 500 | works | 500 | 1000 |
| 2 | 750 | fails | 500 | 750 |
| 3 | 625 | works | 625 | 750 |
| 4 | 687 | fails | 625 | 687 |
| 5 | 656 | fails | 625 | 656 |
| 6 | 640 | fails | 625 | 640 |
| 7 | 632 | works | 632 | 640 |
| 8 | 636 | works | 636 | 640 |
| 9 | 638 | fails | 636 | 638 |
| 10 | 637 | fails | 636 | 637 |

The first 636 lines work and the first 637 fail, so line 637 is bad.

**Why ten is enough.** Each test halves the distance between `low` and `high`. Ten halvings divide by $2^{10} = 1024$, and that is more than 1,000. For a million lines you need twenty, because $2^{20}$ is 1,048,576.

In code, the thing that stays true on every pass is written in the comment:

```python
def first_failing(items, works):
    if works(items):
        raise ValueError("nothing fails, so there is nothing to find")
    low, high = 0, len(items)
    while high - low > 1:              # first low items work, first high items fail
        middle = (low + high) // 2
        if works(items[:middle]):
            low = middle
        else:
            high = middle
    return high - 1                    # position, counting from 0
```

`works` is a function that you pass in, as in lesson 1.6. If several lines are bad, this finds the first one. It does need a failure that comes back every time. If the failure comes and goes, one wrong answer sends you into the wrong half.

Halving is not only for data. You can halve a long function by checking the values in its middle. You can halve history too: git can search old versions of a program in the same way, to find the change that broke it.

## 9. Lab: five bugs

Run each program, find the cause, and write three sentences: what failed, where the wrong value was made, and why your repair is right. Then compare with the answers.

```bash
python broken_shop.py 1        # then 2, 3, 4, 5
```

| Number | What it should do | Hint |
|---|---|---|
| 1 | Show what is left of each category's limit | Which text came in, and who should clean it? |
| 2 | Name the largest entry | The line that fails is correct |
| 3 | Find the longest gap between two days | Write down the last pass of the loop |
| 4 | Add 1,000 lines | Use the method. Do not read `make_long_list` first |
| 5 | Add all lines, but ignore a line pasted twice | **There is no error.** The result is wrong |

For bug 5 you have no traceback, so you need something else to compare with. The hand total of our eight lines is 130.00, which is 13,000 cents. That number is your only alarm. This is why it pays to work out a small case by hand before you trust a program.

<details>
<summary>Answer 1</summary>

A `KeyError` in `money_left`. The key is `Food`, and the dict has `food`. The lookup is where it stopped, but the value was wrong from the moment it was read. Repair it there: `category = category.strip().lower()`, before it is used.

Two tempting repairs are wrong. `except KeyError: continue` drops the spending without a word. `left.get(category, 0)` makes a second category called `Food` that goes below zero. A category that is still unknown after cleaning *should* stop the program, because the limits are incomplete.
</details>

<details>
<summary>Answer 2</summary>

A `TypeError` that mentions `NoneType`, in `largest_report`, at the line that uses `winner[0]`. That line is fine. `winner` is `None` because `largest_entry` has no `return best`. Its frame is not in the traceback, since it had already finished. So the question "who made this value?" finds the bug, and the question "which line failed?" does not.
</details>

<details>
<summary>Answer 3</summary>

An `IndexError` in `longest_gap`. There are 8 days, so `i` goes from 0 to 7. On the last pass, `days[i + 1]` is `days[8]`, and the last position is 7. Eight days have seven gaps, so the loop must be `range(len(days) - 1)`. Clearer still: `for earlier, later in zip(days, days[1:])`.

By hand, the days are 1, 2, 2, 5, 8, 9, 14, 20 and the gaps are 1, 0, 3, 3, 1, 5, 6. The answer is 6. Catching the `IndexError` would give 6 as well, but it would also hide any other wrong position.
</details>

<details>
<summary>Answer 4</summary>

A `ValueError` from `int`, and the message shows an empty text. It does not name the line. Use the lesson's function, in a Python prompt opened in the `code` folder:

```python
from broken_shop import first_failing, adds_up, make_long_list
lines = make_long_list()
position = first_failing(lines, adds_up)
print(position, repr(lines[position]))
```

The bad line is at position 282, which is line 283. Its amount is empty. The better repair is to the program: with `parse_entry(line, number)`, the first error would have named the line, and no search would be needed. What to do with the line itself is a question for whoever wrote the data. Treating it as zero would be a guess.
</details>

<details>
<summary>Answer 5</summary>

The result is 12,700 cents, which is 300 too little. An amount of 3.00 is missing, and that suggests a bus ride. Two rides have the same category, amount and note, on different days. The `key` leaves out the day, so the second ride counts as a repeat. Put the day into the key.

A deeper problem stays. Two real bus rides on the same day give two identical lines, and no key can tell them from a line pasted twice. The data does not hold the answer. It would need a time or an entry number.
</details>

## 10. Where this goes wrong

- **Repairing the line that crashed.** Often it is innocent. Ask who made the value.
- **Changing three things at once.** If the bug goes away, you do not know why, and you may have added another.
- **`except Exception: pass`.** This is the hidden error from section 1 in better clothes.
- **Checking first when the check can go stale.** "Does the file exist? Then open it" can still fail, because the file may vanish between the two steps. Trying, and handling the error, has no such gap.
- **Forgotten `breakpoint()` calls.** A program that runs at night will wait for a person who is not there. Search for them before you save your work.
- **A name for a file that hides a library.** If you call your file `random.py`, `import random` finds yours. The traceback then shows your own path where you expected Python's.

## Exercises

**1. Predict.** What does this do, in order? Then run it.

```python
def f(text):
    try:
        n = int(text)
    except ValueError:
        return "bad"
    else:
        return n * 2
    finally:
        print("done")

print(f("4"))
print(f("x"))
```

**2. Change.** Change `main` from section 6 so that it does not stop at a bad line. It must collect all the messages, print them at the end, and then print the total of the good lines with a clear note that some are missing.

**3. Repair.** This function should return the amount for a category, or 0 if there is none. Name two mistakes it hides.

```python
def amount_for(totals, category):
    try:
        return totls[category.lower()]
    except Exception:
        return 0
```

**4. Write.** Write `parse_day(text)`. It returns the day of the month from text such as `"2026-03-09"`. It raises `BadLine` with a useful message if there are not three parts, or if the day is not a whole number from 1 to 31. Keep the first error as the cause where there is one.

**5. Work out.** A list has 5,000 lines, and one is bad. How many halvings do you need at most? How many if you have only 60 lines?

**6. Explain.** A colleague puts `try` and `except ValueError: return 0` inside `parse_amount`, "so that the report never fails". What do you tell them, and what do you propose?

<details>
<summary>Answers</summary>

**1.** For `"4"`, the `else` block works out 8 and is about to return it. Before the function ends, `finally` prints "done". Then 8 is printed. For `"x"`, `int` raises, the handler prepares "bad", `finally` prints "done", and then "bad" is printed. So "done" comes before each result.

**2.**

```python
def main(lines):
    total, problems = 0, []
    for number, line in enumerate(lines, start=1):
        try:
            _, _, cents = parse_entry(line, number)
        except BadLine as error:
            problems.append(str(error))
        else:
            total = total + cents
    for problem in problems:
        print("skipped:", problem)
    print("total in cents:", total, f"({len(problems)} lines missing)")
```

The count next to the total matters most. Without it, the reader cannot see that the number is incomplete.

**3.** `totls` is a spelling mistake, so every call raises `NameError` and returns 0. And if `category` is `None`, the `AttributeError` is hidden as well. The repair needs no `try`: `return totals.get(category.lower(), 0)`.

**4.**

```python
def parse_day(text):
    parts = text.split("-")
    if len(parts) != 3:
        raise BadLine(f"expected a date like 2026-03-09, got {text!r}")
    try:
        day = int(parts[2])
    except ValueError as error:
        raise BadLine(f"day is not a whole number in {text!r}") from error
    if not 1 <= day <= 31:
        raise BadLine(f"day must be 1 to 31 in {text!r}")
    return day
```

It accepts 31 February. Real dates need the calendar, which `date.fromisoformat` in the `datetime` module knows.

**5.** $2^{12} = 4096$ is too small and $2^{13} = 8192$ is enough, so 13. For 60 lines, $2^6 = 64$, so 6.

**6.** The report will not fail. It will be wrong, and nobody will know. `parse_amount` cannot know whether 0 is acceptable, because it does not know what the amount is for. Let it raise. In the loop, catch `BadLine`, then stop, or skip and report how many lines were skipped. That is a decision for the person who reads the report, so ask them.
</details>

## Check yourself

<details>
<summary>In which order do you read a traceback?</summary>

From the bottom: type and message, then the lowest frame in your own code, then upwards through the callers.
</details>

<details>
<summary>Why is a bare except worse than a crash?</summary>

It hides every error, including your own spelling mistakes and Ctrl-C. The program goes on with a wrong value, far from the cause.
</details>

<details>
<summary>What is the difference between n and s in the debugger?</summary>

Both run the current line. `n` runs a called function as one step. `s` stops inside it.
</details>

<details>
<summary>When should a function catch an exception?</summary>

When it can do something useful: use a value that is truly right, try again, add information and raise again, or tell the user. Otherwise it should let it pass.
</details>

## Summary

- An exception is an object. It leaves one frame after another until a matching handler is found.
- Read a traceback from the bottom. The failing line is where the program stopped, and the cause is where the wrong value was made.
- Catch a specific type, around one line, in the place that can act. Use `raise ... from` to add what you know and keep the detail.
- Reproduce, shrink, halve, guess, test. Halving finds one line in 1,000 with ten checks.
- Some bugs raise nothing. Only a result you worked out yourself will show them.

**Next: [1.8 Files, one line at a time](08-files-and-iterators.md).** Until now the data lived inside the program. We move it to a file, and learn to read a file larger than the computer's memory.

## Further reading

- [Python tutorial: Errors and Exceptions](https://docs.python.org/3/tutorial/errors.html). Short, with every form of `try`.
- [`pdb`, the Python debugger](https://docs.python.org/3/library/pdb.html). The full list of commands.
- David Agans, *Debugging* (2002). Nine rules, with stories from hardware and software. It goes further with the method of section 8.
