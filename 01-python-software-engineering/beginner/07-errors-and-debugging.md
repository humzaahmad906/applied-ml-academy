# 1.7 Errors and Debugging

A program that stops with an error is annoying. A program that keeps going with a wrong number is worse, because nobody looks for the mistake. This lesson shows what Python does when something goes wrong, when to handle an error, and how to find a bug by method instead of by luck.

By the end you will be able to:

- read a traceback: what failed, where, and who called it
- raise an error with a message that helps the next person
- catch an error only in the place that can do something about it
- pause a running program and look at its values
- find one bad line among a thousand in at most ten checks

**You need:** lessons [1.4](04-decisions-and-loops.md) to [1.6](06-functions-and-modules.md), above all the idea that each call gets a frame. **Time:** about 3 hours with the lab.

The lab is [`code/broken_shop.py`](../code/broken_shop.py): five small programs with one bug each. Do not read it closely yet.

## 1. The error that was hidden

A loop adds up spending. One day a line has a typing mistake, and the program stops. Someone wants it to "just work":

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

`try` means "run this block, and if it fails, go to `except`". Follow it on our eight lines, where one amount was typed as `64.OO`, with two letters O. `parse_amount` turns text into whole cents, as in lesson 1.3.

| Line | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Amount | 12.50 | 3.00 | 4.80 | 64.OO | 21.30 | 3.00 | 15.00 | 6.40 |
| `total` after it | 1250 | 1550 | 2030 | **0** | 2130 | 2430 | 3930 | 4570 |

The program reports 45.70. The right answer is 130.00. Nothing on the screen looks wrong.

It gets worse. If you later misspell `parse_amount` as `parse_amout`, the bare `except:` swallows that as well, on every line, and the total is 0.

The error was the only messenger, and we silenced it.

## 2. What an exception is

When Python cannot do what a line asks, it makes an object called an **exception**. It has a type, such as `ValueError`, a message, and a record of the places it passed through.

Making one and sending it off is called **raising** it. Normal running stops, and Python looks for a handler:

1. Is the current line inside a `try` with a matching `except`, in this function? If so, jump there.
2. If not, end this function at once. Its frame is taken off the stack, and nothing is returned. Go to the line that made the call, and ask question 1 again.
3. If there are no frames left, print a report and end the program with a failure code.

![An exception leaves one frame after another until a handler matches](../images/exception-unwinding.svg)

This walk up the stack is called **unwinding**. It has three results:

- **The lines after the failing line do not run**, in any function that is unwound.
- **A name that was about to be assigned keeps its old value.** In `x = int("abc")`, the right side fails, so the label `x` never moves.
- **The place that notices is often not the place that is wrong.** `int` raises the error, but the bad text came from somewhere else.

### One kind of error is different

If your file breaks Python's grammar, you get a `SyntaxError` before any line of it runs. Look at the line it names and also the line before it, since an unclosed bracket is often noticed one line late.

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

Each `File` line and the source line under it stand for one frame. `<module>` means code outside any function. Python may also put small marks under the exact part that failed.

**Read it from the bottom:**

1. **Last line.** What kind of error, and what does the message say? Read the whole message.
2. **Lowest frame that is in a file you wrote.** Lower frames may belong to a library, but the mistake is far more often in how you called it.
3. **Go up one frame at a time.** Ask: which values did this function receive, and should it have received them?

The bottom frame is where the program could not go on. The cause is where a wrong value was **made**. That may be higher up, or in a function that no longer appears because it already returned.

> Run it yourself: `uv run code/broken_shop.py 1`
>
> Write down the type, the message, and the functions from the bottom to the top. Do not repair it yet.

### What the common types usually mean

| Type | Plain meaning | First thing to check |
|---|---|---|
| `NameError` | No such name here | Spelling, or a name made inside another function |
| `TypeError` | This operation does not work on this type, or wrong number of arguments | Is it text where you expected a number? Is it `None`? |
| `ValueError` | Right type, unacceptable value | Print the value with `repr` |
| `KeyError` | The dict has no such key | Capitals and spaces in the key |
| `IndexError` | The list has no such position | An off-by-one in the loop |
| `AttributeError` | This object has no such attribute or method | Is the object `None`? |

If a message mentions `NoneType`, look for a function that forgot to `return`. The program fails later, at the first line that uses the result.

## 4. Raising your own errors

Your functions should refuse bad input in the same way as Python's own do:

```python
def monthly_average(total_cents, months):
    if months < 1:
        raise ValueError(f"months must be at least 1, got {months!r}")
    return total_cents // months
```

`raise` makes the exception and starts the unwinding. A good message answers two questions: what was expected, and what arrived. The `!r` puts the value through `repr`, so an empty text or a stray space is visible.

**Why not return `None` or -1 instead?** Because the caller must then remember to check, and nothing happens if they forget. A returned -1 can be added to a total. Raising is called **failing loudly**: stop near the cause, while the evidence is still there.

Returning `None` is fine when "nothing found" is a normal answer, such as looking for the largest entry of an empty month.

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

- **`except ValueError as error`** runs only for that type. `error` is a name for the exception object.
- **`else`** runs if the `try` block finished without an error. Inside `try`, an unrelated `ValueError` from that line would be caught too. Keep the `try` block small.
- **`finally`** runs on every way out: success, a handled error, an unhandled error, even a `return`. It is for cleaning up. A `return` inside `finally` throws away an exception on its way up, so do not write one.

You may have several `except` blocks. Python tries them from top to bottom and takes the first that fits. You can also name several types in brackets: `except (KeyError, IndexError):`.

### The tree of types

Exception types form a family tree. This is a small part of the [full tree](https://docs.python.org/3/library/exceptions.html#exception-hierarchy):

```text
BaseException
├── KeyboardInterrupt        (Ctrl-C)
├── SystemExit
└── Exception
    ├── LookupError
    │   ├── IndexError
    │   └── KeyError
    ├── NameError
    ├── OSError
    │   └── FileNotFoundError
    ├── TypeError
    └── ValueError
```

An `except` for one type also catches every type below it. `except LookupError` catches both `KeyError` and `IndexError`. Two results:

- **Order matters.** If `except Exception` comes first, a later `except ValueError` can never run.
- **A bare `except:` catches everything**, including Ctrl-C.

`except Exception` leaves Ctrl-C alone, but it still catches your own spelling mistakes. Its good use is at the very top of a long-running program, to record the error (lesson 1.23).

### Where should you catch?

Ask one question: **what will this code do about it?**

| Answer | Example |
|---|---|
| Use another value that is truly right | No settings file, so use the defaults |
| Try again | The network dropped (lesson 1.29) |
| Add information and raise again | "line 4: bad amount" |
| Tell the user and stop | "file not found: ...", in `main` |
| Nothing | **Do not catch it** |

`parse_amount` does not know the line number, and it cannot decide whether the program should stop. So it raises, and someone higher up decides. Most functions need no `try` at all.

## 6. Your own exception types

The caller often wants to separate "the data is bad" from "the program is bad". Our own type makes that possible:

```python
class BadLine(ValueError):
    """A line that is not a valid entry."""
```

`class` makes a new type. Lesson [1.10](10-classes-and-types.md) explains it in full. For now, read it as "`BadLine` is a kind of `ValueError`, below it in the tree". Code that catches `ValueError` still catches it.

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

Here `split_line` cuts at the first three commas only, so a comma in the note does no harm.

**What `from error` does.** It stores the first exception on the new one, as its **cause**. The traceback then shows both, and says that the first "was the direct cause" of the second. The user gets the line number, and the programmer keeps the detail.

Without it, the text says that the second happened "during handling" of the first, as if your handler itself broke.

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

`sys.exit` with a text (after `import sys`) prints it and ends the program with a failure code. A spelling mistake inside `parse_entry` would be a `NameError`. It is not a `BadLine`, so it passes straight through and gives a full traceback. Bad data gets a short message, and a bad program gets a loud one.

## 7. Look inside a running program

**First tool: `print` with `repr`.** One line such as `print(f"{category=} {amount=}")` shows each name and its value in `repr` form, so `'3'` and `3` look different. It is quick, but each new question means editing and running again.

**Second tool: the debugger.** Write `breakpoint()` on a line of its own. The program pauses there with a `(Pdb)` prompt. All frames are still in memory:

| Type | Meaning |
|---|---|
| `p name` | Show a value. Any expression works, such as `p len(lines)` |
| `n` | Run the current line and stop at the next one in this function |
| `s` | Step into the function that this line calls |
| `c` | Continue until the next breakpoint or the end |
| `l`, `w` | List the source here; show the stack of frames |
| `u`, `d` | Move up to the caller's frame, or down again |
| `q` | Quit |

Use `n` to pass over a function you trust, and `s` to go inside one you do not. In a loop, put `breakpoint()` under an `if`, so that it stops only on the pass you care about.

**Third tool: start at the crash.** Run the whole script under the debugger:

```bash
uv run python -m pdb code/broken_shop.py 1
```

It pauses before the first line. Type `c`. When an exception is not caught, the debugger opens at the line that failed, with all the values as they were. This is called **post-mortem** debugging.

> Run it yourself: `uv run python -m pdb code/broken_shop.py 1`, then `c`, then `p category`, then `p left`.
>
> Compare `category` with the keys of `left`, letter by letter. Then type `u` and `l` to see the call.

**The same tool in your editor.** Editors such as VS Code and PyCharm have a debugger with buttons. The ideas are the ones above. In VS Code ([its guide](https://code.visualstudio.com/docs/debugtest/debugging), checked 23 December 2026):

| In `pdb` | In VS Code |
|---|---|
| `breakpoint()` in the file | click in the margin left of the line; a red dot appears |
| `c`, `n`, `s` | F5, F10, F11 |
| run to the end of this function (`r`) | Shift+F11 |
| `p name` | the Variables panel shows all local names; Watch follows an expression |
| `u`, `d` | click a frame in the Call Stack panel |
| `breakpoint()` under an `if` | right-click in the margin and add a conditional breakpoint |

Two things make it worth learning. You see all values at once, so you may notice a wrong one that you would not have asked for. And the breakpoints are not in your file, so you cannot forget one there. Learn `pdb` as well: on a server in a terminal it may be all you have.

One setting surprises people. By default, VS Code steps [only through your own code](https://code.visualstudio.com/docs/python/debugging). To step into a library, set `"justMyCode": false` in the debugger's settings file, `.vscode/launch.json`.

## 8. The method

1. **Reproduce.** Find the command and input that fail every time. Otherwise you cannot know that you repaired it.
2. **Shrink.** Remove input and code while it still fails.
3. **Halve.** Check a point in the middle. Is everything still right there? Then the cause is in the second half. If not, it is in the first.
4. **Guess, in one sentence.** "I think `days[i + 1]` goes past the end on the last pass." A guess must be able to be wrong.
5. **Test the guess, changing one thing.** Predict what you will see, then look. If the prediction fails, undo the change and guess again.

Then run the failing input again, and the inputs that worked before. Lesson 1.19 turns them into tests.

### Halving, by hand

A list has 1,000 lines, and adding it up fails without naming the line. Keep two numbers: `low`, a count of lines known to work, and `high`, a count known to fail. They start at 0 and 1,000. Test the middle, and move one of the two. Suppose the bad line is number 637:

| Test | First lines | Result | `low` | `high` |
|---|---|---|---|---|
| 1 | 500 | works | 500 | 1000 |
| 2 | 750 | fails | 500 | 750 |
| 3 | 625 | works | 625 | 750 |
| 4 | 687 | fails | 625 | 687 |
| 5 | 656 | fails | 625 | 656 |

Test 6 at 640 fails, 7 at 632 works, 8 at 636 works, 9 at 638 fails and 10 at 637 fails. The first 636 lines work and the first 637 fail, so line 637 is bad.

**Why ten is enough.** Each test halves the distance between `low` and `high`. Ten halvings divide by $2^{10} = 1024$, and that is more than 1,000. A million lines need only twenty.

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

`works` is a function that you pass in, as in lesson 1.6. If several lines are bad, this finds the first. It needs a failure that comes back every time.

## 9. Lab: five bugs

For each program, write down what failed, where the wrong value was made, and why your repair is right. Then compare.

```bash
uv run code/broken_shop.py 1        # then 2, 3, 4, 5
```

| Number | What it should do |
|---|---|
| 1 | Show what is left of each category's limit |
| 2 | Name the largest entry |
| 3 | Find the longest gap between two days |
| 4 | Add 1,000 lines. Do not read `make_long_list` first |
| 5 | Add all lines, but ignore a line pasted twice. **There is no error.** The result is wrong |

For bug 5 your only alarm is the hand total of our eight lines: 130.00, or 13,000 cents. This is why it pays to work out a small case by hand before you trust a program.

<details>
<summary>Answer 1</summary>

A `KeyError` in `money_left`. The key is `Food`, and the dict has `food`. The value was wrong from the moment it was read, so repair it there: `category = category.strip().lower()`.

Two tempting repairs are wrong. `except KeyError: continue` drops the spending. `left.get(category, 0)` makes a second category that goes below zero.
</details>

<details>
<summary>Answer 2</summary>

A `TypeError` that mentions `NoneType`, in `largest_report`, at the line that uses `winner[0]`. That line is fine. `winner` is `None` because `largest_entry` has no `return best`. It had already finished, so it is not in the traceback. Asking "who made this value?" finds the bug. Asking "which line failed?" does not.
</details>

<details>
<summary>Answer 3</summary>

An `IndexError` in `longest_gap`. There are 8 days, so `i` goes from 0 to 7. On the last pass, `days[i + 1]` is `days[8]`, and the last position is 7. Eight days have seven gaps, so the loop must be `range(len(days) - 1)`.

By hand, the days are 1, 2, 2, 5, 8, 9, 14, 20 and the gaps are 1, 0, 3, 3, 1, 5, 6. The answer is 6.
</details>

<details>
<summary>Answer 4</summary>

A `ValueError` from `int`, and the message shows an empty text. It does not name the line. Use the lesson's function. Type `cd code`, open a Python prompt with `uv run python`, and go back with `cd ..` when you are done:

```python
from broken_shop import first_failing, adds_up, make_long_list
lines = make_long_list()
position = first_failing(lines, adds_up)
print(position, repr(lines[position]))
```

The bad line is at position 282, which is line 283. Better still, `parse_entry(line, number)` would have named the line in the first error. Treating the empty amount as zero would be a guess.
</details>

<details>
<summary>Answer 5</summary>

The result is 12,700 cents, which is 300 too little. An amount of 3.00 is missing, and that suggests a bus ride. Two rides have the same category, amount and note, on different days. The `key` leaves out the day, so the second ride counts as a repeat. Put the day into the key.

A deeper problem stays. Two real bus rides on the same day give two identical lines, and no key can tell them from a line pasted twice. The data would need a time or an entry number.
</details>

## 10. Where this goes wrong

- **Repairing the line that crashed.** Often it is innocent.
- **`except Exception: pass`.** This is section 1 again.
- **Forgotten `breakpoint()` calls.** A program that runs at night will wait for a person who is not there.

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

**2. Change.** Change `main` from section 6 so that it does not stop at a bad line. It collects the messages, prints them at the end, and prints the total of the good lines with the number of missing ones.

**3. Repair.** This function should return the amount for a category, or 0 if there is none. Name two mistakes it can hide.

```python
def amount_for(totals, category):
    try:
        return totls[category.lower()]
    except Exception:
        return 0
```

**4. Write.** Write `parse_day(text)`. It returns the day of the month from text such as `"2026-03-09"`. It raises `BadLine` with a useful message if there are not three parts, or if the day is not a whole number from 1 to 31. Keep the first error as the cause where there is one.

**5. Explain.** A colleague puts `try` and `except ValueError: return 0` inside `parse_amount`, "so that the report never fails". What do you tell them, and what do you propose?

<details>
<summary>Answers</summary>

**1.** For `"4"`, the `else` block works out 8 and is about to return it. Before the function ends, `finally` prints "done". Then 8 is printed. For `"x"`, `int` raises, the handler prepares "bad", `finally` prints "done", and then "bad" is printed.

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

Without the count, the reader cannot see that the total is incomplete.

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

It accepts 31 February. Real dates need `date.fromisoformat` from the `datetime` module.

**5.** The report will not fail. It will be wrong, and nobody will know. `parse_amount` cannot know whether 0 is acceptable, so let it raise. In the loop, catch `BadLine`, then stop, or skip and report how many lines were skipped. Ask the person who reads the report which they want.
</details>

## Check yourself

<details>
<summary>In which order do you read a traceback?</summary>

From the bottom: type and message, then the lowest frame in your own code, then upwards through the callers.
</details>

<details>
<summary>When should a function catch an exception?</summary>

When it can do something useful about it. Otherwise it should let it pass.
</details>

## Summary

- An exception leaves one frame after another until a matching handler is found.
- Read a traceback from the bottom. The cause is where the wrong value was made.
- Catch a specific type, around one line, in the place that can act.
- Reproduce, shrink, halve, guess, test. Halving finds one line in 1,000 with ten checks.
- Some bugs raise nothing. Only a result you worked out yourself will show them.

**Next: [1.8 Files, One Line at a Time](08-files-and-iterators.md).** Until now the data lived inside the program. We move it to a file, and learn to read a file larger than the computer's memory.

## Further reading

- [Python tutorial: Errors and Exceptions](https://docs.python.org/3/tutorial/errors.html). Short, with every form of `try`.
- [`pdb`, the Python debugger](https://docs.python.org/3/library/pdb.html). The full list of commands.
- David Agans, *Debugging* (2002). Nine rules, with stories from hardware and software.
