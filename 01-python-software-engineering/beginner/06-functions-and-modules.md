# 1.6 Functions and Modules

A program that works is not finished. Somebody will change it, and the question is how many places they must find. A **function** gives a piece of code a name, so that it is written once. A **module** is a file of such pieces that other files can use.

Calling a function looks simple, but a few details cause mistakes that puzzle people for years. All of them become clear once you know what Python keeps in memory during a call.

By the end you will be able to:

- cut a program into small functions that you can check one at a time
- draw the frames in memory while one function calls another
- explain the shared default, the missing `return` and the local name
- split a program into two files without importing in a circle

**You need:** [1.5 Lists, dicts and sets](05-collections.md). **Time:** about 2 hours.

The finished code is in [`code/functions_lab.py`](../code/functions_lab.py).

## 1. The problem

A small program prints a weekly report, a monthly report and a list of large purchases. Each part reads the same lines, so the code that takes a line apart was copied to three places:

```python
day, category, amount, note = line.split(",", 3)
```

(The 3 means "cut at most three times". A comma in the note then does no harm. [Lesson 1.8](08-files-and-iterators.md) does it properly.)

One day somebody types `Food` with a capital letter. The fix is `category.strip().lower()`. It goes into the weekly report and the list. The monthly report is forgotten.

Now look at March, with the purchase of 2130 cents written as `Food`. The two repaired parts say that food cost 4500. The monthly report shows `food` 2370 and `Food` 2130. Each part runs without an error, and the reports disagree.

The repair was easy. **Finding every copy was hard.** With a function there is one copy:

```python
def parse_line(line):
    day, category, amount, note = line.split(",", 3)
    return day, category.strip().lower(), parse_amount(amount), note
```

## 2. Calling and returning

`def` makes a function object and puts a name on it. The block inside does **not** run yet. It runs each time you call the function, with round brackets:

```python
entry = parse_line("2026-03-01,food,12.50,groceries")
```

The name in the `def` line, `line`, is a **parameter**. The object you pass in is an **argument**. `return` ends the function at once and hands a value back. The call is then replaced by that value.

With commas, as above, `return` gives back one tuple, which you can unpack.

### `return` is not `print`

```python
def total_printed(amounts):
    print(sum(amounts))

def total_returned(amounts):
    return sum(amounts)
```

In the REPL both show a number, so they look the same. But `print` only puts text on the screen. The rest of the program gets nothing. If a function ends without a `return`, the call gives `None`. So `total_printed(a) + total_printed(b)` shows two numbers and then stops with an error, because `None + None` has no meaning.

The same mistake hides in functions that forget one path:

```python
def band(cents):
    if cents < 500:
        return "small"
    elif cents < 2000:
        return "medium"
```

For 2500, no `return` is reached, and the answer is `None`. When you see an unexpected `None`, look for a missing `return` first.

## 3. What happens in memory

Each call gets its own **frame**: a small table with the names that belong to this call. The parameters are its first names. When the function returns, its frame is thrown away.

If a function calls another, the first one waits. A new frame goes on top of the old one. This pile is the **call stack**. Only the top frame is running.

Follow `main` calling `report`, which calls `totals`, with two purchases:

```python
def totals(entries):
    result = {}
    for day, category, cents, note in entries:
        result[category] = result.get(category, 0) + cents
    return result

def report(entries):
    by_category = totals(entries)
    return f"food {by_category['food']}"

def main():
    entries = [("2026-03-01", "food", 1250, ""), ("2026-03-02", "food", 480, "")]
    print(report(entries))

main()
```

| Moment | Frames, bottom to top | Newest frame holds |
|---|---|---|
| `main` made the list | main | `entries` |
| `report` was called | main, report | `entries` |
| `totals` is in its loop | main, report, totals | `entries`, `category`, `result` at 1250, then 1730 |
| `totals` returned | main, report | `entries`, `by_category` |
| `report` returned | main | `entries` |

![The call stack before, during and after the call to totals](../images/call-stack.svg)

Three frames have a name `entries`. They are three separate labels, and they do not disturb each other. That is why you can choose names inside a function without looking at the rest of the program. All three are on **one list**, though, and that has a consequence.

When a program fails, Python shows this pile, with the place where each function was waiting. That is the traceback, and [lesson 1.7](07-errors-and-debugging.md) teaches you to read it.

## 4. Arguments are labels, not copies

Calling `totals(entries)` does the same as an assignment: the parameter becomes a second label on the same object. Nothing is copied. From 1.2 we know what follows:

```python
def move(basket):
    basket = ["new"]

def change(basket):
    basket.append("new")
```

`move` puts its own label on a new list. The caller sees nothing. `change` alters the object that both labels are on, so the caller's list grows.

It is fine for a function to change its argument if that is its job and its name says so. It is bad if it happens on the side. A function that computes totals and also empties your list will cost somebody an evening.

## 5. Kinds of parameters

**Defaults** make an argument optional:

```python
def report(entries, width=10):
    ...
```

**Keyword arguments** name the parameter in the call: `report(entries, width=14)`. You can also *demand* the name. Everything after a lone `*` must be given by keyword:

```python
def report(entries, *, width=10, newest_first=False):
    ...
```

Now `report(entries, 14, True)` is an error, and the reader never has to guess what `True` means. Use this for switches and settings.

**Any number of arguments.** `*args` collects the extra positional arguments in a tuple, `**kwargs` the extra keyword arguments in a dict:

```python
def add_all(*amounts):
    return sum(amounts)
```

In a call, the stars work the other way round. `add_all(*[1250, 300])` takes the list apart and passes two arguments. You will mostly meet `*args, **kwargs` in functions that pass everything on to another function. If your function takes exactly three things, name the three things.

### The shared default

This is the most famous trap in Python:

```python
def add_item(item, basket=[]):
    basket.append(item)
    return basket
```

You would expect each call without a basket to start with an empty one. Follow it with section 3 in mind. `def` is a statement that runs **once**. At that moment Python also works out `[]`, makes one list, and stores it with the function.

| Step | The stored default | What the call gives back |
|---|---|---|
| `def` runs | `[]` | |
| `add_item("apple")` | `["apple"]` | that same list |
| `add_item("bread")` | `["apple", "bread"]` | that same list |

The frame is new for each call, but its label `basket` is put on the **same stored list** every time. The Python tutorial gives this an [important warning](https://docs.python.org/3/tutorial/controlflow.html#default-argument-values) of its own. The repair is to make the list inside, where the code runs on every call:

```python
def add_item(item, basket=None):
    if basket is None:
        basket = []
    basket.append(item)
    return basket
```

Defaults that cannot change, such as numbers, text and `None`, are safe. The rule also covers calls: `def log(day=date.today())` works out the date once, so a program that runs overnight uses yesterday's.

## 6. Where Python looks for a name

When a function *reads* a name, Python looks in this order: its own frame, then the function around it if there is one, then the names of the file (called **global**), then the built-in names such as `sum`. The first match wins. This is also why a variable called `sum` or `list` breaks your program later: it is found before the built-in one.

*Assigning* is different. If a name gets a value **anywhere** in a function, it is local in the **whole** function. This surprises people:

```python
count = 0

def add_one():
    count = count + 1
```

Because of the assignment, `count` is a local name. The right side then reads the local `count`, which has no value yet. Python stops with an `UnboundLocalError`.

The word `global` would make it work. But then the result depends on what ran before, and any function can change the value. Pass the value in and give the new one back:

```python
def add_one(count):
    return count + 1
```

Constants are the exception. A global name that never changes, written in capitals such as `DAYS_IN_WEEK = 7`, harms nobody.

## 7. Functions are values too

A function is an object, so you can put it in a list or pass it to another function. You did this in 1.5: `key=totals.get` hands over a function **without** brackets, and `sorted` calls it later. With brackets you would call it now and pass the result.

For a tiny function that is used once, there is `lambda`: `sorted(entries, key=lambda entry: entry[2])` sorts the purchases by their cents. A `lambda` holds one expression and has no name. If it needs more, use `def`.

A function can also build and return another one:

```python
def announce(function):
    def wrapper(*args, **kwargs):
        print("calling", function.__name__)
        return function(*args, **kwargs)
    return wrapper

@announce
def add(a, b):
    return a + b
```

`wrapper` still knows `function` after `announce` has returned. A function that keeps names from the function around it is a **closure**. The line with `@` is a **decorator**: it means `add = announce(add)`. You need not write any yourself yet, but you will use them, first in [lesson 1.10](10-classes-and-types.md).

## 8. Pure functions and one `main`

Some functions only turn arguments into a result. They print nothing, read no file, change no argument and use no changing global. They are called **pure**. You can understand one by reading it alone, and check it with one line.

A useful program must also touch the world. So put that part in one place, at the edge. Here is the program from 1.5, cut up in this way:

| Function | Takes | Gives back | Pure? |
|---|---|---|---|
| `parse_amount` | `"12.50"` | 1250 | yes |
| `parse_line` | one line | one tuple | yes |
| `totals` | the entries | a dict | yes |
| `format_cents` | 1250 | `"12.50"` | yes |
| `report` | the entries | the report as text | yes |
| `main` | nothing | nothing, it prints | no |

```python
def main():
    entries = [parse_line(line) for line in LINES]
    print(report(entries))
```

`report` **returns** its text. That one choice means that you can print it, save it to a file, send it by email or compare it in a test, without changing `report`.

How small should a function be? Try to say what it does in one sentence. If you need "and", it may be two functions. But do not cut for the sake of cutting: five functions of one line each, called once, only make the reader jump around.

Write that sentence in the function as a **docstring**, a piece of text on its first line. Editors and `help()` show it.

## 9. Modules

Every `.py` file is a module. Suppose `money.py` holds `parse_amount` and `format_cents`. Another file in the same folder can use them in two ways:

```python
import money
from money import format_cents

money.parse_amount("12.50")
format_cents(1250)
```

The first keeps the module's name in front, so the reader sees where the function comes from. The second is shorter. Avoid `from money import *`, which brings in every name and hides where each one came from.

### What `import` does

On the first import, Python finds the file, **runs it from top to bottom**, and keeps the finished module. Later imports get the module that is already there. The file does not run again.

Running the file is what makes the functions exist, because `def` is a statement. But everything else at the outer level runs too. If `money.py` ends with `print(parse_amount("9.99"))`, everybody who imports it sees that line.

That is the reason for the lines at the end of our scripts:

```python
if __name__ == "__main__":
    main()
```

Python gives every module a name in `__name__`. For an imported file it is the file's name, `"money"`. For the file you started, it is `"__main__"`. So this block runs when you start the file, and not when somebody imports it. Now one file can be both a program and a toolbox, and tests can import it safely.

### Where Python looks

After its built-in modules, Python looks in the folder of the script you started, then in the standard library and the installed packages. So a file of yours called `random.py` is found before Python's own. If a well-known module suddenly lacks a function, look for a file with its name in your folder.

### Going in a circle

```python
# report.py
from money import format_cents
CURRENCY_WIDTH = 8

# money.py
from report import CURRENCY_WIDTH
def format_cents(cents):
    ...
```

A third file says `import report`. Follow it line by line:

1. Python starts to run `report.py`. Its first line needs `money`.
2. Python starts to run `money.py`. Its first line needs `CURRENCY_WIDTH` from `report`.
3. `report` has been started, so Python does not start it again. But it is still at its first line, and `CURRENCY_WIDTH` does not exist yet. Python stops with an `ImportError`.

The files are fine one by one. The circle is the problem, and it usually shows that something is in the wrong place. Move the shared part, here the width, to where it is used, or into a third module that imports neither. The arrows between your files should all point one way.

## 10. The experiment: does a function behave?

Since functions are values, we can write a function that examines others. `check` in the script calls a function twice with equal data and asks two questions. Are the answers the same? Is the argument unchanged?

It tries three versions of `totals`: ours, one that takes the entries out of the list while it counts, and one that keeps its sums in a global dict. All three give the right totals the first time, so a quick look at one result tells you nothing.

> Run it yourself: `uv run code/functions_lab.py`

Before you run it, write down for each version what the two answers should be. Then compare. A "no" to the first question means that something outside the function has changed between the calls. A "no" to the second means that the caller's data was altered. Either one tells you what to look for in the code. Part 2 of the output shows the shared default at work. Look at `__defaults__`, which is where Python keeps the stored list.

If a function passes both questions, it is **not** proven to be pure. One that reads today's date passes now and gives another answer tomorrow. The check finds some mistakes and misses others.

Then run `uv run --directory code python -c "import functions_lab"` in the same folder. It imports the file and does nothing else. If you see a report, something is running at the outer level that belongs in `main`.

## 11. Where it breaks

- **`TypeError: missing 1 required positional argument`** and its relatives mean that the call does not fit the `def` line. Compare the two.
- **You wrote `total = compute` without brackets.** Now `total` is the function and not its result. Printing it shows the word "function".
- **A function calls itself and never stops.** Each call adds a frame, and Python ends it with a `RecursionError` when the pile gets too high.

## Exercises

**1. Predict.** What do `a`, `b` and `c` hold at the end?

```python
def f(items, n):
    items.append(n)
    n = n + 1
    items = []
    return n

a = [1]
b = 5
c = f(a, b)
```

<details>
<summary>Answer</summary>

`a` is `[1, 5]`, because `append` changed the shared list. The later `items = []` only moves the local label. `b` is still 5, because `n = n + 1` moves the local label too. `c` is 6.
</details>

**2. Change.** Give `totals` an optional, keyword-only parameter `month`, for example `"2026-03"`. Without it, all entries count.

<details>
<summary>Answer</summary>

```python
def totals(entries, *, month=None):
    result = {}
    for day, category, cents, note in entries:
        if month is None or day.startswith(month):
            result[category] = result.get(category, 0) + cents
    return result
```

`None` means "nobody asked", and existing calls work as before. Short-circuiting protects `startswith` from getting `None`.
</details>

**3. Fix.** This should give the average amount in whole cents. Find three problems.

```python
total = 0

def average(amounts):
    for amount in amounts:
        total = total + amount
    print(total // len(amounts))
```

<details>
<summary>Answer</summary>

`total` is assigned in the function, so it is local and has no value at first: `UnboundLocalError`. The function prints and returns `None`. And an empty list means dividing by zero.

```python
def average(amounts):
    if not amounts:
        return None
    return sum(amounts) // len(amounts)
```

`None` for "no answer" is one choice. Stopping with an error is another, and lesson 1.7 shows how. Returning 0 would be a lie.
</details>

**4. Write.** Write `largest_by(items, score)`, which gives back the item with the highest score. `score` is a function. Use it to find the most expensive entry, then the one with the longest note. Do not use `max`.

<details>
<summary>Answer</summary>

```python
def largest_by(items, score):
    best = items[0]
    for item in items:
        if score(item) > score(best):
            best = item
    return best

largest_by(entries, lambda entry: entry[2])
largest_by(entries, lambda entry: len(entry[3]))
```

This is the loop from 1.4 with one part left open. The first call finds the electricity bill of 6400. In Python you would write `max(entries, key=...)`, which works in the same way.
</details>

**5. Explain.** What does each call give back, and why?

```python
def remember(n, seen={}):
    seen[n] = seen.get(n, 0) + 1
    return seen[n]

remember(7)
remember(7)
remember(7, {})
remember(7)
```

<details>
<summary>Answer</summary>

1, 2, 1, 3. The first two calls share the stored dict. The third brings its own empty dict, so it starts again and leaves the stored one alone. The fourth goes back to the stored dict, where 7 has the count 2.
</details>

**6. Design.** A function `monthly_report(path)` opens a file, reads the lines, adds them up, prints the result and saves it to a second file. How would you cut it, and what do you gain?

<details>
<summary>Answer</summary>

Keep reading, printing and saving in `main`. Put the rest into pure functions: lines to entries, entries to totals, totals to text. Then you can check the sums with a list typed by hand, without any file. You can print without saving. And if the file format changes, only the function that takes lines apart must change.
</details>

## Check yourself

<details>
<summary>When does Python work out a default value?</summary>

Once, when `def` runs. Every call that uses the default gets the same object.
</details>

<details>
<summary>A function gets a list as an argument. When does the caller see a change?</summary>

When the function changes the list itself, for example with `append`. If it only puts its own name on another object, the caller sees nothing.
</details>

<details>
<summary>What is <code>__name__</code> for, and why test it?</summary>

It holds `"__main__"` in the file you started and the module's name in an imported file. The test keeps the program part from running during an import.
</details>

## Summary

- Write a piece of code once and give it a name. Then there is one place to repair.
- Each call gets a new frame. Arguments are labels on the caller's objects, not copies.
- A default is made once. Use `None` and build lists inside.
- Return results, and print only in `main`.
- `import` runs a file once. Keep imports pointing one way.

**Next: [1.7 Errors and Debugging](07-errors-and-debugging.md).** Our `parse_amount` believes everything it is given. We will teach it to refuse, and learn what to do when a program stops.

## Further reading

- [Python tutorial: more on defining functions](https://docs.python.org/3/tutorial/controlflow.html#more-on-defining-functions). Defaults, keywords and stars.
- [Python tutorial: modules](https://docs.python.org/3/tutorial/modules.html). How `import` finds and runs a file.
- [Programming FAQ](https://docs.python.org/3/faq/programming.html). Short answers on local names, shared defaults and imports in a circle.
