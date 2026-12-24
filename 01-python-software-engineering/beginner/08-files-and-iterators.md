# 1.8 Files, One Line at a Time

When a program ends, everything it held in memory is gone. What must survive goes into a file. Reading one looks easy: open it, take the text, done. That works until the file is too big, or a note contains a comma, or the program dies halfway through saving.

By the end you will be able to:

- find, open, read and write files without surprises about folders and letters
- read CSV and JSON with the right tools
- save a file so that a crash cannot leave half of it
- explain what a `for` loop really does, and write your own source of items with `yield`
- process a file that is larger than your memory

**You need:** lessons [1.3](03-text.md), [1.5](05-collections.md), [1.6](06-functions-and-modules.md) and [1.7](07-errors-and-debugging.md). **Time:** about 3 hours with the lab.

The code is in [`code/files_lab.py`](../code/files_lab.py).

## 1. The problem

You want to know how many lines a log file has:

```python
text = open("server.log").read()
print(len(text.splitlines()))
```

`read()` copies the whole file into memory as one text. `splitlines` then builds a list with a second copy, cut into pieces. For a small file, nobody notices.

Now do the sum for a big one. The line `2026-03-01,food,12.50,groceries` has 31 characters. With the invisible newline at the end it is 32 bytes. Ten million such lines are 320 million bytes on disk, about 320 MB. In memory it is more, because each piece is a separate text object with its own bookkeeping, and the list holds a reference to each. If that passes what the machine has, the program becomes very slow or is killed.

Counting needs one line at a time and one integer:

```python
count = 0
with open("server.log", encoding="utf-8") as file:
    for line in file:
        count = count + 1
```

This program needs about the same memory for ten lines as for ten billion. The rest of the lesson explains why, and how to write your own functions that behave like this.

## 2. Where is the file?

A **path** is the address of a file. The `pathlib` module makes paths into objects, which you join with `/`:

```python
from pathlib import Path

folder = Path("data")
path = folder / "2026" / "spending.csv"
```

This makes an address. It does not make a file, and does not check that one is there. `path.exists()` asks the disk. `path.name` is `spending.csv`, `path.suffix` is `.csv` and `path.parent` is the folder. `folder.glob("*.csv")` finds all files that match a pattern.

A path that does not start at the top of the disk is **relative**. Relative to what? To the **current folder**: the one your terminal was in when you started the program. It is *not* the folder that holds the script. That is why a program can work when you start it in one place and raise `FileNotFoundError` in another.

When that happens, ask Python where it is looking:

```python
print(Path.cwd())                 # the current folder
print(Path("data").resolve())     # the full address that will be used
```

If a file belongs to the script itself, start from the script: `Path(__file__).resolve().parent / "example.csv"`. The name `__file__` holds the path of the file that is running. If the file belongs to the user, take the path from the user.

## 3. Opening, reading, writing

A disk stores bytes, not letters. `open` asks the operating system for the file, and gives you a **file object**. It holds three things: a connection to the file, a position that says how far you have read, and a small piece of memory called a **buffer**. Python fetches a block of bytes into the buffer, decodes it, and hands you lines from there. So reading a line does not mean a trip to the disk each time.

```python
with open("notes.txt", encoding="utf-8") as file:
    for line in file:
        print(line.rstrip("\n"))
```

**Always give the encoding.** Lesson 1.3 showed that `é` is two bytes in UTF-8. Before Python 3.15, `open` without an encoding used a setting of the machine, so the same program could read `é` correctly on one computer and wrongly on another. [Since 3.15 the default is UTF-8](https://docs.python.org/3/library/functions.html#open) (checked on 23 December 2026). Writing it out is right on every version.

**The mode says what you want to do.**

| Mode | Meaning | If the file exists | If it does not |
|---|---|---|---|
| `"r"` | read (the default) | read it | `FileNotFoundError` |
| `"w"` | write | **emptied at once** | created |
| `"a"` | append | added at the end | created |
| `"x"` | create | `FileExistsError` | created |

Look at the second row again. `"w"` empties the file when it is *opened*, before you write anything. If your program then fails, the old data is already gone. Section 6 repairs this.

`file.write(text)` adds no newline. If you want one, write `"\n"`.

### What `with` does

Text you write goes to the buffer first. It reaches the file when the buffer is full or when the file is closed. The number of files a program may have open is limited too. So every file must be closed, also when an error happens in between. You could write that with `finally`:

```python
file = open("notes.txt", "a", encoding="utf-8")
try:
    file.write("one more line\n")
finally:
    file.close()
```

`with open(...) as file:` does the same in less space. When the block ends, for whatever reason, the file is closed. Use it every time.

## 4. CSV: when a comma is not a separator

**CSV** means comma-separated values: one record per line, with commas between the fields. Our example data has this line:

```text
2026-03-08,food,21.30,"bread, milk"
```

`line.split(",")` cuts it into five pieces, because it does not know that the last comma is inside a note. The rule of the format is that commas between double quotes are ordinary text. To follow the rule, you must read letter by letter and remember one thing: am I inside quotes?

| You read | Inside quotes? | What happens |
|---|---|---|
| `21.30` | no | collected |
| `,` | no | the field ends |
| `"` | becomes yes | not part of the text |
| `bread` | yes | collected |
| `,` | yes | **collected like any letter** |
| ` milk` | yes | collected |
| `"` | becomes no | not part of the text |

That gives four fields, as it should. The `csv` module does this, along with harder cases such as a double quote inside a note, which is written twice:

```python
import csv

with open("spending.csv", encoding="utf-8", newline="") as file:
    for row in csv.reader(file):
        print(row)
```

Each `row` is a list of texts. Nothing is turned into a number for you, and that is good: `int` or `float` might be the wrong choice.

Why `newline=""`? Because line endings differ between systems, and a newline may even be *inside* a quoted note. The setting tells `open` to leave them alone, and `csv` handles them. Use it for reading and writing.

To write, use `csv.writer(file).writerow([...])`. It adds quotes only where they are needed. Never build CSV lines with an f-string: the first note with a comma breaks your file.

**Two traps from real files**

- A note that begins with a double quote and never closes it swallows the following lines, up to the next double quote or the end of the file. The rows go missing with no error. `csv.reader(file, strict=True)` raises an error if the file ends inside quotes.
- Some spreadsheet programs put an invisible mark at the start of a UTF-8 file. The first field then begins with `\ufeff`, and the first date does not parse. `repr` shows the mark. Open such a file with `encoding="utf-8-sig"`, which removes it if it is there.

## 5. JSON: data with a shape

CSV is good for many records with the same fields. For settings or nested data, use **JSON**, a text format for dicts, lists, texts, numbers, `true`, `false` and `null`.

```python
import json

with open("totals.json", "w", encoding="utf-8") as file:
    json.dump({"food": 4500, "café": 380}, file, ensure_ascii=False, indent=2)

with open("totals.json", encoding="utf-8") as file:
    totals = json.load(file)
```

`dump` and `load` work with files. `dumps` and `loads`, with an `s`, work with texts. `ensure_ascii=False` keeps `é` readable instead of turning it into a code.

JSON knows fewer types than Python, so a round trip can change your data:

| You save | You get back |
|---|---|
| a tuple `(1, 2)` | a list `[1, 2]` |
| a dict with the key `3` | a dict with the key `"3"` |
| a date | nothing: `TypeError` when saving |
| a set | nothing: `TypeError` when saving |

Save a date as text with `day.isoformat()`, and save money as whole cents. If the text is not valid JSON, `json.load` raises `JSONDecodeError`, a kind of `ValueError`, with the line and column in its message.

A single JSON document is normally read whole. For many records, people often write one small JSON object per line, so that the file can be read line by line.

## 6. Save without risk

Suppose your totals are in `totals.json`, and you save new ones with mode `"w"`. The file is emptied, then filled. If the power fails, the disk is full, or `json.dump` meets a date in between, you have neither the old totals nor the new ones.

The repair is an old trick. Write to a **second** file. When it is complete, give it the name of the first:

```python
def save_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)
```

Walk through the ways it can fail:

- **It fails while writing.** The `.tmp` file is broken. The real file was never touched.
- **It fails just before `replace`.** The same.
- **`replace` succeeds.** The name now points to the new file. On macOS and Linux this step is **atomic**: another program sees the old file or the new one, never a mixture.

`flush` empties Python's buffer, and `fsync` asks the system to put the bytes on the disk before the name changes. The temporary file is in the same folder on purpose. A rename only changes an entry in a folder's list, and that [may fail between two different disks](https://docs.python.org/3/library/os.html#os.replace).

This protects against half-written files. It does not protect against two programs saving at the same moment: the last one wins, and the other's changes are lost.

## 7. What a `for` loop really does

A `for` loop works on lists, texts, dicts and files. It does not know any of them. It uses a simple agreement:

- `iter(thing)` gives an **iterator**, an object that remembers a position.
- `next(iterator)` gives the next item and moves on. When nothing is left, it raises `StopIteration`.

So this loop

```python
for line in file:
    print(line)
```

is the same as this one:

```python
iterator = iter(file)
while True:
    try:
        line = next(iterator)
    except StopIteration:
        break
    print(line)
```

An exception is used here as an ordinary signal: "no more". You never see it, because `for` catches it.

**By hand.** A file has three lines: `food`, `fun` and `home`. With their newlines they take 5, 4 and 5 bytes.

| Call | What comes back | Bytes used up so far |
|---|---|---|
| `iter(file)` | the file itself | 0 |
| `next` | `"food\n"` | 5 |
| `next` | `"fun\n"` | 9 |
| `next` | `"home\n"` | 14 |
| `next` | raises `StopIteration` | 14 |

Three lines need four calls to `next`. Only one line at a time has a name. When `line` moves to the next text, nothing refers to the old one, and its memory can be used again. That is why counting ten billion lines needs no more memory than counting ten.

The table shows one more thing. A list can be looped over again and again, because `iter(a_list)` makes a **new** iterator each time, starting at the front. `iter(file)` returns the file itself, with its position. After one loop the position is at the end, and a second loop gets nothing.

## 8. `yield`: write your own iterator

We want `for entry in read_entries(path)`, with one parsed entry at a time. A normal function cannot do that. `return` ends the function and its frame is gone. So it would have to collect everything in a list first.

With `yield`, a function hands over a value and **pauses**. Its frame stays in memory with all its names, and the next call to `next` continues on the line after the `yield`. Such a function is called a **generator**.

```python
def count_down(n):
    print("start")
    while n > 0:
        yield n
        n = n - 1
    print("end")
```

Follow `it = count_down(2)` step by step:

| You write | What runs inside | You receive |
|---|---|---|
| `it = count_down(2)` | **nothing** | a generator object |
| `next(it)` | prints "start", reaches `yield` | 2 |
| `next(it)` | `n` becomes 1, reaches `yield` | 1 |
| `next(it)` | `n` becomes 0, the loop ends, prints "end" | `StopIteration` |

The first row surprises people. Calling a generator function does not run it. The work starts when somebody asks for the first item. We call that **lazy**.

### Build `read_entries`

`parse_row` turns a list of texts into `(day, category, cents, note)` and raises `ValueError` if something is wrong. Read it in the script. The reader around it is:

```python
def read_entries(path):
    with open(path, encoding="utf-8", newline="") as file:
        rows = csv.reader(file)
        for row in rows:
            if not row:
                continue
            try:
                entry = parse_row(row)
            except ValueError as error:
                raise BadLine(f"{path}, line {rows.line_num}: {error}") from error
            yield entry
```

Four decisions are hidden in these lines:

- An empty line gives an empty list, and we skip it.
- `rows.line_num` counts lines of the file, not records. It stays right even when a note contains a newline.
- `parse_row` does not know the line number. This function does, so it adds it, as in lesson 1.7.
- The `yield` is outside the `try`, so that the `try` covers only the line that may fail.

### Join the stages

A generator can read from another generator:

```python
def only_month(entries, month):
    for entry in entries:
        if entry[0].isoformat().startswith(month):
            yield entry

march = totals(only_month(read_entries("spending.csv"), "2026-03"))
```

![Each stage asks the one before it for a single item](../images/lazy-reading.svg)

`totals` loops, so it asks `only_month` for one entry. That asks `read_entries`, which reads one row. The entry travels back, is added, and is forgotten. The stages do not run one after another over the whole file. They take turns, one entry at a time. In memory there is one row, one entry, a buffer, and a dict with as many keys as there are categories.

For small steps there is a short form, the **generator expression**. It is a list comprehension with round brackets: `sum(entry[2] for entry in read_entries(path))` adds all cents without building a list.

## 9. Lab: list against generator

**What is compared.** Three ways to get the same totals:

1. `with_list` puts all entries in a list, then adds.
2. `with_generator` adds them as they come.
3. `with_sorting` sorts the entries by amount first, starting from the generator.

**On what.** Files of 50,000, 100,000 and 200,000 lines, which the script writes to a temporary folder. The sizes double, because the *growth* tells you more than any single number.

**The score.** The peak: the most memory in use at any moment. [`tracemalloc`](https://docs.python.org/3/library/tracemalloc.html) records memory that Python asks for while it is switched on. The script switches it on before each way and off after it, so that one way cannot affect the next. It does not count memory that the operating system uses to keep file contents at hand.

**How it stays honest.** All three must give the same totals, or the script stops. Time is measured in a separate run, because recording every request for memory slows the program down.

> Run it yourself: `uv run code/files_lab.py`

How to read it:

- **Look down one column of peaks as the file doubles.** If a way keeps everything, its peak should roughly double too. If it keeps one entry at a time, its peak should hardly move.
- **Compare the list's peak with the size on disk.** This shows what it costs to turn plain bytes into Python objects.
- **Look at the third way.** It starts from a generator, but `sorted` cannot give its first result before it has seen the last item. It must keep everything. A generator at the start does not help if a later step collects.
- **Look at the times.** If the generator is not faster, that is no failure. Both ways parse every line. Its promise is less memory.

So a list is the better choice when the data is small and you need it more than once. A generator is better when the data is large or you pass over it once.

## 10. Where this goes wrong

**A generator works once.**

```python
entries = read_entries("spending.csv")
total = sum(entry[2] for entry in entries)
count = sum(1 for entry in entries)
```

`total` is right and `count` is 0. The first line of adding used everything up, and an empty generator is not an error. Do both in one loop, call `read_entries` again, or make a list on purpose.

**The file closes before the reader is done.**

```python
def lines_of(path):
    with open(path, encoding="utf-8") as file:
        return (line.strip() for line in file)
```

`return` leaves the `with` block, so the file is closed. The generator expression has read nothing yet. The first `next` fails with a `ValueError` about a closed file. With `yield` inside the `with`, the function is paused *inside* the block and the file stays open.

**The error comes later than the call.** `entries = read_entries("missing.csv")` raises nothing. The `FileNotFoundError` comes when the loop starts. A `try` around the call alone catches nothing. It must also cover the loop.

**Half the work is done when a bad line appears.** If your loop writes results as it goes and line 900 is bad, 899 results are already written. Either check the whole file first, or write to a temporary file and rename it at the end.

## Exercises

**1. Predict.** What is printed, and in which order? Then run it.

```python
def numbers():
    print("a")
    yield 1
    print("b")
    yield 2

source = numbers()
print("c")
print(next(source))
print("d")
```

**2. Change.** `only_month` reads to the end of the file even when the file is sorted by date and March is long past. Write `only_month_sorted`, which stops early. What happens if the file is not sorted?

**3. Repair.** This should remove empty lines from a file. What does it do instead, and how do you repair it?

```python
def remove_empty(path):
    with open(path, encoding="utf-8") as old, open(path, "w", encoding="utf-8") as new:
        for line in old:
            if line.strip():
                new.write(line)
```

**4. Write.** Write a generator `in_groups(items, size)` that gives lists of `size` items, and a shorter last list if some are left. It must work on a generator.

**5. Explain.** Which of these can you work out in one pass with small memory: the sum, the largest amount, the mean, the median, the number of different notes? Say what must be kept for each.

<details>
<summary>Answers</summary>

**1.** First "c", because calling `numbers()` runs nothing. Then "a", then 1, then "d". The letter "b" is never printed, because nobody asks for a second item.

**2.**

```python
def only_month_sorted(entries, month):
    for entry in entries:
        current = entry[0].isoformat()[:7]
        if current > month:
            return
        if current == month:
            yield entry
```

`return` in a generator means "no more items". Comparing texts works here because year and month have a fixed width with leading zeros. If the file is not sorted, entries after the first later month are lost with no error. So use it only when something guarantees the order.

**3.** Opening with `"w"` empties the file at once. The first read finds nothing, and everything is lost. Write to a second file and rename it:

```python
def remove_empty(path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(path, encoding="utf-8") as old, open(temporary, "w", encoding="utf-8") as new:
        for line in old:
            if line.strip():
                new.write(line)
    temporary.replace(path)
```

**4.**

```python
def in_groups(items, size):
    group = []
    for item in items:
        group.append(item)
        if len(group) == size:
            yield group
            group = []
    if group:
        yield group
```

`group = []` makes a new list. With `group.clear()` the caller's list would be emptied too, because both names refer to the same object. For 7 items and size 3, the lists have 3, 3 and 1 items.

**5.** Sum: one number. Largest: one number. Mean: two numbers, the sum and the count. Median: in general you must keep all amounts, because any of them may turn out to be in the middle. (If amounts are whole cents in a small range, you can keep a count per amount instead.) Different notes: a set of all notes seen, which is small if notes repeat and as large as the data if they do not.
</details>

## Check yourself

<details>
<summary>Your program finds its file on your machine, but not when a colleague starts it. What do you check first?</summary>

The current folder. A relative path starts there, not at the script. Print `Path("...").resolve()`.
</details>

<details>
<summary>When does the code in a generator function start to run?</summary>

At the first `next`, which is usually the first pass of a `for` loop. Not at the call.
</details>

<details>
<summary>Why write to a temporary file in the same folder?</summary>

The old file stays whole until the new one is complete, and a rename within one disk is a single step.
</details>

## Summary

- A relative path starts at the current folder. Give the encoding, and use `with`.
- `"w"` empties the file when it is opened. For anything you cannot lose, write a second file and rename it.
- Use `csv` and `json`, never `split` and f-strings. JSON turns tuples into lists and keys into text.
- A `for` loop calls `iter` once and `next` until `StopIteration`. A generator pauses at `yield` with its frame kept.
- Lazy reading saves memory only if no later step collects everything.

**Next: [1.9 Project 1: Spendlog, the Script](09-project-spendlog-script.md).** You have all the parts now: text, collections, functions, errors and files. You put them together into a program that someone else could use.

## Further reading

- [`csv`](https://docs.python.org/3/library/csv.html) and [`json`](https://docs.python.org/3/library/json.html) in the Python documentation. Read the tables of what is converted to what.
- [Python tutorial: Iterators and Generators](https://docs.python.org/3/tutorial/classes.html#iterators). It also shows how to write an iterator as a class, which you can read after lesson 1.10.
