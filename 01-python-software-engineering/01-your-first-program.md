# 1.1 Your First Program

This lesson assumes that you have never written a program. You will install Python, write a short program that does a real job, and learn what the computer does with it, step by step. If you know what the machine does with your file, you can work out why it went wrong instead of guessing.

By the end you will be able to:

- install Python and run a program from the terminal
- say what is on disk and what is in memory while a program runs
- follow a program by hand, line by line, before you run it
- tell apart three kinds of mistake by when they show up

**You need:** a computer with macOS, Linux or Windows, and permission to install software. **Time:** about 2 hours, including the setup.

## 1. The problem

Someone writes down what they spend: groceries 12.50, bus 3.00, lunch 4.80, electricity 64.00, bread and milk 21.30, bus 3.00, cinema 15.00, lunch 6.40. Each month they add it all up by hand.

Eight numbers are not hard to add. But every step is a chance to slip: skip a line, or type 21.30 as 23.10. The result looks just as believable when it is wrong. A calculator adds correctly, but it forgets what you typed, so when the total looks odd there is nothing to check.

What we want is to write the steps down **once**, in a form that a machine can follow exactly. Then we can read them again, correct one number, and repeat the whole job. Such steps are a **program**.

These eight purchases stay with us. By the end of the course they feed a program called Spendlog, with tests, a history and its own web service. Today it is one small file.

## 2. What the parts are

- **Disk** is where files live. A file is still there after you switch the computer off.
- **Memory** is where a running program keeps the things it is working on. It is fast. When the program ends, its memory is given back and what was in it is gone.
- **Python** is two things with one name. It is a language, meaning a set of rules for writing steps. It is also a program on your disk that reads such steps and carries them out. That program is called the **interpreter**.
- A **script** is a plain text file with steps written in Python. Its name ends in `.py`.

So a script does nothing by itself. It is like a recipe on paper, and the interpreter is the cook. When we say "run the script", we mean: start the interpreter and tell it which file to read.

## 3. Install Python

We use one way for the whole course: a small tool called **uv**. It downloads Python for you, and later it will manage the extra packages that your programs need (lesson 1.18, [Packages and environments](18-packages-and-environments.md)).

First open a **terminal**, a window where you type commands as text instead of clicking. On macOS and most Linux systems, open the app called Terminal. On Windows, open PowerShell.

Now install uv with the command for your system.

macOS and Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Both commands download a small installer from the makers of uv and run it, so you are trusting that website with your computer. Check that the address matches the one in the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/) (checked on 23 December 2026).

Close the terminal and open a new one, so that it learns where uv is. Then:

```bash
uv --version
uv python install
uv run python --version
```

The second line downloads the newest Python. The third shows its version, which must be 3.12 or higher.

If the first line says that the command is not found, the terminal does not know where uv was put. The usual reason is that you did not open a **new** terminal after installing.

## 4. Talk to Python: the REPL

Type this in the terminal:

```bash
uv run python
```

You now see `>>>`. This sign is called a **prompt**. It means that Python is waiting for you. Type one line, press Enter, and Python answers. Try these, one at a time:

```python
1250 + 300
"bus"
"bus" + "stop"
```

This way of working is called the **REPL**: read, evaluate, print, loop. Python *reads* your line, *evaluates* it (works out its value), *prints* that value, and goes back to the start. Text goes between quotes, so that Python does not mistake it for an instruction. With numbers, `+` adds. With two pieces of text, it joins them.

To leave, type `exit()` and press Enter.

Everything you typed lived in the memory of that one running Python. When you leave, it is gone. To keep our purchases we need a file.

**Watch which prompt you are at.** The terminal understands commands such as `uv run`. The REPL understands Python. If you type `uv run python` after `>>>`, Python complains, because that is not Python.

## 5. Write a file

You need an **editor**, a program for writing plain text. A word processor will not do: it stores fonts along with your text and changes your quote marks. [Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial) is a common free choice.

Make a folder for your work. In the terminal:

```bash
mkdir spending
cd spending
pwd
```

`mkdir` makes a new folder, `cd` moves into it, and `pwd` prints the folder you are in now. All three also work in PowerShell. A terminal is always "in" some folder, and looks there when you give it only a file name. More in lesson 1.13 ([The shell](13-the-shell.md)).

Now open the `spending` folder in your editor, make a file named `first.py`, and type this. Type it rather than pasting it, because you learn from the mistakes your fingers make.

```python
total = 0
total = total + 1250
total = total + 300
lunch = 480
total = total + lunch
print(total)
```

Save the file. Then run it:

```bash
uv run first.py
```

uv finds Python and hands it the file. Books often use the shorter `python first.py`. It does the same job, with whichever Python your terminal finds first.

**A name.** The line `lunch = 480` is an order: work out the right side, then let the name on the left stand for the result. Read `=` as "now stands for". That is why `total = total + 1250` makes sense, although it would be nonsense in maths. The right side is worked out first, with the old total. Then the name `total` is moved to the new number.

**`print`.** In the REPL, each value is shown to you without asking. A script shows nothing unless you tell it to. `print(...)` writes what is between the brackets to the screen. If you forget it, the program does its work and you see nothing.

## 6. Be the computer

Before you trust a program, follow it with a pencil. After each line, write down what each name stands for.

| After line | `total` | `lunch` |
|---|---|---|
| 1 `total = 0` | 0 | none yet |
| 2 `total = total + 1250` | 1250 | none yet |
| 3 `total = total + 300` | 1550 | none yet |
| 4 `lunch = 480` | 1550 | 480 |
| 5 `total = total + lunch` | 2030 | 480 |

On line 5, Python looks up `total` (1550) and `lunch` (480) and adds them. Only then does it change what `total` stands for. `lunch` was read, not used up, so it still stands for 480.

This is called a **trace table**. Experienced programmers do the same in their heads, and on paper when a bug is hard. When the program and your table disagree, you can find the line where they part.

### A program is not a spreadsheet

Now trace this one before you read on:

```python
bus = 300
two_trips = bus + bus
bus = 500
print(two_trips)
```

| After line | `bus` | `two_trips` |
|---|---|---|
| 1 | 300 | none yet |
| 2 | 300 | 600 |
| 3 | 500 | 600 |

`two_trips` is still 600. In a spreadsheet, changing one cell updates every cell that depends on it. In Python, line 2 was carried out once, with the value that `bus` had at that moment. Python stored the result 600, not the recipe "bus plus bus". If you want a new answer, the line has to run again.

So the **order of lines** matters. Move line 3 above line 2 and `two_trips` is 1000.

## 7. What Python does with your file

You typed `uv run first.py`. This is what follows:

1. Python opens the file and reads the text from disk into memory.
2. It checks the **whole** file against the rules of the language: are the brackets closed, are the quotes paired, does each line have a legal shape? This is the **syntax** check. Nothing has been carried out so far.
3. If the check passes, it translates the text into a list of simple steps called **bytecode**, and keeps that in memory. You never have to look at it.
4. It carries out the steps from top to bottom. Names are created in memory as their lines are reached.
5. At the end, the program stops and its memory is given back. The file on disk has not changed.

Step 2 comes before step 4, and this has an effect that you can see. Make two files. In the first, `broken_shape.py`, the closing bracket on the last line is missing:

```python
print("start")
total = 1250
print(total
```

In the second, `broken_name.py`, every line has a legal shape, but the last name is misspelled:

```python
print("start")
total = 1250
print(totl)
```

In which one will you see the word "start"? Decide before you run them.

> Run it yourself: `uv run broken_shape.py`, then `uv run broken_name.py`

In the first file, the mistake is on line 3, but it stops line 1 from running too, because the shape of the whole file is checked first. In the second file, `totl` could be a perfectly good name. Only when Python reaches line 3 and looks it up does it find nothing there. By then, lines 1 and 2 have already been carried out.

### Three kinds of mistake

| Kind | When it shows up | Example |
|---|---|---|
| Syntax error | Before anything runs | A missing bracket or quote |
| Error while running | When Python reaches the line | A misspelled name; adding a number to text |
| Wrong result, no error | Maybe never | You typed 23.10 instead of 21.30 |

They get worse down the table. After a syntax error, nothing has happened yet. An error while running may come after half the work is done. A wrong result with no message is the dangerous one. Python did what you wrote, not what you meant.

### Read the last line first

When Python stops, it prints several lines. Start at the **last** line. It holds the type of the error, such as `SyntaxError` or `NameError`, and a short explanation. The lines above it say which file and which line number.

For a syntax error, the line number tells you where Python **noticed** the problem. The cause can be earlier. If you forget to close a bracket on line 2, Python goes on reading, because brackets may stretch over several lines, and it may only give up later. If the line it names looks fine, look above it. More on errors in lesson 1.7 ([Errors and debugging](07-errors-and-debugging.md)).

## 8. Build it: the eight purchases

Now the real job. We write every amount in **whole cents**, so 12.50 becomes 1250. Python can work with numbers like 12.50 too, but for many amounts it stores them very slightly wrong, as the next lesson shows. Whole numbers are always exact.

Do the sum by hand first, so that you know what is right:

| Purchase | Cents | Total so far |
|---|---|---|
| groceries | 1250 | 1250 |
| bus | 300 | 1550 |
| lunch | 480 | 2030 |
| electricity | 6400 | 8430 |
| bread and milk | 2130 | 10560 |
| bus | 300 | 10860 |
| cinema | 1500 | 12360 |
| lunch | 640 | 13000 |

13000 cents is 130.00. Here is the program:

```python
groceries = 1250
bus_monday = 300
lunch_monday = 480
electricity = 6400
bread_and_milk = 2130
bus_next_week = 300
cinema = 1500
lunch_friday = 640

total = 0
total = total + groceries
total = total + bus_monday
total = total + lunch_monday
total = total + electricity
total = total + bread_and_milk
total = total + bus_next_week
total = total + cinema
total = total + lunch_friday

print("Total in cents:", total)
```

Notice:

- **Each amount has a name.** `print(1250 + 300 + ...)` would be shorter, but a wrong number in it is hard to spot. `electricity = 6400` can be checked against the bill.
- **The rules for names.** A name may hold letters, digits and `_`. It may not start with a digit and may not contain a space. Capital letters count: `Total` and `total` are two different names.
- **`total = 0` comes first.** The next line reads the old total, so there must be one. Without it, Python stops with a `NameError`.
- **`print` can take several things**, with commas between them. It writes them on one line.

The finished version is in [`code/first_program.py`](code/first_program.py). It has two additions. The text between three double quotes at the top is a note for the reader. The line `if __name__ == "__main__":` means "do the following when this file is run directly", and the lines below it are moved in by four spaces to show that they belong to it. Every script in this course has that line, and lesson 1.6 ([Functions and modules](06-functions-and-modules.md)) explains why.

> Run it yourself: from the course's `code/` folder, `uv run first_program.py`

Compare the number with the last row of the table. If they agree, two separate calculations gave the same answer. If they differ, either one may be wrong. Print `total` after each step and find the first row where the table and the program part ways. The mistake is in that row.

### Now change it

Suppose the electricity bill was really 46.00. Change `6400` to `4600`, save, and run it again. The new total should be lower by exactly 1800, because that is the difference between the two amounts. Say what you expect *before* you run it. A change whose effect you predicted is a small test. A change that you only look at afterwards nearly always "looks right".

A line that starts with `#` is a **comment**: a note for people, which Python skips. Use it for the reason behind a line, such as `# fare went up in March`. Do not repeat what the code already says.

## 9. Script, REPL or notebook?

You will also hear about **notebooks**. A notebook is a document cut into blocks called cells. You run one cell at a time and see its result below it. It has a trap: all cells share one memory, and you can run them in **any order**. You may change or delete a cell while the names it created live on. The page then shows steps that no longer produce the results on it. Restart and run everything from the top before you trust it.

Use the REPL for a question that takes one or two lines, a notebook for exploring data, and a script for anything you want to run again or give to somebody. A script starts with empty memory and runs from the top, so what you read is what happens.

## 10. Where it breaks

**Smart quotes.** Python wants straight quotes: `"start"`. Word processors, chat programs and some web pages turn them into curly ones: `“start”`. To Python these are different characters. You get a syntax error on a line that looks fine. Delete the quotes and type them again in your code editor.

**The wrong folder.** You run `uv run first.py` and are told that there is no such file, although you can see it in your editor. The terminal is in another folder. Type `pwd` to see where you are and `ls` to see which files are there, then `cd` to the right place. Check the name as well: a file that you see as `first.py` may really be `first.py.txt`, because some systems hide the ending.

**A file named `random.py`.** Python comes with many ready-made files of code called **modules**. One is named `random` and picks random numbers. A program asks for it with the line `import random`. Python looks in the folder of your script **first**, so a file of your own named `random.py` is found instead of the real one. Then the program fails, complaining that `random` lacks something it should have. Rename your file. Avoid `email.py` and `string.py` too.

**You forgot to save.** You fix the mistake, run it again, and get the same error. Python reads the file on disk, not the text in your editor window.

**Eight lines for eight purchases.** This is the real weakness of our program. 800 purchases would need 800 names and 800 additions. The amounts are also mixed into the steps, so new data means a new program. Loops (lesson 1.4) fix the first problem, and reading from a file (lesson 1.8) fixes the second.

## Exercises

**1. Predict, then run.** Make a trace table for this program. What does each name stand for at the end?

```python
a = 5
b = a + 2
a = b
b = 10
```

<details>
<summary>Answer</summary>

| After line | `a` | `b` |
|---|---|---|
| 1 | 5 | none yet |
| 2 | 5 | 7 |
| 3 | 7 | 7 |
| 4 | 7 | 10 |

At the end `a` is 7 and `b` is 10. Line 3 gives `a` the value that `b` has at that moment. The later change to `b` does not reach back. To check, add `print(a, b)` as the last line.
</details>

**2. Change a working program.** Add a ninth purchase to the program in section 8: a book for 9.95. What should the new total be? How many lines do you have to add?

<details>
<summary>Answer</summary>

9.95 is 995 cents, so the total should be 13000 + 995 = 13995, which is 139.95. You need two lines: `book = 995` with the other amounts, and `total = total + book` before the `print`. With only the first line, there is no error and the total stays 13000: the silent kind of mistake.
</details>

**3. Fix a broken one.** This program has three mistakes. For each, say what kind it is and in what order you would meet them.

```python
coffee = 350
cake = 420
total = 0
total = total + cofee
total = total + coffee
print("Total in cents:", total
```

<details>
<summary>Answer</summary>

You meet them in this order:

1. The last line lacks its closing bracket. This is a syntax error, so nothing runs at all until it is fixed.
2. `cofee` is misspelled. This is a `NameError` when Python reaches line 4.
3. After you correct the spelling, `coffee` is added twice and `cake` never. No message appears. The total is 700 and should be 350 + 420 = 770.

Repaired:

```python
coffee = 350
cake = 420
total = 0
total = total + coffee
total = total + cake
print("Total in cents:", total)
```

Python helped with the first two. Only a check by hand reveals the third.
</details>

**4. Write one from a description.** A monthly pass costs 45.00. A single trip costs 3.00. Someone makes 18 trips in a month. Write a program that works out, in cents, how much the pass saves. Multiply with `*` and subtract with `-`.

<details>
<summary>Answer</summary>

```python
pass_price = 4500
trip_price = 300
trips = 18

without_pass = trip_price * trips
saved = without_pass - pass_price
print("Saved in cents:", saved)
```

By hand: 300 × 18 = 5400, and 5400 - 4500 = 900, so the pass saves 9.00. We cannot use `pass` as a name, because Python keeps that word for itself. With `trips = 10` the answer is 3000 - 4500 = -1500: the pass costs 15.00 more than the single trips.
</details>

**5. Explain it.** A friend says: "Python ran my file up to the missing quote on line 40 and then stopped." What is wrong with that sentence? What would you see on the screen if lines 1 to 39 contain `print` lines?

<details>
<summary>Answer</summary>

Python did not run any part of the file. A missing quote breaks the shape of the text, and the shape of the whole file is checked before the first line is carried out. So none of the `print` lines shows anything. You see only the error message. If your friend did see printed text first, it was an error of the second kind.
</details>

## Check yourself

<details>
<summary>Your program finishes without an error and shows nothing. What do you check first?</summary>

Whether there is a `print`. A script shows only what it is told to show. Then check that you saved the file.
</details>

<details>
<summary>Why did we add the purchases by hand if the program does it?</summary>

To have an answer that does not come from the program. Python tells you about broken lines. It cannot tell you that you typed the wrong amount or left one out.
</details>

## Summary

- A script is text on disk. The interpreter reads it, checks the shape of the whole file, then carries it out from top to bottom.
- `=` is an order: work out the right side, then let the name stand for the result. It happens once, at that moment.
- A trace table shows what each name stands for after each line. Use it before you run, and again when the answer is wrong.
- Syntax errors show up before anything runs, other errors when their line is reached, and wrong results may never show up. Only a check of your own finds the last kind.

**Next: [1.2 Names, objects and numbers](02-names-and-objects.md).** We said that a name "stands for" a value. We now look at what that means in memory, and why Python thinks that 0.1 + 0.2 is not 0.3.

## Further reading

- [The Python tutorial, chapters 2 and 3](https://docs.python.org/3/tutorial/interpreter.html). The official introduction to the interpreter and the REPL.
- [Errors and exceptions](https://docs.python.org/3/tutorial/errors.html), sections 8.1 and 8.2. Syntax errors against errors while running.
- [Status of Python versions](https://devguide.python.org/versions/). Which versions still get repairs.
