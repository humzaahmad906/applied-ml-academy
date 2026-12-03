# Homework: Module 01, Python for Data & ML

One block per lesson. Read the lesson first, then do the task.

## 01. Setup and the REPL

Lesson: [01-setup-and-repl.md](01-setup-and-repl.md)

Open the REPL and use it as a calculator: work out how many minutes are in a week by multiplying the numbers together. Then create a script named `about_me.py` that uses two `print` lines to display your name and your favorite number. Run the script from your terminal and confirm both lines appear. Finally, close the REPL and reopen it, and notice that your earlier calculations are gone, while your saved script still runs. That contrast is the whole point of this lesson.

## 02. Variables, Types, and Control Flow

Lesson: [02-variables-and-control-flow.md](02-variables-and-control-flow.md)

Write a script that stores a person's age in a variable and prints whether they are a child (under 13), a teenager (13 to 19), or an adult (20 and over), using `if` / `elif` / `else`. Then add a `for` loop that counts from 1 to 10 and prints "fizz" for every number divisible by 3 (test this with `number % 3 == 0`) and the number itself otherwise. Run it and check the output matches what you expect by hand.

## 03. Data Structures

Lesson: [03-data-structures.md](03-data-structures.md)

Build a small phone book. Start with a dictionary mapping three names to phone numbers. Add a fourth entry, update one existing number, and print each name-and-number pair using a loop over `.items()`. Then make a list of the fruits people mentioned, deliberately including some duplicates, and use a set to print only the unique ones along with how many unique fruits there were. Predict each output before you run it, then check.

## 04. Functions and Modules

Lesson: [04-functions-and-modules.md](04-functions-and-modules.md)

Write a function `celsius_to_fahrenheit(temp)` that converts a temperature and returns the result (the formula is `temp * 9 / 5 + 32`). Call it with a few values and print each. Then write a second function that takes a list of Celsius temperatures and returns a new list of the converted values. Finally, import the `random` module and use it to generate five random temperatures between -10 and 40, convert them with your functions, and print both versions side by side.

## 04b. Flexible Functions and Dataclasses

Lesson: [04b-advanced-functions-and-dataclasses.md](04b-advanced-functions-and-dataclasses.md)

Write a function `average(*numbers)` that returns the mean of however many numbers it is given, returning `0` when called with none. Next, write a function `log_event(message, tags=None)` that appends `message` to the `tags` list (defaulting to a fresh list) and returns it, then call it several times to confirm each call starts empty. Then define a `@dataclass` called `Experiment` with fields `name: str`, `seed: int = 0`, and `metrics: list` using `default_factory`, and print an instance. Finally, use `pathlib` to write three numbers to a file called `scores.txt`, read them back, and print the total.

## 05. Files and Error Handling

Lesson: [05-files-and-errors.md](05-files-and-errors.md)

Create a text file with several lines, where most are numbers but a couple are words. Write a program that reads the file line by line, adds up the numbers, and skips the non-numbers without crashing, printing a note for each line it skips. Then write the final total to a second file. As a final check, run your program after renaming the input file so it is missing, and confirm it prints a friendly message instead of a crash.

## 05b. Debugging and Reading Tracebacks

Lesson: [05b-debugging-and-tracebacks.md](05b-debugging-and-tracebacks.md)

Take the buggy shop program from this lesson and get to the bottom of it yourself. First run it and read the traceback out loud, naming the error type and the exact culprit line. Then add a `print` inside the loop that shows each `item` and its `type`, and confirm which value breaks the lookup. Finally, replace the print with `breakpoint()`, rerun, and at the `(Pdb)` prompt use `p item`, `p prices`, and `p item in prices` to prove the cause. As a last step, fix the bug two ways and decide which you prefer: skip missing items, or give them a default price.

## 06. Object-Oriented Basics

Lesson: [06-oop-basics.md](06-oop-basics.md)

Design a `Rectangle` class. Its `__init__` should take a width and a height and store them as attributes. Add an `area` method that returns width times height, and a `perimeter` method that returns twice the sum of the sides. Add a `__str__` method so printing a rectangle shows its dimensions nicely. Create two rectangles of different sizes, print each, and print their areas. Then reflect: would a plain function have been simpler here, or does bundling the data and calculations together feel cleaner?

## 07. Comprehensions and Iterators

Lesson: [07-comprehensions-and-iterators.md](07-comprehensions-and-iterators.md)

Given a list of words, use a list comprehension to build a new list containing only the words longer than four letters, each converted to uppercase. Next, build a dictionary comprehension mapping each word to its length. Then write a generator function that yields the squares of numbers from 1 up to a given limit, and use it in a loop to print the first few squares. Finally, compare the memory idea for yourself: create a list comprehension and a generator expression over `range(1000000)` and notice how one takes a moment while the other returns instantly.

## 08. NumPy and Vectorized Math

Lesson: [08-numpy-and-vectorization.md](08-numpy-and-vectorization.md)

Create a NumPy array of the numbers 1 through 10 and, in single expressions, compute their sum, mean, and the array of their squares. Use boolean indexing to pull out only the values greater than 5. Then build a two-dimensional array of exam scores with a few students as rows and three subjects as columns, and use broadcasting with `axis=0` to subtract each subject's average from every score, producing a table centered on the subject means. Finally, for a sense of scale, time a plain Python loop against the equivalent vectorized operation over a large array and see the difference for yourself.
