<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Python and Software Engineering cover">
</p>

<h1 align="center">1. Python and Software Engineering: Beginner</h1>

<p align="center">From your very first program to a small, checked change in code that somebody else wrote.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Where to start</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [1.1 Your First Program](01-your-first-program.md) |
| Size | 21 lessons, 2 of them projects. About 44 hours for the lessons and about 2 days for the projects |
| Before you start | Nothing. You need a computer on which you may install software |
| Tools used | Python, uv, a text editor, bash, git and pytest. NumPy in two lessons |
| Install | [Set up once](../README.md#setup) |
| Next level | [Intermediate](../intermediate/README.md) |

## Who this is for

You have never written a program. That is the normal case here, and lesson 1.1 begins with opening a terminal. Every word is explained when it first appears.

It is also for you if you have copied and changed some code before, and want to understand what you did.

**Start here if you can** open a folder, save a file and type. You need no mathematics beyond adding, multiplying and dividing with a rest.

If you already write programs with functions and tests and keep them in git, take the check on the [Intermediate page](../intermediate/README.md#check). You may be able to start there.

<a id="lessons"></a>
## Lessons

The times are for reading, doing the sums and running the scripts. Many people need longer in the first weeks, and that is fine.

- 1.1 [Your First Program](01-your-first-program.md): install the tools, run eight sums, read your first error. *2 h*
- 1.2 [Names, Objects and Numbers](02-names-and-objects.md): what a name points at, why 0.1 is not exact, why money is whole cents. *2 h*
- 1.3 [Text](03-text.md): take text apart, put it together, and turn "12.50" into 1250. *2 h*
- 1.4 [Decisions and Loops](04-decisions-and-loops.md): let the program choose and repeat. *2 h*
- 1.5 [Lists, Dicts and Sets](05-collections.md): keep many things, and find one without searching. *2 h*
- 1.6 [Functions and Modules](06-functions-and-modules.md): give a piece of code a name, and use it from another file. *2 h*
- 1.7 [Errors and Debugging](07-errors-and-debugging.md): read an error, refuse bad input, find a fault step by step. *3 h*
- 1.8 [Files, One Line at a Time](08-files-and-iterators.md): read and write files of any size, CSV and JSON. *3 h*
- 1.9 **[Project 1: Spendlog, the Script](09-project-spendlog-script.md)**: your own command that adds up a file and refuses bad lines. *half a day*
- 1.10 [Classes, Dataclasses and Type Hints](10-classes-and-types.md): make your own types, and let a tool check them. *3 h*
- 1.11 [NumPy Arrays and Speed](11-numpy-arrays.md): measure first, then handle a million numbers at once. Not for data or models? Read sections 1 and 2 only. *3 h*
- 1.12 [Broadcasting](12-broadcasting.md): arrays of different shapes, and the wrong number without an error. Only for data and models. *3 h*
- 1.13 [The Shell](13-the-shell.md): files, programs and pipes by typing. *2 h*
- 1.14 [What a Commit Stores](14-what-a-commit-stores.md): what git keeps, and how to make a good commit. *2 h*
- 1.15 [Branches, Merges and Rebase](15-branches-and-merges.md): two lines of work, and how to join them. *2 h*
- 1.16 [Undo in Git](16-undo-in-git.md): get work back, and know which commands destroy it. *2 h*
- 1.17 [GitHub, SSH Keys and Pull Requests](17-github-and-pull-requests.md): send your work, ask for a review, and give one. *2 h*
- 1.18 [Packages and Environments](18-packages-and-environments.md): make a program run on somebody else's computer. *2 h*
- 1.19 [Tests](19-tests.md): choose cases, write tests, and test the tests. *2 h*
- 1.20 [Reading Code You Did Not Write](20-reading-code-you-did-not-write.md): find your way in a program of six files that you have never seen. *3 h*
- 1.21 **[Project 2: Your First Change in Somebody Else's Code](21-project-first-change.md)**: repair a fault, add a small feature, answer a review. *1 to 2 days*

Parts marked **optional** show how something works inside. Skip them on a first reading. Nothing later in this level needs them. Links to lessons 1.22 and higher lead to the next levels, and you can leave them for later.

**The way through.** Lessons 1.1 to 1.9 teach the language and end with a program of your own. 1.10 to 1.12 give your data a shape. 1.13 to 1.19 are the tools that every team uses. 1.20 and 1.21 put you into somebody else's code, which is where a first job begins.

**Three places where you may choose:**

- **You only want to write software.** Of 1.11 read only sections 1 and 2, on measuring, and skip 1.12. That saves about 5 hours, and nothing later in this course needs the rest.
- **You came for another course.** For all of them you need 1.1 to 1.8. For maths, data and machine learning add 1.10, 1.11 and 1.12. For everything that runs on a server add 1.13, 1.14, 1.18 and 1.19. The [table on the course page](../README.md#other-courses) says it for each course.
- **You have a job interview soon.** Adverts for juniors often name data structures and algorithms. Read [1.25](../intermediate/25-big-o-and-hash-tables.md) and [1.26](../intermediate/26-search-stacks-heaps-graphs.md) right after 1.19. They need nothing from the next level.

<a id="check"></a>
## Where should you start?

If you have never programmed, do not take this check. Begin with [1.1](01-your-first-program.md).

If you have, answer in your head and then open the answer. Begin with the first lesson that is named where you were wrong.

<details>
<summary>1. What does <code>total = total + 1250</code> do?</summary>

It reads the old value of `total`, adds 1250, and lets the name `total` point at the result. Gap: lesson [1.1](01-your-first-program.md).
</details>

<details>
<summary>2. <code>b = a</code>, where <code>a</code> is a list. Then <code>b.append(3)</code>. What happened to <code>a</code>?</summary>

It has the 3 too. There is one list with two names. Gap: lesson [1.2](02-names-and-objects.md).
</details>

<details>
<summary>3. Why does <code>sorted(["9", "10", "100"])</code> put "9" last?</summary>

These are texts, and text is compared character by character. "1" comes before "9". Gap: lesson [1.3](03-text.md).
</details>

<details>
<summary>4. You want one total for each category, and you do not know the categories in advance. What do you use?</summary>

A dict from the category to its total. Gap: lesson [1.5](05-collections.md).
</details>

<details>
<summary>5. A function changes a list that it was given. Does the caller notice?</summary>

Yes. The function got the same list, not a copy. Gap: lesson [1.6](06-functions-and-modules.md).
</details>

<details>
<summary>6. When is <code>except:</code> without a name a bad idea?</summary>

Nearly always. It also hides mistakes that you did not expect, such as a misspelled name. Gap: lesson [1.7](07-errors-and-debugging.md).
</details>

<details>
<summary>7. You loop over an open file twice. What does the second loop get?</summary>

Nothing. The file remembers its position, and that is at the end. Gap: lesson [1.8](08-files-and-iterators.md).
</details>

<details>
<summary>8. You ran <code>git add</code>, changed one more line, and committed. Is that line in the commit?</summary>

No. The commit holds what was there at the moment of `git add`. Gap: lesson [1.14](14-what-a-commit-stores.md).
</details>

<details>
<summary>9. A program runs on your machine and fails on your friend's with "No module named rich". Why?</summary>

You installed `rich` and wrote it down nowhere. Gap: lesson [1.18](18-packages-and-environments.md).
</details>

<details>
<summary>10. All tests are green. Does that mean the program is right?</summary>

It means that the cases somebody wrote down behave as they were written down. Gap: lesson [1.19](19-tests.md), and then [1.20](20-reading-code-you-did-not-write.md).
</details>

If you had all ten right, look at lessons 1.20 and 1.21, and then take the check of [Intermediate](../intermediate/README.md#check).

## What you can do at the end

- write a program from nothing that reads a file, adds it up and refuses bad lines
- say why money is counted in whole cents, and check a result by hand
- find out why a program stopped, step by step and without guessing
- work in a terminal, and write a short script that stops when something goes wrong
- keep the history of your work, undo a mistake, and solve a conflict
- send a small change to others, describe it, and answer a review
- put a program into a package that runs on another computer
- write tests, and check that they would notice a mistake
- find your way in code that you did not write, and change it without breaking it

You will have two projects to show: a small command of your own, and two pull requests in a program by somebody else.

## What this level does not make you ready for

It does not make you ready for most jobs with the title "Software Engineer". On 24 December 2026 we looked at a fixed sample of 120 adverts without a word such as Junior or Senior in the title. 85 of them gave a number of years, and the middle value was 3. Many also ask for APIs, databases and automatic checks, and those come at the [next level](../intermediate/README.md).

It does help with an application for an apprenticeship, a traineeship or a junior role. There the work is what you did in project 2: small changes, with tests, that somebody else checks. Adverts for juniors are few, though. We found 22, so we cannot say much about them. Many of these also name data structures and algorithms, which are lessons 1.25 and 1.26.

And it is the base for every other course of this series.
