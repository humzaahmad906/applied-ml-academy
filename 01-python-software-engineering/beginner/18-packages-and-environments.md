# 1.18 Packages and Environments

A program is more than the files you wrote. It is also a certain Python and a set of packages in certain versions. If you share only your files, the other person has to guess the rest. This lesson turns a folder of scripts into a **package**: something with a name and a version that one command installs on any machine.

By the end you will be able to:

- say which file an `import` will load, and why
- explain what a virtual environment is on disk
- write a `pyproject.toml` and read a lockfile
- work out by hand which versions can live together
- prove that a project works on a machine that is not yours

**You need:** imports from [lesson 1.6](06-functions-and-modules.md), the shell and `PATH` from [lesson 1.13](13-the-shell.md), and commits from [lesson 1.14](14-what-a-commit-stores.md). **Time:** about 2 hours with the lab.

The script for this lesson is [`code/where_is_it.py`](../code/where_is_it.py). Tool facts were checked on 23 December 2026.

## 1. The problem: it works here

Here is an example. You write a small report program and send the folder to a colleague. It fails, and three different faults could be the reason:

1. **A package is missing.** Your program says `import rich`. You installed `rich` months ago for something else and forgot. Your colleague never did.
2. **A version is different.** Your colleague has the package, but an older one, and a function you call does not exist in it.
3. **A file is missing.** Your program imports `rates.py`, which sits in a folder that you did not send.

Writing "please install rich" in the message fixes only the first fault, today, for one person. An `import` line holds a name and nothing more: not which version, and not from where. So we start with what Python does with that name.

## 2. What `import` does with a name

When Python meets `import rich`, it first checks whether the module is already loaded. If not, it goes through a list of folders called `sys.path`. In each folder it looks for a package folder `rich/` or a file `rich.py`. The first match wins, and the search stops.

The list is built when Python starts, in this order:

1. **The folder of the script you started.** With `python -c`, `python -m` or the interactive prompt, it is the current folder instead.
2. **The standard library**, which came with Python.
3. **`site-packages`**, the folder where installed packages go.

So if you name your own file `random.py`, it sits in the first folder and hides the standard `random`. And one `site-packages` folder can hold only one folder called `rich`. **One environment, one version of each package.** Section 5 depends on that sentence.

### Build the search (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The rule is small enough to write ourselves:

```python
def find_on_path(name, folders):
    for folder in folders:
        package = Path(folder) / name / "__init__.py"
        module = Path(folder) / f"{name}.py"
        for candidate in (package, module):
            if candidate.is_file():
                return candidate
    return None
```

For each folder we try the package first, then the single file, as Python does. The early `return` is the whole meaning of "the first match wins".

The real search does more. Some modules, such as `sys`, are compiled into Python itself and have no file. So the script also asks Python for its own answer, with `importlib.util.find_spec(name)`, and shows both.

> Run it yourself: `uv run code/where_is_it.py json sys rich`

Find the three groups in the search path first. For `json`, both answers should be the same file in the standard library. For `sys`, our search has nothing to find. For `rich`, the answer depends on your machine, and that is the point of this lesson.

## 3. What a virtual environment is

If every project shares one `site-packages`, an upgrade for one project changes all of them. So give each project its own. A **virtual environment** is a folder, usually called `.venv`. On macOS and Linux it holds:

```text
.venv/
  pyvenv.cfg                      a short text file; "home" says where the real Python is
  bin/python                      a link to that Python
  bin/activate                    a shell script
  lib/python3.12/site-packages/   the packages of this project
```

On Windows, `bin` is called `Scripts` and the packages are in `Lib\site-packages`.

It is not a second copy of Python. The standard library is not in there. What makes it work is `pyvenv.cfg`. When Python starts, it looks for that file next to its own program or one folder up. If the file is there, Python takes the standard library from `home`, but takes `site-packages` from the environment.

You can see this from inside Python. `sys.base_prefix` is the real installation. `sys.prefix` is the environment. If they differ, you are in a virtual environment, and `in_environment()` in our script is that one comparison.

**Activating** does very little. It puts `.venv/bin` at the front of `PATH`, so that typing `python` finds the environment's Python first. You can also call `.venv/bin/python` directly.

Two rules follow:

- **Do not commit it and do not copy it.** Programs in `bin` contain the full path of the environment, so a moved environment breaks.
- **Do not repair it by hand.** Delete it and build it again. That is only safe if something else records what belongs in it, and that is the next step.

## 4. The project file

`pyproject.toml` is the file that describes a project. It is plain text: a heading in square brackets starts a table, and `key = value` lines follow.

We will build a small practice package that turns whole cents into text. (Spendlog gets the same treatment in [Project 3](../intermediate/24-project-spendlog-package.md).) In an empty place outside this repository:

```bash
uv init --python 3.12 money-text
cd money-text
```

That creates a project file, a README, a `.python-version` file and a `src` folder. If you get a loose `main.py` instead, update uv: before 0.12 it had another default.

Edit the project file until it looks like this:

```toml
[project]
name = "money-text"
version = "0.1.0"
readme = "README.md"
requires-python = ">=3.12"
dependencies = []

[project.scripts]
money-text = "money_text.cli:main"

[build-system]
requires = ["uv_build>=0.14.0,<0.15"]
build-backend = "uv_build"
```

- **`name`** is the **install name**. People type it after `uv add`.
- **`requires-python`** is the lowest Python that you promise to support. An installer refuses an older one with a clear message.
- **`dependencies`** lists the packages you import, and only those. What *they* need is their own business.
- **`[build-system]`** names the **build backend**, the tool that packs your files into a **wheel**. A wheel is a zip file with a fixed layout, and installing it mostly means unpacking it into `site-packages`. Keep the version numbers that your uv wrote.

### Two names for one thing

The install name and the **import name** are not the same thing. The import name is the name of the folder. Here the project is `money-text` and the folder is `money_text`, because a Python name cannot contain a minus sign.

Sometimes the two are quite different: you install `PyYAML` and import `yaml`. So when Python says `No module named 'yaml'`, look up the project's own page before you install anything. A wrong guess can install a stranger's package, and installing a package can run its code.

### The files

Create two files in `src/money_text/`:

```python
# src/money_text/core.py
def format_cents(cents: int) -> str:
    """Turn whole cents into text with two decimals, for example 1250 into "12.50".

    Args:
        cents: The amount in cents. Zero or more.

    Raises:
        ValueError: If cents is negative.
    """
    if cents < 0:
        raise ValueError(f"cents must be zero or more: {cents}")
    return f"{cents // 100}.{cents % 100:02d}"
```

```python
# src/money_text/cli.py
import sys

from money_text.core import format_cents


def main() -> None:
    """Print each amount given on the command line."""
    for text in sys.argv[1:]:
        print(format_cents(int(text)))
```

Then replace the content of `src/money_text/__init__.py` with one line, `"""Turn whole cents into text."""`. This file marks the folder as a package, and Python runs it on the first import.

The text under each `def` is a **docstring**. `help(format_cents)` and your editor show it. The type hint says that `cents` is an `int`. It cannot say "a negative number raises an error". **Hints give the shape, docstrings give the meaning.**

Our docstring has a fixed layout: one sentence, an empty line, then sections. Tools can read such a layout, so choose one and use it in the whole project. Two are common. Ours is the **Google** layout, with indented sections. The **NumPy** layout underlines its headings, and you will meet it in most scientific packages:

```python
def format_cents(cents):
    """Turn whole cents into text with two decimals.

    Parameters
    ----------
    cents : int
        The amount in cents. Zero or more.

    Raises
    ------
    ValueError
        If `cents` is negative.

    Examples
    --------
    >>> format_cents(1250)
    '12.50'
    """
```

It takes more lines, and reads well when a function has many parameters. With type hints, the Google layout avoids writing each type twice.

What belongs in it? What a caller cannot see from the first line of the function: units, allowed values, errors, and whether an argument is changed. "cents: the cents" helps nobody. A small private function with a clear name needs no sections at all.

Two tools use the text. `python -m doctest file.py` [runs the `>>>` examples](https://docs.python.org/3/library/doctest.html) and compares the answers, so an example cannot become wrong unnoticed. And [Sphinx](https://www.sphinx-doc.org/en/master/usage/extensions/napoleon.html) builds web pages from the docstrings of a package, in either layout. Whether the sentences are true, no tool can check. When you change the function, read them again, because a wrong docstring is worse than none.

### From a function to a command

`money-text = "money_text.cli:main"` means: import `money_text.cli`, then call `main`. At install time, a tiny program called `money-text` is written into `.venv/bin`. It does that import and that call. This is called an **entry point**.

> Run it yourself: `uv run money-text 1250 5`

`uv run` finds the project, brings the environment up to date, then starts the command inside it. Check that 5 comes out with two decimals, as a twentieth of 1.00 and not as a half.

## 5. Which versions can live together?

A version is usually three numbers, **major.minor.patch**. Under the common promise, called semantic versioning:

- **patch** goes up for a bug fix
- **minor** goes up for something new that breaks nothing
- **major** goes up when old code may stop working
- a version that starts with **0.** promises nothing yet

People make this promise, and sometimes break it.

Compare versions number by number, never as text. As text, "1.10" comes before "1.9". As versions, 10 is greater than 9, so 1.10 is newer.

A dependency line gives a range:

| You write | It means | 1.3 | 1.4 | 1.9 | 2.0 |
|---|---|---|---|---|---|
| `>=1.4` | 1.4 or anything newer | no | yes | yes | yes |
| `==1.4` | exactly 1.4 | no | yes | no | no |
| `~=1.4` | `>=1.4` and `==1.*` | no | yes | yes | no |
| `~=1.4.2` | `>=1.4.2` and `==1.4.*` | no | no | no | no |

`~=` drops the last number you wrote and keeps the rest fixed. In the last row, plain 1.4 is refused because it counts as 1.4.0, which is older than 1.4.2.

An installer searches for one version of each package, so that every range is met. Sometimes no choice of versions fits, and the tool stops with an error. When you see such an error, look for the package that two others disagree about. Then loosen your own limit, or replace the package that is behind.

### Solve one by hand (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Your app needs two packages, A and B, in any version. Both of them use a third package, C.

| Package | Needs |
|---|---|
| A 2 | C >= 2 |
| A 1 | C < 2 |
| B 1 (the only version) | C < 2 |

C exists as 1.0, 1.5 and 2.0. An installer prefers new versions, so it goes like this:

1. Take the newest A, which is A 2. Now C must be at least 2, so C 2.0.
2. Take B 1. It needs C below 2. No version is both at least 2 and below 2.
3. There is only one B, so B cannot give way. Go back and take A 1.
4. A 1 needs C < 2 and B 1 needs C < 2. The newest that fits is C 1.5.

The answer is **A 1, B 1, C 1.5**. This search is called **resolution**. If your app had also asked for `A>=2`, there would be no answer. The tool must then stop and say so.

## 6. The lockfile

The project file holds ranges, and ranges are not enough to repeat a result. If you install `rich>=14` today and your colleague does it in March, you may get different versions from the same file, and nobody has changed anything.

So uv writes the answer of the search into a second file, `uv.lock`. It holds the exact version of every package, including the ones you never named, with a **hash** (a fingerprint of the file, as in [lesson 1.14](14-what-a-commit-stores.md)). A download that does not match its hash is refused.

The project file says what you can accept. The lockfile says what you use. **Commit both**, and never edit the lockfile by hand. New releases do not change it. You move when you choose to, and the change is a commit that can be tested and reverted.

| Command | What it does |
|---|---|
| `uv add rich` | writes the dependency, solves, locks, installs |
| `uv add --dev pytest` | the same, for a tool that only developers need |
| `uv sync` | makes the environment match the lockfile, and **removes** everything else |
| `uv sync --locked` | the same, but fails if the lockfile does not fit the project file |
| `uv lock --upgrade` | solves again with the newest versions your ranges allow |
| `uv tree` | shows which package brought in which |

One limit to know: the lockfile protects people who work **in** your project. Somebody who installs your package into *their* project gets versions chosen from the ranges in `pyproject.toml`. So a library should keep its ranges wide.

> **The older way.** Python has `python -m venv .venv`, `source .venv/bin/activate` and `python -m pip install -r requirements.txt` built in. It works, but this flow writes no lockfile and does not remove what you stopped using.

## 7. Why the code sits in `src`

Edit `core.py` and run the command again. The change is there, without a new install. This is an **editable install**. uv did not copy your files. It normally puts a small `.pth` file into `site-packages`, a text file with one line: the path of your `src` folder. Python adds that folder to the end of `sys.path`.

![The folders on sys.path, with the site-packages folder pointing to src](../images/where-import-looks.svg)

Other people get something else: a copy, made from the wheel. The two can differ, and the layout of your folders decides whether you notice.

Suppose there is no `src`. The package folder sits at the top of the project. This is the **flat layout**:

```text
money-text/
  pyproject.toml
  rates.py              a helper, in the wrong place
  money_text/
    __init__.py
    core.py             contains: import rates
```

The `.pth` line must now point at the top folder, because that is where `money_text` is. But `rates.py` is in the same folder, so `import rates` works too. Everything runs on your machine. The wheel holds only the `money_text` folder. On every other machine, the program stops with `No module named 'rates'`. This is fault 3 from section 1.

With the `src` layout, the `.pth` line points at `src`, and `rates.py` is not in it. The `money-text` command fails **on your machine, on the first run**. You move the file into the package and write `from money_text import rates`.

The protection has a hole. `python -c`, `python -m` and the interactive prompt put the current folder first, so from the top of the project they still find `rates.py`. Test with the installed command, or from another folder.

## 8. Lab: find it, break it, prove it

Work in your `money-text` project and copy `where_is_it.py` into it. We compare what is installed, what is recorded, and what a stranger gets. For each step, write down what you expect **before** you run it.

**Step 1. Ask where things are.**

> Run it yourself: `uv run python where_is_it.py json money_text rich`

Check that the interpreter is inside `.venv` and that the two prefixes differ. Then compare the folders of `json` and `money_text`. One comes from the base Python, the other from your `src`.

**Step 2. Create the hidden fault.** Add `from rich import print` at the top of `cli.py`. Now install the package the wrong way:

```bash
uv pip install rich
uv run money-text 1250
uv sync
uv run money-text 1250
```

The first command puts `rich` into the environment and records it nowhere. `uv run` installs what is missing but leaves extra packages alone. `uv sync` removes whatever is not in the lockfile. If only the second run of `money-text` fails, you have seen "it works here" being made and then exposed.

**Step 3. Repair it.** Run `uv add rich`, then `uv tree`. Find the packages that you did not ask for, and say which package brought in each one.

**Step 4. Be the stranger.** Commit everything (`uv init` has made a repository if you were not already in one). Check with `git status` that `uv.lock` is included and `.venv` is not. Then:

```bash
git clone . ../money-text-copy
cd ../money-text-copy
uv sync --locked --no-editable
.venv/bin/money-text 1250
```

The clone holds only what you committed. `--no-editable` installs a real copy, as another person would get it. We start the command directly, because a plain `uv run` would switch back to the editable install.

- **The sync fails.** The lockfile and the project file do not agree, or the lockfile was not committed.
- **A module is missing.** Either a dependency is not recorded, or a file is outside the package. The name tells you which.
- **It works.** The project no longer depends on your folder or on your memory. Whether the program is right is the subject of [lesson 1.19](19-tests.md).

A stranger also needs a README. It answers four questions: what is this, how do I install it, how do I use it (one real command), and how do I run the tests?

## 9. Where it breaks

| What you see | Likely cause | What to do |
|---|---|---|
| `No module named X`, but you installed it | another Python is running | print `sys.executable`; use `uv run` |
| It works in the terminal, not in the editor | the editor uses another interpreter | choose `.venv/bin/python` in the editor |
| A strange attribute error from a well-known module | your own file has the same name | print `module.__file__`; rename your file |

A lockfile has limits too. It fixes Python packages, not the operating system, environment variables or your data. [Lesson 1.23](../intermediate/23-settings-secrets-logs.md) covers settings. Containers, in course 9, go further.

And not everything needs a package. For a short script that only you run, `uv run --with rich script.py` is enough. Make a package when a second person or a test appears.

## Exercises

**1. Predict.** Your folder holds `json.py` with the single line `x = 1`, and `main.py` with `import json` and `json.dumps([])`. You run `python main.py`. What happens, and why?

**2. Change.** Add a second command, `money-total`, that adds up the cents given on the command line and prints the sum as text. What do you change, and in which files?

**3. Read the ranges.** Versions 2.2, 2.2.5, 2.3, 2.10 and 3.0 exist. Which does each of these allow, and which is the newest allowed: `~=2.2`, `~=2.2.0`, `>=2.3,<3`?

**4. Solve (optional).** The app needs P and Q. P 3 needs R >= 5. P 2 needs R >= 4. Q 2 needs R < 5. Q 1 needs R < 4. R exists as 3, 4 and 5. Find the answer, preferring new versions. Then the app adds `Q==1`. What now?

**5. Build a small solver (optional).** Write `solve(packages)` that tries every combination, newest first, and returns the first one with no conflict. Test it on the example from section 5. Why does no real tool work this way?

**6. Decide.** You write a library that others will install. A colleague wants every dependency pinned with `==` "so that it is safe". Explain what goes wrong and what you would do.

<details>
<summary>Answers</summary>

**1.** It stops with an `AttributeError`: the module `json` has no attribute `dumps`. The folder of `main.py` is first on `sys.path`, so your `json.py` is found before the standard one. Rename the file.

**2.** Add a function to `cli.py`:

```python
def total() -> None:
    """Print the sum of the amounts given on the command line."""
    print(format_cents(sum(int(text) for text in sys.argv[1:])))
```

Add `money-total = "money_text.cli:total"` under `[project.scripts]`. The next `uv run money-total 1250 480` notices the changed project file and installs again. By hand, 1250 + 480 = 1730, so expect 17.30.

**3.** `~=2.2` means at least 2.2 and `==2.*`: it allows 2.2, 2.2.5, 2.3 and 2.10, and the newest is 2.10. `~=2.2.0` means at least 2.2.0 and `==2.2.*`: 2.2 and 2.2.5, newest 2.2.5. `>=2.3,<3` allows 2.3 and 2.10, newest 2.10.

**4.** Take P 3, so R is 5. Q 2 needs R < 5, conflict. Q 1 needs R < 4, conflict. Go back to P 2, so R >= 4. With Q 2, R must be at least 4 and below 5, so R 4. Answer: P 2, Q 2, R 4. With `Q==1`, R must be below 4, but P 3 needs at least 5 and P 2 at least 4. There is no solution.

**5.**

```python
from itertools import product


def solve(packages):
    """packages: name -> {version: {other name: test}}, with the newest version first."""
    names = list(packages)
    for versions in product(*(packages[name] for name in names)):
        chosen = dict(zip(names, versions))
        if all(
            test(chosen[other])
            for name in names
            for other, test in packages[name][chosen[name]].items()
        ):
            return chosen
    return None


example = {
    "A": {2: {"C": lambda v: v >= 2}, 1: {"C": lambda v: v < 2}},
    "B": {1: {"C": lambda v: v < 2}},
    "C": {2.0: {}, 1.5: {}, 1.0: {}},
}
```

`solve(example)` returns A 1, B 1, C 1.5. There are 2 x 1 x 3 = 6 combinations here. With 50 packages of 10 versions each there are 10 to the power 50, so real tools do not try them all. They notice that A 2 and B 1 can never be together, and skip every combination that contains both.

**6.** The user's project may have another library that needs a different version of the same package. Two different `==` lines have no common answer. Give a lower limit that you have tested, and an upper limit only when you know that something breaks. Pin exact versions in your lockfile instead.
</details>

## Check yourself

<details>
<summary>Your program runs with <code>uv run</code>, and fails after <code>uv sync</code>. What happened?</summary>

A package was in the environment but not recorded. `uv sync` removed it. Add it with `uv add`.
</details>

<details>
<summary>What is in the lockfile but not in the project file?</summary>

The exact version and hash of every package, including those that your dependencies brought in.
</details>

## Summary

- `import` takes the first match on `sys.path`: the script's folder, the standard library, then `site-packages`.
- An environment is a folder with its own `site-packages` and a pointer to a real Python. Delete it and rebuild it freely.
- `pyproject.toml` says what you can accept. `uv.lock` says what you use. Commit both.
- The test that counts is a fresh clone with a real, non-editable install.

**Next: [1.19 Tests](19-tests.md).** The package installs everywhere. Now we make sure that it is right, and that it stays right when somebody changes it.

## Further reading

- [How sys.path is set up](https://docs.python.org/3/library/sys_path_init.html), in the Python documentation.
- [uv: locking and syncing](https://docs.astral.sh/uv/concepts/projects/sync/) and [creating projects](https://docs.astral.sh/uv/concepts/projects/init/).
- [src layout against flat layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/), from the Python Packaging User Guide.
- [Version specifiers](https://packaging.python.org/en/latest/specifications/version-specifiers/), the exact rules for `~=` and the rest.
- [Semantic Versioning](https://semver.org/).
