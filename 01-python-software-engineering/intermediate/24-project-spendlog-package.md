# 1.24 Project 3: Spendlog, the Package

The script from [lesson 1.9](../beginner/09-project-spendlog-script.md) works on your machine. Now a colleague wants it too. They want one command to install it, one command to test it, and a promise that your next change will not break their report.

By the end you will be able to:

- change the shape of a program without changing what it does, and show that you did not
- split a program into modules whose imports point one way
- add a feature through a pull request with checks
- test your own tests by breaking the code on purpose

**You need:** lessons [1.9](../beginner/09-project-spendlog-script.md), [1.14](../beginner/14-what-a-commit-stores.md) to [1.19](../beginner/19-tests.md), [1.22](22-automatic-checks.md) and [1.23](23-settings-secrets-logs.md). **Time:** about a day.

If you start the course at this level, take the script from [`code/project_script/`](../code/project_script/) as your own.

The finished package is in [`code/project_package/`](../code/project_package/). Neither the command nor the workflow has been run yet. Build your own first, then compare.

## 1. The task

Turn `spendlog.py` into a package named `spendlog` with a command of the same name:

```bash
uv run spendlog spending.csv --month 2026-03
```

There are two kinds of work here, and you must keep them apart:

- **Refactoring** changes the shape of the code. The behaviour stays exactly the same.
- **A feature** changes the behaviour. Ours is a monthly limit per category.

If you do both at once and a total changes, you cannot tell whether that was the feature or a mistake. So steps 1 to 5 change no behaviour at all, and the limit comes last, alone.

## 2. The pass mark, fixed now

| # | Check | Passes when |
|---|---|---|
| 1 | Install | In a fresh clone, `uv sync --locked` succeeds |
| 2 | Test | In the same clone, `uv run pytest` succeeds |
| 3 | Same behaviour | The ten cases from lesson 1.9 give the same text and the same exit code |
| 4 | Tests that notice | Each of the three patches in `patches/` turns at least one test red |
| 5 | A gate | A pull request with a red check cannot be merged |
| 6 | No secrets | No `.env` file and no key anywhere in the history |

Check 4 is the unusual one. Green tests show that the tests pass. They do not show that the tests would notice a mistake. So we plant mistakes.

## 3. Build it

### Step 1: write down what the script does today

Before you move one line, fix the present behaviour in tests. Such tests are called **characterisation tests**. They do not ask whether the behaviour is good. They only ask whether it is still the same.

Where should they touch the program? If you test `parse_line` now, the test breaks in step 3, when tuples become `Entry` objects, although no user would notice a difference. So test from the outside, through `main`: arguments go in, and text and an exit code come out.

```python
def test_the_full_report(spending, capsys):
    assert main([str(spending)]) == 0
    captured = capsys.readouterr()
    assert captured.out == REPORT
    assert captured.err == ""
```

`spending` is a fixture that writes the eight lines into a temporary folder. `capsys` is a fixture of pytest that collects what the program prints. This is where the `argv=None` of lesson 1.9 pays off, because we can call `main` with a list.

`REPORT` is the expected text, letter for letter. Build it from your hand sums and the layout: the name in 10 places, the amount in 8. Do not run the script and paste its output, or you would also fix its mistakes in place.

Copy the script into a new folder with its own git repository, and write one test for each of the ten cases. Put `test_cli.py` next to the script for now, with `from spendlog import main` at the top.

> Run it yourself: `uv run --no-project --with pytest pytest test_cli.py`

Everything should be green *before* you go on. If a test is red, either your hand sum or the script is wrong. Then commit. You can always return to this commit.

### Step 2: move the file, change nothing

Create the layout from [lesson 1.18](../beginner/18-packages-and-environments.md):

```text
spendlog/
  pyproject.toml
  uv.lock
  README.md
  .gitignore
  .env.example
  src/spendlog/__init__.py
  src/spendlog/cli.py
  tests/test_cli.py
```

Move the whole script into `cli.py`, as it is. The command comes from two lines in `pyproject.toml`:

```toml
[project.scripts]
spendlog = "spendlog.cli:main"
```

When the package is installed, a small program named `spendlog` is written into the environment. It imports `main`, calls it, and hands the returned number to the system as the exit code. That is why `main` *returns* 0 or 1 and does not call `sys.exit` itself.

In the tests, one line changes: `from spendlog.cli import main`. If you have to change anything else in them, you changed behaviour.

The folder in this course has no `uv.lock`, because nothing has been installed for it yet. Run `uv lock` once and commit the file it writes. Without it, `uv sync --locked` has nothing to compare with and stops.

### Step 3: split it and give the parts types

Now that the tests watch over you, split the file in two:

| Module | Knows about | Does not know about |
|---|---|---|
| `core.py` | entries, amounts, lines, sums | the command line, settings, printing |
| `cli.py` | arguments, printing, exit codes | how an amount is read |

`cli.py` imports from `core.py`, never the other way round. Test the split with a question: could a web service use `core.py` without carrying `argparse` along? In lesson 1.34 it will.

Do not make a file for each function. Split when two parts change for different reasons, or when someone needs one without the other.

At the same time the tuples become the frozen dataclass from [lesson 1.10](../beginner/10-classes-and-types.md):

```python
@dataclass(frozen=True)
class Entry:
    day: date
    category: str
    cents: int
    note: str = ""
```

`entry[0]` becomes `entry.day`. Everything inside changes, and the tests from step 1 should not notice.

Then test the rules directly in `test_core.py`, as in [lesson 1.19](../beginner/19-tests.md). Section 4 shows why you need both kinds.

### Step 4: settings and logs

`settings.py` keeps `Settings.from_env(env, file_values)` from [lesson 1.23](23-settings-secrets-logs.md). It either returns a complete `Settings` object or refuses. At this point it holds only the log level. A bad value names the variable:

```python
if level not in LOG_LEVELS:
    raise ValueError(f"SPENDLOG_LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}")
```

`main` takes a second argument, `env=None`, which works like `argv=None`. With `None` it reads the real environment. A test hands it a dict.

The report goes to standard output and log messages go to standard error. The default level is `WARNING`, so a normal run logs nothing and the tests of step 1 stay green. We log the file name and the month, never the notes. A note such as "doctor" is private, and logs get copied to places you do not control.

One trap: your own terminal may have `SPENDLOG_LIMITS` set, and then the tests pass for everybody except you. A fixture with `autouse=True` removes the variables before each test.

### Step 5: checks on every pull request

Copy the workflow from [lesson 1.22](22-automatic-checks.md) to `.github/workflows/checks.yml`. It installs with `uv sync --locked`, then runs the formatter, the linter, the type checker and the tests on the oldest and the newest Python version.

Push the repository, protect `main`, and make `all-checks` a required check. GitHub reads workflows only from the top folder of a repository. Inside the course repository this file does nothing, so your package needs a repository of its own.

Then open a pull request with a broken test on purpose. You should not be able to merge it.

### Step 6: the feature, through a pull request

Only now do we add behaviour. The task: "Warn me when a category goes over its monthly limit." That sentence leaves questions open. Answer them first:

| Question | Our answer | Why |
|---|---|---|
| Is spending exactly the limit allowed? | Yes | "At most 40" is how people read a limit |
| What if a category has no limit? | Say nothing | Most categories will have none |
| What if you do not give `--month`? | Do not compare, log a warning | See below |
| Does going over change the exit code? | No, it stays 0 | The program did its job. Spending too much is not a program error |

For the third row, take an example. Food costs 30 in January, 35 in February and 45 in March. Without `--month` the total is 110. Compared with a monthly limit of 40, that looks like 70 over. In truth only March is over, by 5.

The limits come from a setting, `SPENDLOG_LIMITS=food=40.00,fun=15.00`. You can keep it in a file named `.env` and start the program with `uv run --env-file .env spendlog ...`. The function `parse_limits` uses our own `parse_amount`. A limit is an amount too, so it follows the same rules and refuses `40,00`.

Work out one case by hand, with the limits food 40.00, fun 15.00 and rent 500.00:

| Category | Spent | Limit | Difference | Over? |
|---|---|---|---|---|
| home | 6400 | none | | no |
| food | 4500 | 4000 | 500 | yes, by 5.00 |
| fun | 1500 | 1500 | 0 | no, exactly on it |
| transport | 600 | none | | no |

Rent has a limit and no spending, so it does not appear. The rule is one comparison in `core.py`:

```python
def over_limits(summary, limits):
    return {
        category: spent - limits[category]
        for category, spent in largest_first(summary)
        if category in limits and spent > limits[category]
    }
```

The order of the two conditions matters. `and` stops at the first false one, so `limits[category]` is never asked for a category without a limit.

Write the tests first, open a pull request, and describe the four decisions in it. A reviewer can read the code and see *what* it does. Only you can tell them why 15.00 out of 15.00 is fine.

> Run it yourself: `SPENDLOG_LIMITS=food=40.00,fun=15.00 uv run spendlog spending.csv --month 2026-03`

Compare the lines under the report with the table above. Fun must not be mentioned. If it is, look at the comparison sign.

## 4. Test your tests

The folder `patches/` holds three small changes, each with one mistake. Read them only after you have tried them. In your own package, apply one, run the tests, and take it back:

```bash
git apply patches/1.patch
uv run pytest
git apply -R patches/1.patch
```

If your code differs from ours, a patch may not apply. Then make the same change by hand.

<details>
<summary>What the three patches do, and which test should notice</summary>

**Patch 1** reads amounts through `float`: `int(float(text) * 100)`. `19.99` becomes 1998. A test with `19.99` notices, and so does the round trip over 1 to 10,000 cents.

**Patch 2** writes `>=` where the limit needs `>`. Only a test with spending exactly on the limit notices.

**Patch 3** returns 0 after a bad line. The message still appears, so a person sees nothing wrong. Only a test that checks the exit code notices.
</details>

Patch 1 breaks the most basic rule of the program, and yet **every test in `test_cli.py` stays green**. All eight amounts of our shared file, among them 12.50, 4.80 and 21.30, happen to survive the trip through `float`. The tests from the outside show that the parts fit together. They cover few values. The tests of single functions are cheap, so they can cover many.

If a patch leaves all your tests green, ask which *kind* of case you forgot: an edge, an exit code, an awkward number. Then look for the same gap elsewhere.

## 5. The fresh clone

Your own folder contains files that git does not know about. Only a new copy shows what other people get:

```bash
git clone <the address of your repository> fresh
cd fresh
uv sync --locked
uv run pytest
uv run spendlog spending.csv
```

If the first command after the clone fails, look for a file that you never added. If only the last one fails, look at `[project.scripts]`.

Then search the history for secrets:

```bash
git log --all --full-history -- .env
```

This lists every commit that ever touched `.env`. It should list none. If there is one, deleting the file now does not help, because the old commit still holds it. Cancel the key, as in [lesson 1.16](../beginner/16-undo-in-git.md).

### The report

Fill this in from the fresh clone, not from your working folder.

| Check | Result (pass or fail) | Evidence (command, commit or link) |
|---|---|---|
| 1. Installs with one command | | |
| 2. Tests pass with one command | | |
| 3. Ten cases unchanged | | |
| 4a. Patch 1 caught, by which test | | |
| 4b. Patch 2 caught, by which test | | |
| 4c. Patch 3 caught, by which test | | |
| 5. Red check blocks the merge | | |
| 6. No secret in the history | | |

How to read it:

- **All pass.** Someone else can install, test and change your program without asking you.
- **3 fails.** You changed behaviour while refactoring. Go back to the last commit where the step 1 tests were green and take smaller steps.
- **4 fails, the rest pass.** This gap is easy to miss. The program is right today, and nothing guards it tomorrow.
- **1 or 2 fails only in the fresh clone.** Something on your machine is not written down: a file, a package or a variable.

## 6. Where it breaks

**A command line is an interface.** The day a colleague's script reads your report with `cut`, the layout is a promise. An extra column breaks their script, and none of your tests can tell you that this matters. Raise the version number when you change it ([lesson 1.18](../beginner/18-packages-and-environments.md)), and say so in the README.

**The file is still a file.** Nothing here protects it when two programs write at the same moment. The command only reads, so it is safe for now. In lesson 1.34 it is not.

## 7. Extensions

They get harder. The first two have full answers.

**1. Which version is this?** Add `spendlog --version`. The number must be written in one place only. *Hint:* the installed package knows its own version.

<details>
<summary>Worked answer</summary>

```python
from importlib.metadata import version

parser.add_argument("--version", action="version", version=f"spendlog {version('spendlog')}")
```

`importlib.metadata` reads the data that was stored when the package was installed, and that came from `pyproject.toml`. The action `version` prints the text and ends with exit code 0, before `argparse` complains about the missing file name.

Test it with `pytest.raises(SystemExit)` and check that the code is 0. Do not write the number `0.2.0` into the test, or every release will break it. Compare with `version("spendlog")`.
</details>

**2. A code for "over the limit".** A night script should send a mail when a limit is broken. Add `--strict`, which ends with exit code 3 if any category is over. *Hint:* why not code 1? And should the report still be printed?

<details>
<summary>Worked answer</summary>

Code 1 already means "the file or a setting is bad", and 2 means "the command was typed wrongly". The script must be able to tell "you spent too much" from "I could not read the file", so this needs a number of its own.

```python
parser.add_argument("--strict", action="store_true", help="exit with 3 if a limit is broken")
```

At the end of `main`:

```python
over = limit_lines(summary, settings.limits) if args.month else []
for line in over:
    print(line)
return 3 if args.strict and over else 0
```

Keep the warning for limits without a month. The report is still printed, because it is correct. You need four tests: over with `--strict` gives 3, over without it gives 0, exactly on the limit with `--strict` gives 0, and a bad file with `--strict` still gives 1.
</details>

**3. JSON for programs.** Add `--json`, so that other programs need not read the table. *Hint:* write amounts as text or as whole cents, never as `float`. Print one object, and nothing else, on standard output.

**4. Break it yourself.** Write five patches of your own, one mistake each, and swap them with a friend who has done this project. *Hint:* the best ones change a single sign, as patch 2 does.

**5. Limits in a file.** Three limits fit in one variable. Thirty do not. Let `SPENDLOG_LIMITS_FILE` point to a TOML file with one limit per line. *Hint:* `tomllib` is in the standard library, and it reads `40.00` as a `float`. Decide how you ask people to write amounts, and what happens if both variables are set.

## Check yourself

<details>
<summary>Why do the first tests go through <code>main</code> and not through <code>parse_line</code>?</summary>

Because `main` stays the same for the user while everything inside moves. A test on an inner function breaks when the shape changes, even if the behaviour is right.
</details>

<details>
<summary>All your tests are green. What do you know?</summary>

That the cases you wrote down behave as you wrote them down. To learn whether the tests would notice a mistake, plant one.
</details>

<details>
<summary>May <code>core.py</code> import <code>settings.py</code>?</summary>

Better not. `settings.py` already imports `parse_amount` from `core.py`, so that would be a circle. It would also mean that nobody can add up a list of entries without setting up an environment. Pass the limits in as an argument.
</details>

## Summary

- First fix the behaviour in tests from the outside. Then change the shape. Then, separately, add the feature.
- Let imports point one way: `cli` uses `settings` and `core`, and `core` uses neither.
- Tests from the outside show that the parts fit. Tests of single functions cover the awkward values.
- Plant mistakes to find out what your tests can see.
- Only a fresh clone shows what other people get.

**Next: [1.25 How Work Grows: Big-O and Hash Tables](25-big-o-and-hash-tables.md).** Two programs give the same answer, and one of them takes a thousand times longer. You will learn to see that before you run them.

## Further reading

- [uv: projects](https://docs.astral.sh/uv/concepts/projects/). Layout, lockfile and environments.
- [pytest: capturing output](https://docs.pytest.org/en/stable/how-to/capture-stdout-stderr.html). How `capsys` works.
- [Twelve-factor app: config](https://12factor.net/config). The short argument for settings in the environment.
