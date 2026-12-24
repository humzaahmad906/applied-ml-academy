# 1.22 Checks That Run by Themselves

In [lesson 1.19](../beginner/19-tests.md) you wrote tests for Spendlog. On a Friday afternoon, a colleague changes how amounts are read, sees that the program still starts, and merges the change. The tests would have caught the mistake. Nobody ran them.

The weak part was a person who had to remember. Here a clean machine runs four tools on every pull request.

By the end you will be able to:

- say what a formatter, a linter, a type checker and a test can each find
- write a small linter and a git hook yourself
- set up `ruff`, `ty` and pre-commit
- explain every line of a GitHub Actions workflow
- spot a check that is green and proves nothing

**You need:** type hints from [1.10](../beginner/10-classes-and-types.md), commits from [1.14](../beginner/14-what-a-commit-stores.md), pull requests from [1.17](../beginner/17-github-and-pull-requests.md), and a uv project from [1.18](../beginner/18-packages-and-environments.md). **Time:** about 2 hours with the lab.

## 1. How often does "I forgot" happen?

Take an example. 40 people each push 10 times a week. Everyone is careful, and forgets the checks only once in 20 pushes.

$$
40 \times 10 = 400 \text{ pushes a week}, \qquad \frac{400}{20} = 20 \text{ unchecked pushes a week}
$$

More care makes the 20 smaller, never zero, and you do not know which pushes were the bad ones.

## 2. Four tools, four kinds of mistake

| Tool | What it looks at | Does it run your code? |
|---|---|---|
| **Formatter** | the layout: spaces, quotes, line breaks | no |
| **Linter** | patterns in the code that are often mistakes | no |
| **Type checker** | which kind of value can reach each place | no |
| **Tests** | what the code does with the inputs you chose | yes |

The first three do **static analysis**: they read the program and never start it. They see every branch, including the one that runs once a year. But they do not know what you *wanted*.

To read a program, a tool turns the text into a tree, as Python itself does before it runs a file. For `total = price + 1`, the top of the tree is an assignment. Below it are the name `total` and an addition of `price` and 1. Spaces and comments are gone. This is a **syntax tree**.

- A **formatter** reads the tree and prints it again by fixed rules. Two people who write the same code with different spacing get the same text back.
- A **linter** walks through the tree and looks for shapes on its list, such as a name that is imported and never used.
- A **type checker** goes further. It works out the possible types of every expression and compares each use with the hints.

A formatter finds no bugs, but it keeps diffs clean. If your editor changes 200 quote marks while you fix one line, the reviewer must find that line among 201.

## 3. Six faults against four tools

Cover the table below and decide for each fault: which tool would complain?

```python
# 1. Untidy layout
total=cents+ 100

# 2. An import that nobody uses
import json

# 3. A wrong name in a branch that rarely runs
def read_text(text: str) -> str:
    if not text:
        raise ValueError(f"empty: {txt}")
    return text.strip()

# 4. A value that may be None
def left(limits: dict[str, int], category: str, spent: int) -> int:
    return limits.get(category) - spent

# 5. A default list, shared by all calls
def add(entry: str, basket: list[str] = []) -> list[str]:
    basket.append(entry)
    return basket

# 6. The rule is "at most the limit", but the code says "less than"
def is_allowed(spent: int, limit: int) -> bool:
    return spent < limit
```

| Fault | Formatter | Linter | Type checker | Tests |
|---|---|---|---|---|
| 1. Layout | **yes** | no | no | no |
| 2. Unused import | no | **yes** | no | no |
| 3. Wrong name | no | **yes** | **yes** | only with an empty text |
| 4. Possible `None` | no | no | **yes** | only with a category that has no limit |
| 5. Shared list | no | **yes** | no | only if one test calls `add` twice |
| 6. Wrong rule | no | no | no | only at `spent == limit` |

Fault 4 shows how a type checker thinks. The hint says `limits` is a `dict[str, int]`. So `limits.get(category)` is an `int`, or `None` if the key is missing. The checker writes this as `int | None`. `int - int` is fine, but `None - int` does not exist, so the line is an error. The checker needed no example. It followed both cases.

In fault 6, every type is right. Only a person knows that a limit of 100 should allow 100. Somebody must write a test with 100 and 100.

So no tool covers for another. Tests find what you thought of. Static tools look for a fixed list, but in all the code.

## 4. Build a linter

The idea of a linter fits in 15 lines. Python's own `ast` module gives us the tree, and we look for fault 2:

```python
import ast


def unused_imports(source: str) -> list[tuple[int, str]]:
    """Return (line, name) for each import that the source never uses."""
    imported: dict[str, int] = {}
    used: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                imported[name] = node.lineno
        elif isinstance(node, ast.Name):
            used.add(node.id)
    return sorted((line, name) for name, line in imported.items() if name not in used)
```

`ast.walk` visits every node of the tree. An import node gives us the name that the file can now use: `np` for `import numpy as np`, and `os` for `import os.path`. Every place that uses a name is an `ast.Name` node.

Follow it on three lines:

```python
import json
import os
print(os.getcwd())
```

After the walk, `imported` holds `json` at line 1 and `os` at line 2. `used` holds `print` and `os`. The function returns one pair: line 1, `json`.

It never called `os.getcwd()`. You can safely lint a program that deletes files.

It also makes mistakes. Some modules are imported only because importing them has an effect. In `ruff` you say "I meant this" with a comment:

```python
import plugins  # noqa: F401  (importing registers the plugins)
```

Name the rule, here `F401`, because a bare `# noqa` silences every rule on that line. And write the reason.

## 5. The tools people use

We use `ruff` for the first two jobs and `ty` for the third. uv writes their versions into your lockfile:

```bash
uv add --dev ruff ty pytest pre-commit
uv run ruff format      # rewrite the layout
uv run ruff check       # report lint faults
uv run ruff check --fix # repair the ones that are safe to repair
uv run ty check         # check the types
uv run pytest           # run the tests
```

`ruff` gives us one tool and one configuration for two jobs. For types, `mypy` is older, and many projects use it. We choose `ty` for a beginner's reason. By default, `mypy` [does not check functions without annotations](https://mypy.readthedocs.io/en/stable/getting_started.html), so a file with no hints passes without having been looked at. `ty` [does analyse them](https://docs.astral.sh/ty/reference/typing-faq/). It does not complain when hints are missing, but it finds more when you write them. If your team already uses `mypy` or `pyright`, stay with it. (Both pages checked on 23 December 2026.)

The settings go into `pyproject.toml`:

```toml
[tool.ruff]
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B"]
ignore = ["E501"]
```

Each entry turns on a family of rules. `E` is basic style, without `E501` on long lines, because the formatter handles those. `F` is likely errors, such as unused imports (`F401`) and unknown names (`F821`). `I` is the order of imports, `UP` finds outdated syntax, and `B` finds traps such as the shared default list (`B006`). Start small. People who get hundreds of messages learn to ignore all of them.

## 6. Three places to run them

| Place | When | How long you wait | Can you skip it? |
|---|---|---|---|
| Editor | while you type | almost nothing | yes, just ignore it |
| Hook | at `git commit` | should be seconds | yes, with `--no-verify` |
| CI | at each pull request | often minutes | no, if the check is required |

**CI** means *continuous integration*: each change is tested on a separate machine as soon as it is proposed. **The editor and the hook are for your comfort. CI is the rule.** Nobody can know whether the hook on your laptop ran, so a check that matters must be in CI. A slow check should be *only* in CI, because a hook that takes a minute will soon be switched off.

### A hook is only a program

When you type `git commit`, git looks for a file named `.git/hooks/pre-commit`. If the file exists and may be executed, git runs it first. If its exit code is not 0, there is [no commit](https://git-scm.com/docs/githooks). You met exit codes in [lesson 1.13](../beginner/13-the-shell.md). This is a complete hook:

```sh
#!/bin/sh
set -e
uv run ruff format --check
uv run ruff check
```

It has two weaknesses. The folder `.git` is not part of a commit, so your colleagues do not get the file. And it checks the files *on your disk*, while git commits what is in the *index*. If you stage a broken version and then fix the file without staging it again, the hook passes and the broken version is committed.

The tool called **pre-commit** repairs both. Its settings are in a file that you do commit, `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.17.8
    hooks:
      - id: ruff-check
        args: [--fix]
      - id: ruff-format
```

And it [puts unstaged changes aside](https://pre-commit.com/) while the hooks run, so they see what will be committed. Each person runs this once per clone:

```bash
uv run pre-commit install
uv run pre-commit run --all-files
```

The second command checks old files too. Later, the hooks look only at the files in the commit. If a hook changes a file, the commit stops: look at the change, `git add` it, and commit again. The ruff version now stands in two places, `rev` here and your lockfile. Keep them equal, or the hook and CI can disagree.

We leave `ty` and the tests to CI. The tests may become slow, and pre-commit installs each tool in an environment of its own, where a type checker cannot see your project's packages.

## 7. The workflow, line by line

On GitHub, CI is a YAML file in the folder `.github/workflows/`. The words you need:

- A **job** is a list of steps on one fresh machine, called a *runner*. Jobs run side by side unless you say otherwise.
- A **step** is one command (`run`), or one ready-made program from another repository, called an *action* (`uses`).

The full file is [`code/ci_example.yml`](../code/ci_example.yml). Here it is in pieces.

```yaml
on:
  pull_request:
  push:
    branches: [main]
```

Run for each pull request, and after each merge into main. For a pull request, GitHub does not test your branch alone, but [a merge of your branch with the target branch](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows). Remember [lesson 1.15](../beginner/15-branches-and-merges.md): one side renames a function, the other calls the old name, and git sees no conflict. Each branch passes alone. The merged code fails, and here you see it.

```yaml
permissions:
  contents: read
```

Every job receives a token, a temporary password for your repository. Here it may read the code and do nothing else, so a harmful tool cannot use it to push. Once you name one permission, all the others are off.

```yaml
jobs:
  checks:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    strategy:
      fail-fast: false
      matrix:
        python-version: ["3.12", "3.15"]
```

A **matrix** copies the job once per value. Two versions give two jobs. With three operating systems as well, you would have $2 \times 3 = 6$. We take the oldest Python version we support and the newest one. Keep the quotes: in YAML, `3.10` without quotes is a number, and that number is 3.1.

`fail-fast: false` lets the second job finish when the first one fails, so you learn whether the fault is in one version or both. The time limit is there because [the default is 360 minutes](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax).

```yaml
    steps:
      - name: Get the code
        uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false

      - name: Install uv and Python
        uses: astral-sh/setup-uv@1db35dd8eee11c5894872e0b383ae6c406cf738d # v10.4.0
        with:
          version: "0.14.0"
          python-version: ${{ matrix.python-version }}
          enable-cache: true
```

The runner starts without your code, so the first step fetches it. `persist-credentials: false` means that the token is not left behind for later steps. The second step installs uv, which then fetches the right Python version. The **cache** keeps downloaded packages between runs. It must never change a result. Section 8 explains the long numbers.

```yaml
      - name: Install exactly what the lockfile says
        run: uv sync --locked
```

Plain `uv sync` quietly updates the lockfile if it no longer fits `pyproject.toml`. In CI that would hide a mistake: you forgot to commit `uv.lock`, and CI tests versions that are written down nowhere. With `--locked`, uv [stops with an error](https://docs.astral.sh/uv/concepts/projects/sync/) instead.

```yaml
      - name: Formatter
        run: uv run ruff format --check
      - name: Linter
        run: uv run ruff check
      - name: Type checker
        run: uv run ty check
      - name: Tests
        run: uv run pytest
```

These are the commands you use at home, except that `--check` reports bad layout and changes nothing. CI should judge the code you sent.

Each step is a new process, and GitHub reads its exit code. If the code is not 0, the step fails and the later steps are skipped. So one push shows you one kind of fault. With a job per check you see everything at once, and pay with one installation per job.

### Make it a rule

A red cross alone stops nobody. In the repository settings, mark the check as **required** for `main`. Only then does GitHub block the merge.

With a matrix, the checks are named after their values, such as `checks (3.12)`. If you require that name and later drop version 3.12, GitHub waits for a check that never comes. So the file ends with a job that has a fixed name, and you require only that one:

```yaml
  all-checks:
    needs: [checks]
    if: always()
    runs-on: ubuntu-latest
    steps:
      - run: test "${{ needs.checks.result }}" = "success"
```

`if: always()` is needed. Without it, this job is skipped when `checks` fails, and GitHub [counts a skipped job as a success](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/collaborating-on-repositories-with-code-quality-features/troubleshooting-required-status-checks). The gate would open exactly when it should close.

## 8. Where it breaks

**A tag that moves.** Many examples write `uses: some/action@v4`. A tag is only a label, and the owner of that repository can move it to another commit. So can someone who steals the owner's account. Your workflow would then run code that nobody on your side has read. A commit's name is worked out from its content ([lesson 1.14](../beginner/14-what-a-commit-stores.md)) and cannot be moved, so we write that. The action's release page shows it. The price of pinning is that somebody must raise the number to get updates. GitHub's [security page](https://docs.github.com/en/actions/reference/security/secure-use) now ranks a lockfile for workflows above pinning by hand. (Checked on 23 December 2026.)

**Green, and nothing was tested.** A green check only says that every command ended with exit code 0. Three ways to get that for free:

- `uv run pytest || true`. The `||` replaces a failure with success.
- `uv run pytest | tee report.txt`. The exit code of a pipe is that of its *last* program. `tee` succeeds, so the step is green while tests fail. Adding `shell: bash` to the step switches on `pipefail`, which the default shell does not.
- Tests without an `assert`.

If pytest finds no tests at all, it ends with [exit code 5](https://docs.pytest.org/en/stable/reference/exit-codes.html), which is a failure. It does not protect you from one useless test. So test the gate itself: open a pull request that breaks something on purpose, and try to merge it.

**Secrets and strangers.** On a public repository, anyone can copy your project (a *fork*) and open a pull request. CI then runs *their* code. This is why GitHub does not hand your secrets to such a run, and gives it a token that can only read. A test that needs a real key will fail there. Use a fake, as in lesson 1.19. Do not switch to the event `pull_request_target`: it has access to secrets, and together with the stranger's code it can give them away.

Also, never paste text that a stranger wrote into a command, as in `run: echo "${{ github.event.pull_request.title }}"`. The title becomes part of the script, so it can contain a command. Pass it through an environment variable.

**Checks that cry wolf.** Say five tests each fail for no reason in 1 run out of 100, independently. The chance of a false alarm in a run is $1 - 0.99^5 = 0.049$. At 400 pushes a week that is about 20 false alarms. People learn to press "run again" without reading, on real failures too. Repair such a test or take it out the same day.

## 9. The lab: attack your own gate

Check whether the table in section 3 is true. Use a small uv project on GitHub, such as the Spendlog core with your tests.

1. Copy `code/ci_example.yml` to `.github/workflows/checks.yml`, and add the ruff settings from section 5. Commit both, and `uv.lock`.
2. Open a pull request. In the settings, make `all-checks` a required check for `main`.
3. Write down for each of the six faults which step you expect to turn red.
4. Put each fault on a branch of its own, and open six pull requests. Do not install the hook yet, or it will repair fault 1 for you.

> Run it yourself: `uv run ruff format --check; uv run ruff check; uv run ty check; uv run pytest`

How to read what you get:

- **The step you expected is red.** Find the words in the message that name the fault.
- **An earlier step is red.** You probably also broke the layout. Run `ruff format` and commit again.
- **Everything is green for faults 3 to 5.** For fault 3 or 5, check that the rule family is switched on. For fault 4, check that the hints are there.
- **Everything is green for fault 6.** Your tests miss the edge. Write that test, and see it turn red before you repair the code.
- **It is red, but you can still merge.** The check is not required, or you required the wrong name.

## Exercises

**1. Predict.** What does `unused_imports` return for these three lines? Work it out, then run it.

```python
import numpy as np
from pathlib import Path
print(Path("a.txt"))
```

<details>
<summary>Answer</summary>

One pair: line 1 and the name `np`. The name in the file is `np`, not `numpy`, because of `as`. `Path` is imported on line 2 and used on line 3.
</details>

**2. Change it.** Your package promises to work on Python 3.12, 3.13, 3.14 and 3.15, on Linux and on Windows. Change the matrix. How many jobs do you get? Which would you drop first?

<details>
<summary>Answer</summary>

Add `os: [ubuntu-latest, windows-latest]` under `matrix`, list the four versions in quotes, and write `runs-on: ${{ matrix.os }}`. You get $4 \times 2 = 8$ jobs.

A sensible cut: all four versions on Linux, and only the oldest on Windows, which makes 5 jobs. You may miss a fault that needs both Windows and a newer version.
</details>

**3. Repair it.** This workflow is always green. Find three reasons why it proves little.

```yaml
on:
  push:
    branches: [main]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: astral-sh/setup-uv@v10.4.0
      - run: uv sync
      - run: uv run ruff format
      - run: uv run pytest | tee result.txt
```

<details>
<summary>Answer</summary>

- It runs only after a push to `main`, so the fault is already merged. Add `pull_request`.
- `ruff format` without `--check` repairs the copy on the runner and ends with 0.
- The pipe returns the exit code of `tee`. Failing tests stay green. Remove the pipe, or set `shell: bash`.

It also lacks `--locked`, pinned actions, a `permissions` block and a time limit.
</details>

**4. Write one.** Write `mutable_defaults(source)`, which returns the line of each function that has a list, dict or set written as a default value. Hint: function nodes are `ast.FunctionDef`, and their defaults are in `node.args.defaults` and `node.args.kw_defaults`.

<details>
<summary>Answer</summary>

```python
def mutable_defaults(source: str) -> list[int]:
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defaults = node.args.defaults + node.args.kw_defaults
            if any(isinstance(d, (ast.List, ast.Dict, ast.Set)) for d in defaults):
                lines.append(node.lineno)
    return sorted(lines)
```

`kw_defaults` holds `None` for a keyword-only argument without a default, and the check skips it. The function misses `basket=list()`, which is a call in the tree.
</details>

**5. Explain.** A function has the signature `move(day_from: int, day_to: int)`. Someone calls `move(day_to, day_from)`. Which of the four tools can find it? How would you change the code so that more tools can help?

<details>
<summary>Answer</summary>

Only a test with two different days. Both values are `int`, so the type checker is satisfied.

Make the arguments keyword-only: `def move(*, day_from: int, day_to: int)`. A call with plain positions is now an error that the type checker reports, and the caller must write `move(day_from=..., day_to=...)`, where a swap is easy to see.
</details>

## Check yourself

<details>
<summary>What can a type checker find that a test may miss?</summary>

A fault in a case for which nobody wrote a test, such as a value that may be `None`. The checker follows all branches without running them.
</details>

<details>
<summary>Why is a local hook not enough?</summary>

It can be skipped, and nobody else can see whether it ran.
</details>

## Summary

- Formatter, linter, type checker and tests find different faults. A wrong rule is found only by a test at the edge.
- The editor and the hook save you time. A required check in CI is the real gate.
- Pin actions to full commits, give the token as few rights as possible, and use `--locked`.
- Green means exit code 0. Break something on purpose to see that the gate closes.

**Next: [1.23 Settings, Secrets and Logs](23-settings-secrets-logs.md).** We prepare for the night when the program fails anyway.

## Further reading

- [The ruff linter](https://docs.astral.sh/ruff/linter/): how rules are chosen, silenced and fixed.
- [Using uv in GitHub Actions](https://docs.astral.sh/uv/guides/integration/github/): the source of the setup in this lesson.
