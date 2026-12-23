# Course 1 build plan: Python and Software Engineering

Folder: `01-python-software-engineering/`. Read `docs/agents/writer-rules.md` first, then all of sections 1 to 4 here, then your own lessons in section 5, and the parts of sections 6 and 7 that touch them.

## 1. Goal and size

The reader may never have programmed. At the end they can write a Python program, find out why it is wrong, keep its history in git, turn it into a tested package, and run it as a web service whose checks run on every pull request.

**One program grows through the course: Spendlog.** It reads a text file of spending and gives totals per category.

| Stage | Lesson | What it is |
|---|---|---|
| Script | 1.9 | one file, run by hand |
| Package | 1.22 | `src` layout, tests, types, settings, logs, CI |
| Service | 1.28 | the same package behind an HTTP API, with a key, tests and CI |

**28 lessons, 5 parts, 3 projects:** A. Programming from zero (1.1 to 1.9). B. Python for data (1.10 to 1.12). C. Shell and git (1.13 to 1.17). D. A package others can trust (1.18 to 1.22). E. Web services (1.23 to 1.28).

**Rules for this course, on top of the writer rules**

- **Assume nothing in Part A.** Use only ideas from earlier lessons. If you need a later one, name it, explain it in one sentence and link it.
- **No outputs.** Do not show what code prints: no output blocks, no `# prints 4`. Explain in words what the computer does, then give `> Run it yourself: <command>` and say what to look at and how to read each result. A hand-worked table of what each name holds is an explanation and is allowed. File contents that the reader types are also allowed.
- **At least five exercises per lesson, easy to hard, all with full answers.** Use this ladder: (1) predict what a snippet does, then run it; (2) change a working program; (3) fix a broken one; (4) write one from a description; (5) explain or design. Projects have at least five extensions with hints and a worked answer for two.
- **Explain the machine.** Each lesson must say what is in memory, on disk or on the wire. Syntax alone is not a lesson.
- Every script guards its experiment with `if __name__ == "__main__":`. Python 3.12 or newer. Up to 1.10 use the standard library only.

**The shared example data.** Every lesson that needs Spendlog data uses these eight lines, so that the hand sums agree:

```text
2026-03-01,food,12.50,groceries
2026-03-02,transport,3.00,bus
2026-03-02,food,4.80,lunch
2026-03-05,home,64.00,electricity
2026-03-08,food,21.30,"bread, milk"
2026-03-09,transport,3.00,bus
2026-03-14,fun,15.00,cinema
2026-03-20,food,6.40,lunch
```

Checked totals: food 45.00, transport 6.00, home 64.00, fun 15.00, all 130.00. In cents: 4500, 600, 6400, 1500, 13000. Amounts have no currency.

**Merged or dropped**

- The 43 old lessons become 28. Two debugging lessons (01/05b, 03/07b), two error lessons (01/05, 03/08) and two testing lessons (03/03, 03/04) each become one.
- Dropped: serving a scikit-learn model (04/07, course 10 owns models in production), tmux, `scp`, `rsync` and remote machines (02/05b, course 9), WebSockets and file uploads (04/09b, one paragraph on when to choose a WebSocket stays in 1.27), gRPC and GraphQL (04/10), NumPy-style docstrings, Sphinx and MkDocs (03/04b), a tour of profilers (03/07b), long bash programs (02/03).
- Docker and servers belong to course 9. pandas and SQL belong to course 3.

## 2. Writers

All start at the same moment. Nobody waits. Where a lesson mentions Spendlog functions, trust section 4.

| Writer | Lessons |
|---|---|
| A. First steps | 1.1, 1.2, 1.3 |
| B. Building blocks | 1.4, 1.5, 1.6 |
| C. Errors, files, objects | 1.7, 1.8, 1.10 |
| D. NumPy | 1.11, 1.12 |
| E. Shell and commits | 1.13, 1.14 |
| F. Git with others | 1.15, 1.16, 1.17 |
| G. Packages and tests | 1.18, 1.19 |
| H. Checks and settings | 1.20, 1.21 |
| I. The web | 1.23, 1.24 |
| J. Building a service | 1.25, 1.26, 1.27 |
| K. Spendlog | `code/spendlog_core.py`, then projects 1.9, 1.22, 1.28 |

Writer K commits `spendlog_core.py` first. One person writes all three projects so that the code really grows instead of changing shape.

## 3. Which lesson owns which idea

| Idea | Owner |
|---|---|
| Interpreter, script, REPL, `python file.py`, `print` | 1.1 |
| Names, objects, identity, mutability, aliasing, int and float, money as cents | 1.2 |
| Text, Unicode, UTF-8, f-strings, `repr` | 1.3 |
| Conditions, loops, trace tables, off-by-one | 1.4 |
| List, tuple, dict, set, hashing, comprehensions, shallow and deep copy | 1.5 |
| Functions, scope, call stack, default arguments, `*args`, imports, `__name__` | 1.6 |
| Tracebacks, `try`, `raise`, own exceptions, `breakpoint()`, the debugging method | 1.7 |
| Paths in Python, files, CSV, JSON as a file, `with`, iterators, generators | 1.8 |
| Classes, dataclasses, type hints, `Protocol` | 1.10 |
| Array memory, dtype, views, vectorisation, `timeit`, `cProfile` | 1.11 |
| Axis, broadcasting | 1.12 |
| Shell, paths, permissions, pipes, small scripts, environment variables, `PATH` | 1.13 |
| Blob, tree, commit, hash, index, `.gitignore`, `diff`, `log` | 1.14 |
| Branch, merge, conflict, rebase | 1.15 |
| Restore, stash, amend, reset, revert, reflog | 1.16 |
| SSH keys, remotes, pull requests, review | 1.17 |
| Virtual environments, `pyproject.toml`, `src` layout, lockfile, version numbers, docstrings | 1.18 |
| pytest, fixtures, parametrize, fakes, coverage | 1.19 |
| Linter, formatter, type checker, pre-commit, GitHub Actions | 1.20 |
| Settings, secrets, logging | 1.21 |
| DNS, TCP, TLS, HTTP message, methods, status codes, idempotency, JSON on the wire, REST names | 1.23 |
| Timeouts, retries, backoff, pagination, client side of rate limits | 1.24 |
| Routes, Pydantic validation, response models, `TestClient` | 1.25 |
| Dependencies, lifespan, API keys, tokens, CORS, server side of rate limits | 1.26 |
| Event loop, `await`, threads, the GIL, `gather`, streaming, SSE | 1.27 |
| Matrix multiplication, dot product, norm | course 2 |
| SQL, transactions, pandas, Parquet, data quality | course 3 |
| JSON from a language model, model calls, prompt injection basics | course 7 |
| Containers, Linux servers, remote machines, cloud secrets | course 9 |
| Serving models, model registries, deployment pipelines | course 10 |

## 4. Shared code

One file, by writer K: `code/spendlog_core.py`. Standard library only. Lessons 1.19, 1.25 and 1.26 import it. Others may quote it.

```python
class BadLine(ValueError): ...                      # a line that is not a valid entry

@dataclass(frozen=True)
class Entry:
    day: date                                       # datetime.date
    category: str                                   # lower case, not empty
    cents: int                                      # greater than zero
    note: str = ""

def parse_amount(text: str) -> int: ...             # "12.50" -> 1250, "3" -> 300, "0.5" -> 50
def format_cents(cents: int) -> str: ...            # 1250 -> "12.50", 5 -> "0.05"
def parse_line(line: str) -> Entry: ...             # one CSV line, 3 or 4 fields
def read_entries(path: Path) -> Iterator[Entry]: ...  # lazy, skips blank lines
def append_entry(path: Path, entry: Entry) -> None: ...  # adds one CSV line, UTF-8
def totals(entries: Iterable[Entry]) -> dict[str, int]: ...  # category -> cents
```

- `parse_amount` never goes through `float`. It raises `ValueError` for `""`, `"abc"`, `"-1"`, `"0"`, `"1.234"` and `"1,50"`.
- `parse_line` uses the `csv` module, because a note may contain a comma. It strips and lower-cases the category. It raises `BadLine` for a wrong number of fields, a bad date or a bad amount, with the first error as the cause (`raise ... from error`).
- `read_entries` raises `BadLine` with the file name and line number in the message.
- `totals([])` returns `{}`. Categories appear in the order they were first seen.

Example: `totals([parse_line("2026-03-01,food,12.50"), parse_line("2026-03-02,food,4.80")])` gives a dict with `food` mapped to 1730.

The projects keep these names: `code/project_script/spendlog.py` (1.9), `code/project_package/src/spendlog/` (1.22) and `code/project_service/src/spendlog/` (1.28). Each project folder is complete, so a reader can start from any stage.

## 5. The lessons

"Trap" is a real mistake to show and repair. Sums under "By hand" are checked.

### Part A. Programming from zero

**1.1 Your first program** · `01-your-first-program.md`, `code/first_program.py` · 01/01
- Open: someone adds up eight purchases by hand each week and sometimes gets it wrong.
- Cover: Python through `uv` (one route; macOS, Linux, Windows), editor, terminal, REPL, script. Notebooks in one paragraph: cells run out of order.
- Explain: Python checks the syntax of the **whole** file, then runs line by line. A syntax error on the last line stops the first; a name error does not.
- By hand: a table of what each name holds after each line of a five-line program.
- Build: add the eight amounts as whole cents. Trap: smart quotes, wrong folder, a file named `random.py`.

**1.2 Names, objects and numbers** · `02-names-and-objects.md`, `code/names_and_objects.py` · 01/02
- Open: 0.1 + 0.2 does not equal 0.3, and `int(19.99 * 100)` is 1998.
- Main idea: a name is a label on an object. Assignment moves the label and never copies. Do not teach "a box".
- Cover: type, `id`, `is` against `==`, `None`, mutable and immutable, `int`, `float` as binary fractions, `//`, `%`, conversion, `Decimal`.
- By hand: draw `a = [1, 2]`, `b = a`, `b.append(3)`, `b = [9]`. 1250 // 100 = 12, 1250 % 100 = 50. 0.1 = 1/16 + 1/32 + 1/256 + 1/512 + ..., never ending.
- Trap: `is` on numbers can appear to work. Figure: labels before and after.

**1.3 Text** · `03-text.md`, `code/text_lab.py` · 01/02, mostly new
- Open: a sort puts "10" before "9".
- Cover: quotes, escapes, slices, main methods, f-strings with width and decimals, `repr` for invisible characters. Explain code points against bytes, and encoding.
- By hand: `"café"` is 4 characters and 5 UTF-8 bytes. Lay out a report line: category padded to 10, amount right-aligned in 8, 18 characters in all.
- Build: `clean(text)`, then a first `parse_amount` with `partition`.
- Trap: splitting `"bread, milk"` on a comma (1.8 repairs it); the wrong encoding.

**1.4 Decisions and loops** · `04-decisions-and-loops.md`, `code/loops_lab.py` · 01/02
- Open: eight copied `if` blocks, one with a typing mistake.
- Cover: comparisons, `and`/`or`/`not`, truthiness, `if` order, `for`, `range`, `while`, `break`, `enumerate`, `zip`.
- By hand: trace a running total over 1250, 300, 480: 0, 1250, 1550, 2030. With "small under 500, medium under 2000", place 499, 500, 1999, 2000.
- Build: total, largest, and longest run of days without spending. Say what stays true after each pass.
- Trap: off-by-one, changing a list while looping, `if x == "a" or "b"`, an endless `while`.

**1.5 Lists, dicts and sets** · `05-collections.md`, `code/collections_lab.py` · 01/03, 01/07
- Open: one variable per category, until a new category appears.
- Cover: list, tuple, dict, set and how to choose; unpacking; sort keys; `Counter`, `defaultdict`; simple comprehensions; shallow and deep copy.
- Explain: a list is a row of references; a dict turns the key into a slot number, so keys must not change.
- By hand: 8 slots, made-up hashes food 13, home 21, fun 6. Food goes to 5. Home also wants 5, so it takes 6. Fun wants 6, so it takes 7. Say that Python's own search order differs. Duplicates in 1,000 items: 499,500 pair comparisons against 1,000 set lookups.
- Build: `totals`. Trap: `[[0] * 3] * 2`, `x = x.sort()`, relying on set order.

**1.6 Functions and modules** · `06-functions-and-modules.md`, `code/functions_lab.py` · 01/04, 01/04b
- Open: parsing lines copied to three places and fixed in two.
- Cover: `return` against `print`, defaults, keyword-only, `*args`, `**kwargs`, scope, functions as values, imports, `__name__`.
- Explain: each call gets a frame; frames stack; arguments are assigned, not copied.
- By hand: frames for `report` calling `totals`. Then why `basket=[]` is shared: the default is made once, when `def` runs.
- Build: split the 1.5 program into pure functions and one `main`. Trap: missing `return`, circular import. Figure: call stack.

**1.7 Errors and debugging** · `07-errors-and-debugging.md`, `code/broken_shop.py` · 01/05, 01/05b, 03/07b, 03/08
- Open: `except: total = 0` hides an error and reports a wrong total.
- Cover: reading a traceback from the bottom, common exceptions, `raise`, `try` in full, the exception tree, own exceptions, `raise ... from`, `breakpoint()`, `python -m pdb`. Catch only where you can act.
- **No printed traceback.** Draw its shape with placeholders (`file`, `line`, `function`, `type: message`). The reader makes a real one.
- By hand: reproduce, shrink, halve, guess, test. One bad line in 1,000 needs at most 10 halvings.
- Lab: five bugs, one of them a wrong total with **no** error. Answers give the reasoning.

**1.8 Files, one line at a time** · `08-files-and-iterators.md`, `code/files_lab.py` · 01/05, 01/07
- Open: a program loads a whole log only to count lines, and runs out of memory.
- Cover: `pathlib`, current folder, encoding, modes, `with`, `csv`, `json`, write to a temporary file then rename, iterators, `yield`.
- By hand: write the `iter` and `next` calls behind a `for` over three lines.
- Build: `read_entries` as a generator. Lab: `tracemalloc`, list against generator.
- Trap: a generator works once; `"w"` empties first; the file closes before a lazy reader ends.

**1.9 Project 1: Spendlog, the script** · `09-project-spendlog-script.md`, `code/project_script/` · new
- `python spendlog.py spending.csv` gives totals, largest first; `--month 2026-03` filters; a bad line stops with file, line and reason, exit code 1.
- Steps: amount, line, file, report, `argparse`. Include a file with three planted errors.
- Pass mark: 10 inputs with the right behaviour in words, among them an empty file, a comma in a note, `1.234`, and `Food` against `food`.
- Discuss: stop at the first bad line, or skip and report?

### Part B. Python for data

**1.10 Classes, dataclasses and type hints** · `10-classes-and-types.md`, `code/classes_lab.py` · 01/06, 01/04b, 03/05
- Open: entries as tuples; after a new field, `entry[2]` means something else.
- Cover: instance, `self`, attribute lookup, `__repr__`, `__eq__`, `@dataclass`, `frozen`, `default_factory`, hints, `X | None`, `Literal`, `Protocol`, inheritance in one page. When a function is enough.
- Explain: `ledger.add(e)` is `Ledger.add(ledger, e)`. Hints do nothing at run time.
- By hand: act as the type checker on a function that may return `None`.
- Build: `Entry` by hand, then as a dataclass; a `Ledger` that refuses entries of zero or less. Trap: a list shared as a class attribute.

**1.11 NumPy arrays and speed** · `11-numpy-arrays.md`, `code/numpy_speed_lab.py` · 01/08, 03/07b
- Open: "this is slow", and the reader guesses which line.
- Cover: `timeit`, `cProfile`; then shape, dtype, strides, views and copies, masks, reshape, whole-array operations, random generator.
- Explain: a list holds references; an array is one block of equal-size numbers that compiled code can walk.
- By hand: a (2, 3) `int64` array is 48 bytes, strides (24, 8), so [1, 2] starts at byte 40. A 10-second program with 8 s in A and 2 s in B: A four times faster gives 4 s; removing B gives 8 s.
- Lab: loop, built-in and array for growing sizes; time the list conversion apart. Trap: slices change the original; `int8` 100 + 100 wraps to -56.

**1.12 Broadcasting** · `12-broadcasting.md`, `code/broadcasting_lab.py` · 01/08, mostly new
- Open: predictions of shape (3, 1) minus targets of shape (3,). No error, wrong number.
- By hand: predictions 1, 2, 3; targets 1, 2, 4. Right mean squared error 1/3. Wrong shape: rows 0 1 9, 1 0 4, 4 1 1, sum 21, mean 21/9.
- Cover: the rule from the right, `axis` as "the axis that disappears", `keepdims`, adding an axis, all pairs of distances.
- By hand: [[10, 20, 30], [40, 50, 60]] has column means 25, 35, 45 and row means 20, 50. Subtracting row means needs (2, 1); (2,) fails.
- Build: `broadcast_shape(a, b)`, checked against NumPy. Lab: category-by-week shares, with an empty week.
- Trap: 10,000 × 10,000 × 100 `float64` is 80 GB. Three or more exercises: "give the shape or say it fails". Figure: stretching.

### Part C. Shell and git

**1.13 The shell** · `13-the-shell.md`, `code/count_categories.sh` · 02/01, 02/02, 02/03, 02/05b
- Open: 300 files in the wrong folder.
- Cover: paths, core commands, globs, quoting, `grep`, `sort`, `uniq -c`, `cut`, `find`, permissions, environment, `PATH`, a script with `set -euo pipefail`.
- Explain: the shell splits, expands, finds the program, starts it, keeps its exit code. Piped programs run together.
- By hand: 640 is 4 + 2, 4, 0. Category counts through `cut`, `sort`, `uniq -c`: food 4, transport 2, home 1, fun 1.
- Trap: `uniq` without `sort`; unquoted spaces; `rm -rf "$DIR/"` with empty `DIR`; `cut` on quoted commas. Windows: WSL. Note old bash and BSD tools on macOS.

**1.14 What a commit stores** · `14-what-a-commit-stores.md`, `code/tiny_git.py` · 02/04
- Open: `report_final_v2_REALLY.py`.
- Main idea: a commit is a snapshot (blob, tree, commit). The diff is worked out when you ask.
- Cover: identity, `init`, index, `add`, `commit`, `status`, `diff`, `log`, `.gitignore`, messages, one idea per commit.
- By hand: three files in one folder, one changed: 3 new objects, two blobs shared.
- Build: SHA-1 of `blob <length>`, a zero byte, the content. `hello` plus newline: length 6, name starts `ce013625`. Compare with `git hash-object`.
- Lab: commit Project 1 in four steps; look inside with `git cat-file`. Trap: secrets stay in history; `.gitignore` does not untrack. Figure: shared blobs.

**1.15 Branches, merges and rebase** · `15-branches-and-merges.md`, `code/make_conflict.sh` · 02/05, 02/05b
- Open: half-finished work blocks an urgent fix.
- Cover: a branch is a file with one commit name; `HEAD`, `switch`, fast-forward, three-way merge, conflicts, rebase, never rebase what others have.
- By hand: base 10, ours 10, theirs 20 gives 20; base 10, ours 15, theirs 20 conflicts; both 15 gives 15. A, B, C on main and D, E from B: 6 commits after a merge, 5 after a rebase.
- Build: the merge rule in Python. Lab: solve a scripted conflict and run the program before committing.
- Trap: a clean merge that is wrong (one side renames a function, the other calls the old name).

**1.16 Undo in git** · `16-undo-in-git.md`, `code/make_mess.sh` · 02/04b
- Open: "I lost my work". Was it ever committed?
- Cover as one decision table (where is it, was it pushed, command, what is lost): `restore`, `--staged`, `--amend`, three resets, `revert`, `stash`, `clean`, `reflog`, leaving a stuck merge.
- By hand: history A, B, C and one unstaged edit: what branch, index and files hold after each reset to B.
- Lab: six accidents. Diagnose, make a safety branch, repair, check. Full answers.
- Trap: `reset --hard` destroys uncommitted edits; plain `stash` leaves new files; a leaked key must be cancelled.

**1.17 GitHub, SSH keys and pull requests** · `17-github-and-pull-requests.md`, no script · 02/06, 02/04b, 03/10
- Open: the first push is refused.
- Cover: remotes, `fetch` against `pull`, tracking, a refused push; SSH keys step by step, passphrase, fingerprint check; HTTPS with a token or `gh`; small pull requests, review, merge buttons, protected branches.
- By hand: toy RSA signature, n = 33, public 3, private 7: 4^7 mod 33 = 16, and 16^3 mod 33 = 4. Say that Ed25519 works differently.
- Lab: improve a poor description; find four problems in a 25-line change. Trap: `--force` on a shared branch; sharing the private file.

### Part D. A package others can trust

**1.18 Packages and environments** · `18-packages-and-environments.md`, `code/where_is_it.py` · 03/01, 03/02, 03/04b
- Open: it works here and fails on a colleague's machine.
- Cover: `sys.path`, what an environment is, uv commands, lockfile, `pyproject.toml`, `src` layout, editable install, entry points, version numbers, docstrings, README. `venv` and `pip` in a short box.
- By hand: A 1 needs C < 2, A 2 needs C >= 2, B 1 needs C < 2. The app needs A and B: A 1, B 1, C 1.x. Read `~=1.4`.
- Lab: which Python, environment and file does an import use? Trap: flat layout hides missing files; install name and import name differ.

**1.19 Tests** · `19-tests.md`, `code/test_spendlog_core.py` · 03/03, 03/04, 03/04b
- Open: a fix for one amount format breaks another.
- Cover: arrange, act, assert; edges; `raises`, `parametrize`, fixtures, `tmp_path`, `monkeypatch`, fakes, coverage.
- By hand: a case table for `parse_amount`. Then 100% line coverage with a bug: two `if` statements, two tests, and only the untested combination fails.
- Build: tests for the core. Break it in five ways and say which test catches each. Property: `parse_amount(format_cents(n)) == n` for 1 to 10,000.
- Trap: a test that repeats the formula; a mock that tests itself; order.

**1.20 Checks that run by themselves** · `20-automatic-checks.md`, `code/ci_example.yml` · 03/05, 03/06, 03/11
- Open: tests exist, but someone forgot to run them.
- Cover: what formatter, linter, type checker and tests can each find; editor, pre-commit, CI; workflow, job, step, matrix, cache, required checks. Use `ruff` and one type checker, with a reason.
- By hand: six bugs against four tools. Then 40 people, 10 pushes a week, checks forgotten once in 20: 20 unchecked pushes a week.
- Build: the workflow line by line, `uv sync --locked`, `contents: read`. Trap: a moving action tag; green checks with no tests; secrets and forks.

**1.21 Settings, secrets and logs** · `21-settings-secrets-logs.md`, `code/settings_and_logs.py` · 03/07, 03/09
- Open: a night failure whose only clue is "here 2".
- Cover: order of sources, checking at start, `.env`, levels, logger names, handlers, JSON lines, request id, what never to log.
- By hand: `workers` 4 by default, 2 in the file, 8 in the environment: 8. Follow one record from child logger to parent. Why `bool("false")` is true.
- Build: `Settings.from_env`, then `pydantic-settings`; a JSON formatter. Trap: secrets in a `repr`; two handlers, double lines.

**1.22 Project 2: Spendlog, the package** · `22-project-spendlog-package.md`, `code/project_package/` · new
- Turn 1.9 into a package with a `spendlog` command. Behaviour stays the same.
- Steps: tests that fix present behaviour **first**, then layout, types, checks, CI, then a monthly limit per category through a pull request. Modules `core.py`, `settings.py`, `cli.py` only.
- Pass mark: a fresh clone installs with one command and tests with one; three planted patches are each caught; no secret in history. Blank report form.

### Part E. Web services

**1.23 How a request travels** · `23-how-a-request-travels.md`, `code/tiny_server.py` · 04/01, 04/02
- Open: "the site is down". Several stages can fail, and each looks different.
- Cover: DNS, TCP, TLS, message layout, methods, safe and idempotent, status families, JSON types, resource names, `curl -v`.
- By hand: at 50 ms each, DNS, TCP, TLS 1.3 and request take 200 ms. Ten requests: 2,000 ms on new connections, 200 + 9 × 50 = 650 ms on one. `{"note": "café"}` is 16 characters and 17 bytes, and `Content-Length` counts bytes.
- Build: a one-request server on a plain socket, for learning only. Trap: 200 with an error inside; a GET that changes data; PATCH need not be idempotent.

**1.24 Calling an API that fails** · `24-calling-an-api.md`, `code/client_lab.py`, `code/flaky_server.py` · 04/03
- Open: a job hangs forever because it has no timeout.
- Cover: `httpx`, connect and read timeouts, what to retry, backoff, jitter, `Retry-After`, pages and cursors, idempotency keys, a total limit.
- By hand: 5 tries, base 0.5 s: waits 0.5, 1, 2, 4, together 7.5 s. Failure 0.2, independent, three tries: 0.008; real failures cluster. Three layers of 3 tries: 27 calls. Delete an item between two pages and find which one is missed.
- Build: `get_with_retry` with sleep passed in; a local server that fails on a fixed plan. Trap: repeating a POST whose reply was lost.

**1.25 A web API with FastAPI** · `25-fastapi-and-validation.md`, `code/service_lab.py` · 04/04, 04/05, 04/06, 04/10
- Open: a handler that trusts its input stores a purchase of -500.
- Cover: uvicorn and ASGI, parameters, Pydantic, separate input and output models, status codes, `HTTPException`, docs page, `TestClient`.
- By hand: follow one `POST /entries` from bytes to `Entry` and back. Place five bad requests: which layer refuses, with which code?
- Build: a 20-line router, then `create_app(data_file: Path) -> FastAPI` with `GET` and `POST /entries`, `GET /totals`. Amounts stay text in JSON; say why.
- Trap: `/entries/latest` after `/entries/{id}`; PATCH that mixes "absent" and "null" (`exclude_unset`).

**1.26 Protecting a service** · `26-protecting-a-service.md`, `code/protected_service.py` · 04/06, 04/08, 04/10
- Open: a stranger fills the file.
- Cover: 401 against 403, random keys stored as hashes and compared in constant time, `Depends` and overrides in tests, lifespan, expected errors, rate limits, CORS and what it does not protect, JWT (signed, not hidden), OAuth in one paragraph.
- By hand: token bucket, 5 places, 1 per second. Five requests at time 0 empty it; at 2 s, 3 requests: 2 pass, 1 gets 429.
- Build: key check and bucket with the clock passed in, tests for none, wrong, right, too many. Trap: secrets in a URL; per-process limits.

**1.27 Async and streaming** · `27-async-and-streaming.md`, `code/async_lab.py` · 04/09, 04/07b, 04/09b
- Open: one slow call in an `async` route, and the health check stops answering.
- Cover: waiting against computing, event loop, `await`, `gather`, timeouts, `def` routes in threads, the GIL, processes, streaming, server-sent events, when a WebSocket is right.
- By hand: waits of 100, 200, 300 ms: 600 in turn, 300 together. Four 2-second computations in `async` routes finish at 2, 4, 6, 8 s.
- Build: a toy event loop from generators; a route that streams an export. Lab: `time.sleep`, `asyncio.sleep` and a `def` route on a local server, watching a second endpoint. Trap: a forgotten `await`; shared data around an `await`.

**1.28 Final project: Spendlog, the service** · `28-final-project-spendlog-service.md`, `code/project_service/` · new
- The 1.22 package behind an API: `GET /health`, `GET /entries` (filter, pages), `POST /entries` (key), `GET /totals`, `GET /export` (streamed). The command still works.
- Explain: append under a lock, one process only (course 3 brings a database); idempotency keys; what the health check proves.
- Five pull requests: read routes, write route, settings and logs, client with retries, CI.
- Pass mark: 15 acceptance tests in words, 20 parallel writes that lose nothing, no secret in repository or logs, green checks on a fresh clone. Blank report form, grading guide, and a page on what breaks first with ten times more users. No deployment (course 9).

## 6. Mistakes in the old material

| Path | Problem |
|---|---|
| `03-.../07b-debugging-and-profiling.md` | Calls `pdb.pm()` inside `except`. In a script this fails, because it needs the last uncaught error. Use `pdb.post_mortem()` or `python -m pdb`. |
| `03-.../01-project-structure.md` | Says the project `name` is how the package is imported. The import name is the folder name. |
| `03-.../02-venvs-and-dependencies.md` | Says an environment holds its own copy of Python. It usually links to one. |
| `03-.../07-logging.md` | Says a fresh logger sends nothing useful. Python shows warnings and above on standard error. |
| `03-.../06-linting-formatting-precommit.md` | "A hundred times faster" with no source. Leave out. |
| `03-.../05-type-hints.md` | Says `ty` is too new for real projects. It has had stable releases since. Check again. |
| `03-.../11-ci-cd-github-actions.md`, `06-...` | Old action and hook versions. `setup-python` is not needed when uv installs Python. `uv sync` in CI should be `--locked`. |
| `02-cli-git/04b-...md` | Gives 90 days for the reflog. A commit that you dropped with `reset` can no longer be reached, and the default for those is 30 days. It should also say that plain `stash` leaves untracked files. |
| `02-cli-git/04-git-fundamentals.md` | Assumes the first branch is `main`. That depends on the git version and settings. Use `git init -b main`. |
| `02-cli-git/06-...md` | Pushes over HTTPS without saying that an account password is refused. |
| `04-.../03-consuming-apis.md` | The comment on `backoff_factor=0.5` lists sleeps of 0.5, 1, 2, 4. In urllib3 2.6.1 the first retry has no wait, then 1, 2, 4, 8. |
| `04-.../08-auth-and-security.md` | Compares keys with `in`. Use `secrets.compare_digest`. Suggests `python-jose` first; prefer a maintained library. Reads `Retry-After` with `int`, but it may be a date. |
| `04-.../06-errors-dependencies-middleware.md` | Turns every `ValueError` into a 400. That hides your own bugs as user errors and may show internals. Handle your own exception type only. |
| `04-.../10-testing-docs-versioning.md` | `TestClient(app)` without `with` does not run the lifespan code, so a model loaded at start is missing. The stub returns a list, but the route calls `.argmax()` on it. The override replaces `get_model`, which the 04/07 route never uses. |
| `04-.../09-async-and-concurrency.md` | Says a thread pool makes computing safe. It keeps the loop answering, but pure Python work still shares the GIL. |
| Both foundation lessons on NumPy and speed | "Tens or hundreds of times faster" without a measurement. Explain why, and let the reader measure. |

## 7. Facts to check

Seen on 23 December 2026. Open the page again before you write.

| Fact | Where |
|---|---|
| Python 3.15 is out; 3.10 has reached end of life. Use 3.12 as the lowest version. | https://devguide.python.org/versions/ |
| uv 0.14.0; `uv init` uses the `uv_build` backend; `--lib` and `--package` | https://docs.astral.sh/uv/concepts/projects/init/ |
| uv in GitHub Actions: its guide pins actions to full commits (checkout 7.x, setup-uv 10.x) and uses `uv sync --locked` | https://docs.astral.sh/uv/guides/integration/github/ |
| Pinning and permissions in workflows | https://docs.github.com/en/actions/reference/security/secure-use |
| ruff 0.17.8, ruff pre-commit hook v0.17.8 | https://github.com/astral-sh/ruff-pre-commit |
| `ty` 1.5.0, listed as stable on PyPI | https://docs.astral.sh/ty/ |
| FastAPI 0.168 needs Python 3.11 or newer. It has had its own `EventSourceResponse` in `fastapi.sse` since 0.135, so `sse-starlette` is not needed. | https://fastapi.tiangolo.com/tutorial/server-sent-events/ |
| A missing `X-API-Key` gives 401 in FastAPI 0.135.1 (tested). Some older versions gave 403. | https://fastapi.tiangolo.com/tutorial/security/ |
| `TestClient` and lifespan | https://starlette.dev/lifespan/ |
| httpx 0.29, Pydantic 2.14, pytest 9.2, NumPy 2.5 | each project's release page |
| Methods, status codes, idempotency, `Retry-After` | https://www.rfc-editor.org/rfc/rfc9110.html |
| Broadcasting rules | https://numpy.org/doc/stable/user/basics.broadcasting.html |
| Git objects | https://git-scm.com/book/en/v2/Git-Internals-Git-Objects |
| Reflog times (90 and 30 days) | https://git-scm.com/docs/git-gc |
| SSH key steps and GitHub's fingerprints | https://docs.github.com/en/authentication/connecting-to-github-with-ssh |
| Free-threaded Python: whether it is still a separate build | https://docs.python.org/3/howto/free-threading-python.html |
