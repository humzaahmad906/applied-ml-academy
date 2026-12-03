# Homework: Module 03, Software Engineering Practices

One block per lesson. Read the lesson first, then do the task.

## 01. Project Structure and Python Packaging

Lesson: [01-project-structure.md](01-project-structure.md)

Create a new folder for a small project and give it the src-layout skeleton shown above: a `src/` directory containing a package with `__init__.py` and a `core.py` holding one simple function (say, `def add(a, b): return a + b`), plus a `tests/` folder and a `README.md`. Write a `pyproject.toml` with a `[project]` table (pick a name, version, and `requires-python`) and a `[build-system]` table using hatchling. Run `pip install -e .` from the project root, then open a Python shell and confirm you can `from mypackage.core import add` and call it. Change the function, and confirm the change is visible without reinstalling.

## 02. Virtual Environments and Dependency Management

Lesson: [02-venvs-and-dependencies.md](02-venvs-and-dependencies.md)

Create a fresh project with `uv init`, then add two dependencies with `uv add` (try `requests` and `rich`). Open the generated `pyproject.toml` and confirm they appear under `dependencies`, then open `uv.lock` and notice how many packages it pins — far more than the two you named, because it locks their dependencies too. Write a tiny `main.py` that imports one of the libraries and prints something, and run it with `uv run python main.py`. Finally, add a `.python-version` file containing `3.12`, delete the `.venv` folder, run `uv sync`, and watch uv rebuild the exact same environment from the lockfile.

## 03. Testing with pytest: The Fundamentals

Lesson: [03-pytest-fundamentals.md](03-pytest-fundamentals.md)

Take the `add` function from Lesson 01's project (or write a small `math_utils.py` with `add` and a `safe_divide` that raises on a zero divisor). Create `tests/test_math_utils.py` and write four tests: two for `add` covering a normal case and an edge case (adding zero or a negative), and two for `safe_divide` — one checking a normal division and one using `pytest.raises` to confirm dividing by zero raises `ZeroDivisionError`. Run `pytest -v` and read the output. Then deliberately break `add` (make it subtract) and run the tests again to see exactly how pytest reports a failure.

## 04. Fixtures, Parametrize, and Test Organization

Lesson: [04-fixtures-and-parametrize.md](04-fixtures-and-parametrize.md)

Take a test file from Lesson 03 and refactor it. First, pull any repeated sample data into a `@pytest.fixture` and have your tests receive it as a parameter. Next, convert a group of near-identical tests into a single `@pytest.mark.parametrize` case covering at least four input combinations, including an edge case. Add a `@pytest.mark.slow` marker to one test and confirm `pytest -m "not slow"` skips it. Finally, install `pytest-cov` and run `pytest --cov=src --cov-report=term-missing`; look at the missing lines and write one more test that covers a path you had left untested.

## 04b. Docstrings and Test Doubles

Lesson: [04b-docstrings-and-mocking.md](04b-docstrings-and-mocking.md)

Take a function that calls an external HTTP API (write a small one if you don't have it, like the `current_temp` example above). First, give it a complete Google-style docstring with `Args`, `Returns`, and `Raises`, and confirm `help(your_func)` prints it. Then write three tests: one using `@patch` to mock the HTTP client with a `MagicMock` and `assert_called_once_with` on the URL and params; one using `monkeypatch.setenv` to supply a fake API key; and one using `responses` (or `respx` if your code uses `httpx`) to fake the wire response. Finally, look at your `@patch` test and check you are asserting on the boundary call and the returned result — not on any internal helper. See Lessons 03 and 04 for the unit-testing and fixture foundations these build on.

## 05. Type Hints and Static Analysis

Lesson: [05-type-hints.md](05-type-hints.md)

Take a small module you have written — the `math_utils.py` from earlier lessons is perfect — and add type hints to every function signature: annotate the parameters and the return types, using built-in generics and `| None` where a function can return nothing. Add `from __future__ import annotations` at the top. Install mypy (`uv add --dev mypy`), add a `[tool.mypy]` section to your `pyproject.toml`, and run `mypy src/`. Fix anything it flags. Then deliberately introduce a bug — pass a `str` to a function expecting an `int` somewhere — and confirm mypy catches it before you ever run the code.

## 06. Linting, Formatting, and Pre-commit Hooks

Lesson: [06-linting-formatting-precommit.md](06-linting-formatting-precommit.md)

In one of your existing projects, add ruff as a dev dependency (`uv add --dev ruff`) and add `[tool.ruff]`, `[tool.ruff.lint]`, and `[tool.ruff.format]` sections to your `pyproject.toml`, selecting the `E`, `F`, `I`, and `UP` rule sets. Run `ruff check` and read what it finds, then run `ruff check --fix` and `ruff format` and watch it clean up. Next, create a `.pre-commit-config.yaml` using the `astral-sh/ruff-pre-commit` hooks (check-before-format, version pinned), run `pre-commit install`, and then deliberately commit a file with an unused import. Confirm that the commit is blocked or the import is stripped automatically before your code reaches the repository.

## 07. Logging Done Right

Lesson: [07-logging.md](07-logging.md)

Take a small script you have written — anything with a few functions. Replace every `print()` with logging: add `logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(name)s %(message)s")` at the top and a module logger via `getLogger(__name__)`. Assign each old print a level: DEBUG for internal detail, INFO for normal progress, WARNING or ERROR for anything that went wrong. Run it once at `level=logging.DEBUG` and watch every line appear, then change one word to `level=logging.INFO` and watch the debug lines vanish without touching anything else. Finally, `uv add structlog`, rewrite two of your INFO lines as `structlog` events with key–value fields, and compare how the two styles read.

## 07b. Debugging and Profiling

Lesson: [07b-debugging-and-profiling.md](07b-debugging-and-profiling.md)

Save the `slow.py` example above and profile it: `python -m cProfile -o run.prof slow.py`, then `snakeviz run.prof`, and confirm with your own eyes that `slow_square_sum` dominates while `fast_lookup` is invisible — the measurement, not your intuition, names the hotspot. Now open the file in your IDE, set a breakpoint inside `slow_square_sum`, make it conditional on `i == 25000`, run under the debugger, and inspect `result` at that iteration in the variables pane. Finally, install `scalene` (`uv add scalene`) and run `scalene slow.py`; note how it attributes both time and memory to individual lines, and compare what it tells you against the cProfile result. When they agree, you have found the one line worth optimizing — and everything else, you now know to leave alone.

## 08. Error Handling and Exceptions

Lesson: [08-error-handling.md](08-error-handling.md)

Write a function `load_config(path)` that opens a JSON file and returns its contents as a dict. Define a custom exception `ConfigError(Exception)`. Inside the function, use `try`/`except`/`else`/`finally` (or a `with` block) to handle two cases distinctly: a missing file and a file that contains invalid JSON. In each case, log the problem with `logger.exception(...)` and then `raise ConfigError(...)` with a clear message that names the path. Call it three times — once with a valid file, once with a path that does not exist, once with a file containing broken JSON — and observe how each failure produces a precise, informative traceback instead of a silent `None`.

## 09. Configuration and Secrets Management

Lesson: [09-config-and-secrets.md](09-config-and-secrets.md)

Create a small project with `uv init`. Add a `.env` file with `APP_DATABASE_URL=postgresql://localhost/dev` and `APP_DEBUG=true`, add `.env` to `.gitignore`, and create a matching `.env.example` with the keys but blank values. Then `uv add pydantic-settings` and write a `Settings(BaseSettings)` class with `SettingsConfigDict(env_prefix="APP_", env_file=".env")`, a required `database_url: str`, and a `debug: bool = False`. Instantiate it and print the values, confirming `debug` is a real boolean. Finally, comment out `database_url` in your `.env` and run again — watch pydantic raise a clear validation error at startup instead of failing mysteriously later.

## 10. Code Review and Pull-Request Discipline

Lesson: [10-code-review-and-prs.md](10-code-review-and-prs.md)

Take a change you have made recently — even a small one — and write the pull-request description you *would* open for it, without opening anything. Give it a precise title, then a body that explains the why: what problem it solves, the approach you took, one alternative you considered and rejected, and how you tested it. Then put on the reviewer's hat and read your own diff against the checklist above (tests, types, error handling, logging, config, dependencies), writing at least two review comments phrased as genuine questions and marking one of them "Nit:". Notice how much clearer the change becomes once you have had to justify it to an imagined reader.

## 11. CI/CD with GitHub Actions

Lesson: [11-ci-cd-github-actions.md](11-ci-cd-github-actions.md)

In a small `uv`-managed project that has at least one test, create the file `.github/workflows/ci.yml` with the minimal workflow shown above. Push it to a GitHub repository and open a pull request; watch the Actions tab run checkout, `uv sync`, `ruff check`, and `pytest` on a clean Ubuntu runner. Deliberately introduce a failing test or an unformatted line, push again, and confirm the check turns red and the PR reports the failure. Then fix it and watch it go green. As a stretch, add a `strategy.matrix` for Python 3.11 and 3.12 and confirm the job now runs twice, and add the status badge to your README.
