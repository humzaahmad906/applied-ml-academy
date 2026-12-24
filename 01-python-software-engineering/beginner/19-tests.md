# 1.19 Tests

You already test your programs. You run them, look at the result, and nod. The trouble is that you do it once, for the case you had in mind. A **test** is that same check written down as code, so that it can be repeated in seconds after every change, by anybody.

By the end you will be able to:

- choose cases from a table instead of from habit
- write tests with pytest: `raises`, `parametrize`, fixtures
- replace the outside world with a small fake
- say what coverage tells you, and what it cannot
- check that your tests would notice a bug

**You need:** functions from [lesson 1.6](06-functions-and-modules.md), exceptions from [lesson 1.7](07-errors-and-debugging.md) and files from [lesson 1.8](08-files-and-iterators.md). **Time:** about 2 hours with the lab.

We test the core of Spendlog, [`code/spendlog_core.py`](../code/spendlog_core.py). The finished tests are in [`code/test_spendlog_core.py`](../code/test_spendlog_core.py). Facts about pytest were checked on 23 December 2026, for version 9.2.

## 1. The problem: a repair that breaks something

Here is a first version of a function that turns the text of an amount into whole cents:

```python
def parse_amount(text):
    whole, _, part = text.partition(".")
    return int(whole) * 100 + int(part or 0)
```

`partition` cuts the text at the first point. For `"12.50"` we get 12 and 50, so 1200 + 50 = 1250. For `"3"` the part is empty, so 300. Both are right.

Then a user types `"0.5"` and gets 5 cents instead of 50. You see the cause: the 5 means five tenths. So you multiply the part by 10, try `"0.5"`, get 50, and go home.

| Text | Should be | First version | After the repair |
|---|---|---|---|
| `3` | 300 | 300 | 300 |
| `0.5` | 50 | **5** | 50 |
| `12.50` | 1250 | 1250 | 1200 + 500 = **1700** |

The repair broke the case that everybody uses. You did test, but only the case that you were thinking about. The right repair fills the part with zeros up to two digits, `part.ljust(2, "0")`, so that `"5"` becomes `"50"` and `"50"` stays.

People do not repeat old checks by hand. A computer does. **Tests keep checking the things you have stopped thinking about.**

## 2. What a test is

In **pytest**, a test is a function whose name starts with `test_`, in a file whose name starts with `test_`:

```python
from spendlog_core import parse_amount


def test_half_is_fifty_cents():
    text = "0.5"                  # arrange: prepare the input

    cents = parse_amount(text)    # act: call the thing you test

    assert cents == 50            # assert: compare with what you expect
```

`assert` does nothing if the expression is true and raises `AssertionError` if it is false. The three steps have names, **arrange, act, assert**. When a test is hard to read, one of the three is usually mixed into another.

The name says what should be true, because it is the first thing somebody reads when the test fails. `test_half_is_fifty_cents` tells them something. `test_parse_2` does not.

### Build a tiny pytest

There is no magic in a test runner. This one works:

```python
import inspect


def run(names, fixtures):
    """names: the names in a test file, usually globals(). Return how many tests failed."""
    failed = 0
    for name, test in list(names.items()):
        if not name.startswith("test_"):
            continue
        try:
            wanted = inspect.signature(test).parameters
            test(**{one: fixtures[one]() for one in wanted})
        except Exception as error:
            failed += 1
            print("FAILED", name, repr(error))
    return failed
```

It keeps the names that start with `test_` and calls each one inside a `try`, so one failure does not stop the others. If the test ends without an exception, it passed. **That is the definition of passing: nothing was raised.** A test without an `assert` therefore passes as long as nothing crashes, even if the answer is wrong.

The two lines with `wanted` read the parameter names of the test and prepare a value for each. We need them in section 5.

pytest does the same and adds comfort. It finds the files for you. It also rewrites the `assert` lines in test files before running them, which is how a failure can show you both sides of the `==`.

> Run it yourself: `uv run --with pytest pytest code/test_spendlog_core.py`

`--with pytest` borrows the package for one run. In a project of your own, record it with `uv add --dev pytest`, as in [lesson 1.18](18-packages-and-environments.md). Add `-v` to see each test by name, `-x` to stop at the first failure, or `-k amount` to run only the tests with "amount" in their name. The exit code is 0 only if everything passed, and automatic checks rely on that.

## 3. Choosing the cases

There are endless possible inputs, and most of them teach you nothing. If `"12.50"` works, `"12.51"` will too. So we split the inputs into **groups that should be treated the same way**, take one from each, and then add the **edges**, where one group ends and the next begins. Bugs collect at edges, because that is where a `<` should have been a `<=`.

Do it on paper before you look at the code. For `parse_amount`, the promise is: text with at most two decimals, greater than zero, in; whole cents out; `ValueError` for anything else.

| Group | Example | Expect | Why this one |
|---|---|---|---|
| two decimals | `12.50` | 1250 | the common case |
| no point | `3` | 300 | the part is empty |
| one decimal | `0.5` | 50 | the bug from section 1 |
| zero after the point | `0.05` | 5 | the 0 must not get lost |
| smallest allowed | `0.01` | 1 | edge |
| hard for `float` | `19.99` | 1999 | see [lesson 1.2](02-names-and-objects.md) |
| zero | `0` | error | the other side of the edge |
| below zero | `-1` | error | |
| too many decimals | `1.234` | error | rounding would hide a mistake |
| comma | `1,50` | error | must not become 150 |
| not a number | `abc`, empty text | error | |

Each row has a reason. If you cannot give one, drop the row.

The table also shows what the promise **leaves open**. Is `" 3 "` with spaces fine? What about `"1_000"`, which Python's own `int` accepts? Somebody has to decide. After that, the test is the written decision.

## 4. Many cases, and expected errors

A dozen near copies of one function are hard to read. `parametrize` runs one test body with many inputs:

```python
@pytest.mark.parametrize(
    ("text", "cents"),
    [("12.50", 1250), ("3", 300), ("0.5", 50), ("0.05", 5), ("0.01", 1), ("19.99", 1999)],
)
def test_parse_amount_accepts(text, cents):
    assert parse_amount(text) == cents
```

This is six tests, and each is reported on its own. That is better than a loop in one test, which stops at the first failure and hides the rest. "Only `0.5` fails" and "all of them fail" have different causes.

For an error, the test passes only if the error comes:

```python
@pytest.mark.parametrize("text", ["", "abc", "-1", "0", "0.00", "1.234", "1,50"])
def test_parse_amount_refuses(text):
    with pytest.raises(ValueError):
        parse_amount(text)
```

Two warnings about `raises`:

- **Keep one call inside the block.** The block ends at the first exception, so lines after it never run. And if the preparation raises the same kind of error, the test passes for the wrong reason.
- **It accepts subclasses.** `BadLine` is a kind of `ValueError`, so `raises(ValueError)` would accept it. Name the most exact type. If the message matters, check it as well. For `read_entries`, the file name and line number are part of the promise, so our tests look for them.

### A rule instead of examples

Some truths hold for every input. If you write an amount as text and read it back, you must get the same amount:

```python
def test_amount_survives_a_round_trip():
    for cents in range(1, 10_001):
        assert parse_amount(format_cents(cents)) == cents
```

This is a **property**. Here the loop is right: 10,000 separate reports would help nobody, and the failing `cents` is in the message.

A property covers many inputs, but it does not replace the examples:

- **It sees only what `format_cents` writes.** That is always two decimals, never `"0.5"`. The bug from section 1 passes this test.
- **Two mistakes can cancel out.** If one function wrote 1250 as `"1250"` and the other read `"1250"` as 1250, the round trip would be perfect and every report wrong.

Libraries such as Hypothesis invent the inputs for you and then look for a small one that fails. Start with a loop.

### Markers: run some of the tests

One test reads a file of a million lines and takes a minute. If it runs each time, people stop running the tests. You have already used a **marker**, `parametrize`. You can also invent one, as a label:

```python
@pytest.mark.slow
def test_a_million_lines():
    ...
```

Then `pytest -m "not slow"` leaves it out while you work, and plain `pytest` in the automatic checks runs everything. Write your markers down in `pyproject.toml`:

```toml
[tool.pytest]
strict_markers = true
markers = ["slow: takes more than a few seconds"]
```

Without `strict_markers`, a misspelled `@pytest.mark.solw` gives only a warning, and the slow test runs each time. With it, pytest stops. (This table needs pytest 9. Older projects use [`[tool.pytest.ini_options]`](https://docs.pytest.org/en/stable/reference/customize.html).) A marked test that no command ever runs is a dead test, so check that some job runs without the filter.

## 5. Fixtures: preparing without copying

Several tests need a file with the eight example lines. A **fixture** is a function that prepares something. A test asks for it by using its name as a parameter:

```python
@pytest.fixture
def spending_file(tmp_path):
    path = tmp_path / "spending.csv"
    path.write_text(EIGHT_LINES, encoding="utf-8")
    return path


def test_totals_of_the_example_file(spending_file):
    result = totals(read_entries(spending_file))

    assert result == {"food": 4500, "transport": 600, "home": 6400, "fun": 1500}
```

Nobody seems to call `spending_file`. pytest does, exactly as our tiny runner did: it reads the parameter names, calls the function with that name, and passes in the result. A fixture can ask for other fixtures. `tmp_path` comes with pytest and is a new empty folder on disk for every test.

The expected numbers were added up by hand from the eight lines. For food: 1250 + 480 + 2130 + 640 = 4500.

By default, a fixture runs again **for each test**. That is the important part. Every test gets a fresh file, so a test that adds a ninth line cannot disturb another one. When preparing is slow, `@pytest.fixture(scope="module")` shares one result, but then no test may change it.

If something must be cleaned up, use `yield` instead of `return`. The lines after `yield` run when the test is over, even if it failed. Fixtures that several files need go into a file called `conftest.py`, which pytest reads by itself.

## 6. Replacing the outside world

A test should give the same answer every time. The clock, the network, random numbers and environment variables do not. There are two ways to deal with them.

**First choice: pass it in.** Say we want a message when a category goes over its limit:

```python
def warn_if_over(total, limit, send):
    if total > limit:
        send(f"over the limit by {format_cents(total - limit)}")


def test_warns_above_the_limit():
    sent = []
    warn_if_over(4500, 4000, sent.append)
    assert sent == ["over the limit by 5.00"]


def test_is_quiet_at_the_limit():
    sent = []
    warn_if_over(4000, 4000, sent.append)
    assert sent == []
```

In the real program, `send` sends an email. In the test, it adds the message to a list. That list is a **fake**: a simple stand-in that really works, but stays in memory. No library is needed, because the function takes what it depends on as an argument. The same trick works for time: pass in `today` instead of calling `date.today()` deep inside.

**Second choice: replace it for a moment.** Some things are not passed in, such as environment variables. The fixture `monkeypatch` changes them and puts everything back afterwards:

```python
def data_file():
    return Path(os.environ.get("SPENDLOG_FILE", "spending.csv"))


def test_data_file_from_the_environment(monkeypatch):
    monkeypatch.setenv("SPENDLOG_FILE", "/tmp/other.csv")
    assert data_file() == Path("/tmp/other.csv")


def test_data_file_has_a_default(monkeypatch):
    monkeypatch.delenv("SPENDLOG_FILE", raising=False)
    assert data_file() == Path("spending.csv")
```

The second test removes the variable first. Otherwise it would fail on the machine of anybody who has set it.

`monkeypatch.setattr(module, "name", replacement)` does the same for a function. Replace the name **where it is used**. After `from spendlog_core import totals` in `report.py`, there are two labels on one function ([lesson 1.2](02-names-and-objects.md)). Moving the label in `spendlog_core` does nothing to the one in `report`.

A **mock** is a stand-in that also records how it was called, so the test can check the calls. Python has them in `unittest.mock`. Use them at the border of your program, where a call leaves it. Inside, check results.

### A mock, step by step

Here the function does not take `send` as an argument. It imports it, as much older code does:

```python
# report.py
from spendlog_mail import send_mail


def warn_by_mail(total, limit):
    if total <= limit:
        return "nothing to say"
    try:
        send_mail("me@example.com", f"over by {total - limit} cents")
    except OSError:
        return "not sent"
    return "sent"
```

`patch` puts a mock in the place of a name, for the length of the `with` block:

```python
from unittest.mock import patch

from report import warn_by_mail


def test_sends_one_mail():
    with patch("report.send_mail", autospec=True) as send_mail:
        assert warn_by_mail(4500, 4000) == "sent"
    send_mail.assert_called_once_with("me@example.com", "over by 500 cents")


def test_mail_server_is_down():
    with patch("report.send_mail", autospec=True, side_effect=ConnectionError):
        assert warn_by_mail(4500, 4000) == "not sent"
```

Four things to see:

- **The place.** We patch `report.send_mail` and not `spendlog_mail.send_mail`, for the reason given above: `report` has its own label.
- **The record.** `assert_called_once_with` fails if there was no call, a second call, or a call with other arguments.
- **The failure.** `side_effect` makes the mock raise. This is the best use of a mock: a broken mail server is hard to order for a test. (`ConnectionError` is a kind of `OSError`.)
- **`autospec=True`** gives the mock the same parameters as the real function. A plain mock accepts every call. If somebody adds a third required parameter to `send_mail`, the real program breaks, and a test with a plain mock stays green.

If a value is needed back, set `return_value=...` in the same way. If you need five patches for one test, the function does too much. Pass things in instead.

### Tests for `async` functions (optional)

> Optional. Come back to this after lesson [1.33](../intermediate/33-async-and-streaming.md).

pytest cannot run an `async def` test by itself, and reports it as failed. For a single one, start the event loop in an ordinary test. Here `load_both` is an `async` function that fetches two amounts:

```python
import asyncio


def test_two_calls_together():
    assert asyncio.run(load_both()) == [1250, 480]
```

If you have many, the plugin [pytest-asyncio](https://pytest-asyncio.readthedocs.io/en/stable/concepts.html) runs tests marked with `@pytest.mark.asyncio`, each in an event loop of its own. For the routes of a web service you need neither, because FastAPI's test client starts the loop for you. `patch` helps here too: for an `async` function it makes a mock that can be awaited.

## 7. What coverage can tell you

**Coverage** is the share of your lines that ran during the tests. Work through this example:

```python
def daily_average(total, days, skip_first=False, skip_today=False):
    if skip_first:
        days = days - 1
    if skip_today:
        days = days - 1
    return total // days


def test_skip_first():
    assert daily_average(600, 2, skip_first=True) == 600


def test_skip_today():
    assert daily_average(600, 2, skip_today=True) == 600
```

Which lines run?

| Line | `test_skip_first` | `test_skip_today` |
|---|---|---|
| `if skip_first:` | runs, true | runs, false |
| first `days = days - 1` | runs | |
| `if skip_today:` | runs, false | runs, true |
| second `days = days - 1` | | runs |
| `return total // days` | runs | runs |

Every line ran at least once, so line coverage is 100%. **Branch coverage** also asks whether each `if` went both ways. It did, so that is 100% too.

Now use both options on the second day of the month: 2 - 1 - 1 = 0, and the program divides by zero. No test tried the combination. Two `if` statements give 2 × 2 = 4 paths through the function, and we took two. With ten there would be 2 to the power 10, which is 1,024, so nobody tests every path. You pick the combinations that touch the same value, like `days` here.

There is a worse case. Delete both `assert` words, and the lines still run. Coverage stays at 100%, and nothing is checked.

So read it in one direction only. **A line that never ran is certainly untested. A line that ran may still be untested.** Use the report to find forgotten places, often the error handling, and do not make the percentage a target.

> Run it yourself: `uv run --with pytest --with pytest-cov pytest --cov=spendlog_core --cov-branch --cov-report=term-missing code/test_spendlog_core.py`

Look at the column of missing lines, not at the percentage. For each missing line, ask what input would reach it and whether a mistake there would hurt somebody. If yes, write that test. If no, leave it.

## 8. Lab: test the tests

Coverage cannot say whether your tests would notice a bug. There is a direct way to find out: put a bug in and look.

We compare the correct core with five broken versions, using the same test file. The rule that keeps this honest: write down which test you expect to fail **before** each run. Commit first, so that `git restore code/spendlog_core.py` brings the file back. (If you have the course as a ZIP file, make a copy of the file in place of the commit.)

| | Change in `spendlog_core.py` |
|---|---|
| 1 | in `parse_amount`, compute `cents = int(float(text) * 100)` |
| 2 | in `parse_amount`, write `if cents < 0:` instead of `if cents == 0:` |
| 3 | in `parse_line`, use `fields = line.split(",")` instead of the `csv` reader |
| 4 | in `read_entries`, remove `start=1` |
| 5 | in `totals`, store `entry.cents` without adding the old value |

> Run it yourself after each change: `uv run --with pytest pytest code/test_spendlog_core.py`

How to read each run:

- **One or a few tests fail, and their names describe the bug.** This is what you want.
- **Nothing fails.** You found a hole. Write the missing test and see it fail on the broken version. Then restore the file and see it pass.
- **Nearly everything fails.** The bug is caught, but the names do not help to find it. Look for the smallest failing test first.
- **Another test than you expected fails.** Find out why. Either you misread the code, or the test checks something else than its name says.

Make your own list before you open this one.

<details>
<summary>Which test catches which change?</summary>

1. `test_parse_amount_accepts` with `19.99`, because 19.99 as a float is slightly too small and `int` cuts it to 1998. The round trip catches it as well, since it passes through 19.99 on its way.
2. `test_parse_amount_refuses` with `0` and with `0.00`. No other test uses a zero amount.
3. `test_parse_line_reads_all_fields`: the note `"bread, milk"` becomes two fields. So do the tests that use the example file, because line 5 has the same note.
4. `test_error_names_file_and_line`. Only this test looks at the number.
5. `test_totals_of_the_example_file`. Food would be 640, the last purchase, instead of 4500. `test_totals_of_nothing` still passes, which is why one easy case is never enough.
</details>

This method is called **mutation testing**. Tools can make the changes for you, but five by hand on your most important function already teach a lot.

### Bugs from real life

When a user reports a bug, write the test first. Run it and **see it fail**. Then repair the code and see it pass. If the test passes before the repair, it does not test the bug. Keep it forever: this mistake was made once, so it can be made again.

Some people write every test before the code, which is called test-driven development. It works well when the promise is clear, and badly while you are still finding out what you want.

## 9. Tests that lie

**A test that repeats the formula.**

```python
def test_amount():
    assert parse_amount("19.99") == int(float("19.99") * 100)
```

If the code has the same mistake, both sides are 1998 and the test passes. Correct code fails it. The expected value must come from somewhere else: a sum by hand, a known example, a second method. Write `1999`.

**A mock that tests itself.**

```python
def test_totals(monkeypatch):
    monkeypatch.setattr(spendlog_core, "totals", lambda entries: {"food": 4500})
    assert spendlog_core.totals([]) == {"food": 4500}
```

This replaces the function under test and then checks the replacement. In a long test with six mocks, the same mistake is hard to see.

**A test that needs another one first.**

```python
entries = []


def test_add():
    entries.append(parse_line("2026-03-01,food,12.50"))
    assert len(entries) == 1


def test_total():
    assert totals(entries) == {"food": 1250}
```

`test_total` works only after `test_add`. Run it alone with `pytest test_file.py::test_total` and it fails. The cause is a list that both share. A fixture gives each test its own.

**A test that fails now and then.** Look for the clock, a random number, the network, or the order of a set. Do not simply run it again.

And do not test everything. Skip Python itself, other people's libraries, and private details. A test should break when the behaviour changes, not when you rename a helper. Start with functions that take values and return values, and with the code where a mistake costs the most.

## Exercises

**1. Predict.** How many tests does pytest report for `test_parse_amount_accepts` if you add `("7.00", 700)`? What if somebody writes `("7.00", 7)` by mistake?

**2. Change.** `format_cents` has no example test of its own. Write one with `parametrize`. Choose at least four values and give the reason for each.

**3. Fix.** This test passes, whatever `parse_line` does with the date. Why? Repair it.

```python
def test_bad_date():
    with pytest.raises(ValueError):
        amount = parse_amount("0")
        parse_line("2026-02-30,food,12.50")
```

**4. Write.** Describe in tests, then write: `largest(entries)` returns the entry with the most cents. If two are equal, the earlier one in the list wins. An empty list raises `ValueError`.

**5. Find the hole.** Someone changes `parse_line` so that it no longer makes the category lower case. Which test in the file notices? Then someone changes `append_entry` so that it overwrites the file instead of adding to it. Which test notices, and at which `assert`?

**6. Explain.** A team must reach 90% coverage before each release. What good and what harm can this do? Suggest a better rule.

<details>
<summary>Answers</summary>

**1.** Seven, one for each pair. With the mistake there are still seven, and one fails, because 700 is not 7. Here the test is wrong and the code is right. A failing test says only that the two disagree.

**2.**

```python
@pytest.mark.parametrize(
    ("cents", "text"),
    [(0, "0.00"), (5, "0.05"), (50, "0.50"), (99, "0.99"), (100, "1.00"), (1250, "12.50")],
)
def test_format_cents(cents, text):
    assert format_cents(cents) == text
```

0 is the lowest allowed value. 5 needs a filling zero. 50 must keep its last zero. 99 and 100 are the two sides of an edge. 1250 is the common case.

**3.** `parse_amount("0")` raises `ValueError`, so the block ends there and `parse_line` is never called. The type is also too wide. Repair:

```python
def test_bad_date():
    with pytest.raises(BadLine):
        parse_line("2026-02-30,food,12.50")
```

**4.**

```python
def make(cents, note=""):
    return Entry(date(2026, 3, 1), "food", cents, note)


def test_largest_of_three():
    assert largest([make(5), make(30), make(12)]) == make(30)


def test_first_wins_when_equal():
    assert largest([make(30, "first"), make(30, "second")]).note == "first"


def test_largest_of_nothing():
    with pytest.raises(ValueError):
        largest([])


def largest(entries):
    return max(entries, key=lambda entry: entry.cents)
```

Python's `max` returns the first of several equal items and raises `ValueError` for an empty list, so one line is enough. The notes are needed, because without them the two equal entries could not be told apart.

**5.** `test_parse_line_reads_all_fields`, because its line contains ` Food ` with a capital letter and spaces. The other tests use lower case already. For the second change, `test_appended_entry_can_be_read_back` fails at `len(entries) == 9`: only one entry is left. The last `assert` alone would have passed, since the new entry is still the last one.

**6.** Good: nobody can forget a whole module, and a sudden drop is a useful question. Harm: easy lines get tested first, tests without checks count fully, and the hard 10% may be the error handling. Better: every bug repair comes with a test that failed before, new code is reviewed together with its tests, and the list of missing lines is read by a person.
</details>

## Check yourself

<details>
<summary>What exactly makes a test pass?</summary>

It ends without an exception. A test with no `assert` passes whenever the code does not crash.
</details>

<details>
<summary>Why does a fixture run again for each test?</summary>

So that no test sees what another one changed. Then tests can run alone and in any order.
</details>

<details>
<summary>All lines and all branches are covered. What can still be wrong?</summary>

A combination of branches that no test tried, an input group that nobody thought of, or tests that run the code without checking the answer.
</details>

<details>
<summary>When do you use a fake?</summary>

Where the code meets something slow, changing or expensive: network, clock, email. Not for your own calculations.
</details>

## Summary

- Tests repeat the checks that you have stopped thinking about.
- Choose cases by groups and edges, on paper, with a reason for each.
- Pass dependencies in, and a fake can be as small as a list.
- Coverage shows what was never run. It does not show that anything was checked.
- To test your tests, break the code and see which test complains.

**Next: [1.20 Reading Code You Did Not Write](20-reading-code-you-did-not-write.md).** You can test your own code now. At work, most of the code is not yours. Next you learn to find your way in a program that somebody else wrote.

## Further reading

- pytest: [fixtures](https://docs.pytest.org/en/stable/how-to/fixtures.html), [parametrize](https://docs.pytest.org/en/stable/how-to/parametrize.html) and [monkeypatch](https://docs.pytest.org/en/stable/how-to/monkeypatch.html).
- [Branch coverage](https://coverage.readthedocs.io/en/latest/branch.html), in the documentation of coverage.py.
- [Hypothesis](https://hypothesis.readthedocs.io/en/latest/), for properties with invented inputs.
