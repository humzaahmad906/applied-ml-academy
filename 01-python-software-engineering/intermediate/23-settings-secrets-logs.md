# 1.23 Settings, Secrets and Logs

At three in the morning a job on a server stops. In the morning you open its output to find out why. There is one line:

```text
here 2
```

Somebody once wrote `print("here 2")` while looking for a different bug. It does not say when, in which file, for which user, or what went wrong. You cannot ask the program, because it is gone. All you have is what it wrote down.

Then you find the cause: the job had a wrong setting since the start of the evening. It noticed six hours later. This lesson repairs both faults. A program should refuse bad settings **at once**, and it should leave notes that a stranger can use.

By the end you will be able to:

- load settings from several places and say which one wins
- keep secrets out of the code, the logs and the error messages
- follow one log message through Python's `logging`, step by step
- write logs as JSON lines, with an id that ties one request together

**You need:** dataclasses from [1.10](../beginner/10-classes-and-types.md), exceptions from [1.7](../beginner/07-errors-and-debugging.md), and environment variables from [1.13](../beginner/13-the-shell.md). **Time:** about 2 hours with the lab.

The code is in [`code/settings_and_logs.py`](../code/settings_and_logs.py).

## 1. What is a setting?

Spendlog runs on your laptop with a small test file, and on a server with the real one. The path is different, the code is the same. If the path is written in the code, you must change the code to move the program.

A **setting** is a value that may differ between two places where the same code runs: a path, a number of workers, an API key. A value that is the same everywhere, such as 100 cents in one unit, is not a setting. Leave it in the code.

There is a [well-known test](https://12factor.net/config): could you publish the code today, without giving away a password? If not, a setting is still in the code.

### Who wins?

Settings can come from several places. The usual order, from weakest to strongest:

1. the **default** in the code
2. a **file**, often named `.env`, with one `NAME=value` per line
3. an **environment variable**
4. an option on the **command line**

The closer a value is to this one run, the stronger it is. The author chose the default long ago. You typed the option a second ago.

Work one out. `workers` is 4 by default, 2 in the file, and 8 in the environment. We go down the list and let each source replace the one before: 4, then 2, then 8. The program uses **8**. If you delete the environment variable, it uses 2, not 4.

In Python this is one line, because in `{**a, **b}` the later dict wins:

```python
raw = {**file_values, **env}
```

### Everything is text

An environment variable is always text. So `SPENDLOG_WORKERS=8` arrives as `"8"`, and you must convert it. For numbers, `int` does the work and complains about nonsense. For true and false there is a trap:

```python
debug = bool(os.environ["SPENDLOG_DEBUG"])     # wrong
```

Someone writes `SPENDLOG_DEBUG=false`. Python then asks whether the text `"false"` is empty. It has five characters, so it is not empty, and `bool("false")` is `True`. The only text that gives `False` is `""`. So we list the words that we accept, and refuse all others:

```python
def parse_bool(text: str) -> bool:
    word = text.strip().lower()
    if word in ("true", "1", "yes", "on"):
        return True
    if word in ("false", "0", "no", "off"):
        return False
    raise ValueError("must be true or false")
```

## 2. Check at the start, and check everything

Many programs read each setting where they need it, with `os.environ.get("SPENDLOG_WORKERS")` deep in some function. Then a typing mistake shows up only when that function runs, perhaps at three in the morning.

It is better to read all settings once, when the program starts, into one object that cannot change:

```python
@dataclass(frozen=True)
class Settings:
    data_file: Path
    api_key: str = field(repr=False)
    workers: int = 4
    debug: bool = False
    log_level: str = "INFO"
```

The first two fields have no default. There is no sensible guess for them, so the program must not guess. The class method `from_env` fills the object. This is its core, shown for two of the five fields:

```python
@classmethod
def from_env(cls, env, file_values=None):
    raw = {**(file_values or {}), **env}
    problems: list[str] = []

    api_key = raw.get(PREFIX + "API_KEY", "")
    if len(api_key) < 16:
        problems.append(f"{PREFIX}API_KEY must have at least 16 characters")

    workers = cls.workers
    try:
        workers = int(raw.get(PREFIX + "WORKERS", workers))
        if workers < 1:
            problems.append(f"{PREFIX}WORKERS must be 1 or more")
    except ValueError:
        problems.append(f"{PREFIX}WORKERS must be a whole number")

    ...
    if problems:
        raise SettingsError("; ".join(problems))
```

Four decisions are hidden here:

- **`env` is passed in.** The program calls `Settings.from_env(os.environ)`. A test passes a small dict and needs no tricks.
- **All problems are collected.** If three settings are wrong, you hear about three, and do not start the program three times.
- **The message names the setting and never shows its value.** The value may be a secret.
- **Every name starts with `SPENDLOG_`.** Names such as `DEBUG` are popular, and another program may already use them.

One case deserves thought. `SPENDLOG_WORKERS=` sets the variable to empty text. That is not the same as leaving it out. Our code finds `""`, `int("")` fails, and the program stops. This is on purpose: somebody meant to write something there.

## 3. The library version

At work you would use `pydantic-settings`. You list the fields, and it does the reading, converting and collecting:

```python
class LibrarySettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix=PREFIX, env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    data_file: Path
    api_key: SecretStr = Field(min_length=16)
    workers: int = Field(default=4, ge=1)
    debug: bool = False
    log_level: str = "INFO"
```

`LibrarySettings()` reads the environment and the file. The order is ours: [environment before file before default](https://pydantic.dev/docs/validation/latest/concepts/pydantic_settings/). It also understands `false` correctly.

Three things to know:

- **`hide_input_in_errors=True` matters.** By default, a pydantic error message shows the input that it was given. If `data_file` is missing, that input is the collection of all settings it did find, and your API key is among them, in plain text. The message then goes to the log.
- **A misspelled variable is ignored.** If you set `SPENDLOG_WORKER=8`, without the S, no field has that name. The program starts with 4 and says nothing. Our own version does the same. So log the settings that are *not* secret at the start, and you can see what the program really uses.
- **`env_file=".env"` means the folder you are in**, not the folder of the script. From another folder, the file is not found, and there is no error.

When is the hand-made version enough? With three or four settings and no other use for pydantic, it saves you a dependency. With more settings, or in a web service that uses pydantic anyway ([lesson 1.30](30-fastapi-and-validation.md)), take the library.

## 4. Secrets

A **secret** is a setting that gives power to whoever reads it: a password, an API key, a private key. It needs more care than a path.

**Not in the code, not in git.** History keeps every committed file ([lesson 1.14](../beginner/14-what-a-commit-stores.md)). Put `.env` in `.gitignore` before you create it. Commit a file named `.env.example` instead, with all the names and no real values, so that a new colleague knows what to fill in.

**If a secret was pushed, cancel it first.** Make a new key and switch the old one off. Only then think about the history. You can rewrite your own repository, but [copies in clones and forks stay](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository). A cancelled key is harmless wherever it is.

**Not on the command line.** An option such as `--api-key abc` is saved in the history of your shell, and other users of the machine can often see it in the list of running programs. That is why the command line, the strongest source in section 1, is the wrong one for secrets.

**Environment variables are better, not perfect.** Every program that yours starts receives a copy of them. Servers often use a *secret manager*, a service that hands out keys and records who asked. See lesson 9.15 (Secrets and keys).

### Secrets leak through printing

Most leaks into logs are accidents. Somebody writes `logger.info("settings: %s", settings)`. A normal dataclass prints all its fields, so the key is now in the log, and in every place that logs are copied to.

`field(repr=False)` removes the key from the printed form. `SecretStr` prints stars, and you must call `get_secret_value()` to see the text. Both protect you from an accident. Neither one hides the value from code that asks. `dataclasses.asdict(settings)` still contains the key, and so does `vars(settings)`.

## 5. Why `print` is not a log

`print` is right for the *result* of a program. The totals that Spendlog reports are its product, and they belong on standard output. A **log** is something else: notes about the work, for whoever has to look after the program.

Keep the two apart. By default, `logging` writes to standard error. So `uv run spendlog.py spending.csv > totals.txt` puts the report in the file, and the notes stay on the screen.

A log message also has a **level**, which is a number behind a name:

| Level | Number | Use it when |
|---|---|---|
| `DEBUG` | 10 | the detail helps only while you search for a fault |
| `INFO` | 20 | something normal happened that you may want to know later |
| `WARNING` | 30 | something was odd, and the program carried on |
| `ERROR` | 40 | one piece of work failed |
| `CRITICAL` | 50 | the program cannot go on |

A useful question for `ERROR`: should a person look at this? If the honest answer is "no, that happens all the time", it is not an error. A user who types `1,50` has made a mistake, but your program worked. That is `INFO` or `WARNING`.

In each module you write two lines, and then use them everywhere:

```python
import logging

logger = logging.getLogger(__name__)

logger.info("read %d entries from %s", count, path)
```

Note the commas. We do not build the text with an f-string. We hand over the pieces, and `logging` joins them only if somebody wants the message. It also means that all these messages share the pattern `read %d entries from %s`, which tools can use to group them.

## 6. Follow one message

This section explains most logging puzzles. There are two kinds of object:

- A **logger** takes messages in. It has a name.
- A **handler** sends messages out, for example to standard error. It uses a **formatter** to make the text.

Logger names form a tree, cut at the dots. In the package `spendlog`, the module `core.py` has `__name__` equal to `spendlog.core`. Its parent is `spendlog`, and above that is the **root** logger, which has no name.

Here is an example setup:

| Logger | Level | Handlers |
|---|---|---|
| root | WARNING | one, to standard error, with no level of its own |
| `spendlog` | INFO | none |
| `spendlog.core` | not set | none |

Now `spendlog.core` receives an `INFO` message. What happens?

1. **Is it important enough?** `spendlog.core` has no level, so Python walks up until it finds one: `spendlog`, INFO. 20 is not below 20, so the message passes. Python creates a **record**, an object with the text, the time, the level and the name.
2. **Who sends it out?** The record goes to the handlers of `spendlog.core`: none. Then to those of its parent `spendlog`: none. Then to those of the root: one.
3. **Does the handler want it?** The handler has no level, so it takes everything. The message is written.

But the root has the level WARNING, and this was only INFO! The root's level was never asked. On the way up, a record visits the *handlers* of the parents, and [their levels do not count](https://docs.python.org/3/library/logging.html). A logger's level is a door for messages that come in at that logger, or at a child without a level of its own. It is not a door for records that pass by.

Now send a `DEBUG` message to the same logger. Step 1 finds INFO again. 10 is below 20, so it stops there. No record is made.

### Two handlers, double lines

Suppose you attach a handler to `spendlog`, and the root has one too. In step 2 the record now meets two handlers, so every line appears twice. The repair is a rule:

> Only the program's entry point attaches handlers, and it attaches them to the root. All other modules only call `getLogger(__name__)`.

The second common cause is calling the setup function twice. Our `set_up_logging` uses `logging.basicConfig(..., force=True)`, which removes the old handlers of the root first. Without `force`, a second call to `basicConfig` does nothing at all. You change the level, and nothing changes.

And if nobody sets up anything? Python still shows warnings and errors on standard error, as bare text, and drops the rest.

## 7. Logs for a machine to read

On your laptop you read logs with your eyes. On a server there may be millions of lines, and you search them: every failure in one import, or every line about one request. With free text you must guess how each author worded it. So we write each record as one JSON object on one line. This is called **JSON lines**, or structured logging.

```python
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        for name, value in vars(record).items():
            if name not in STANDARD_FIELDS:
                entry[name] = value
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)
```

The time is in UTC, so that two servers in different countries agree. The loop picks up your own fields. You pass them with `extra`, and `logging` stores each one on the record:

```python
logger.info("import finished", extra={"entries": 8})
```

Do not name such a field `message`, `name` or `args`. The record already uses these names, and Python raises a `KeyError`.

`default=str` is a safety net. If someone logs a path or a date, it becomes text. A log call should not be the thing that breaks the program.

JSON has one more advantage. Suppose a user saves this note: `lunch`, a line break, then `ERROR the disk is full`. In a plain text log, the second half stands on its own line and looks like a real error. A stranger can write into your log. In JSON the line break becomes the two characters `\n` inside the text, and one record stays one line.

### One id for one request

A web service works on many requests at the same time, and their lines are mixed. "Line refused" is of little use if you cannot tell whose line it was. So each request gets a **request id**, and every record carries it.

You could pass the id to every function. A `ContextVar` is easier. It looks like a global variable, but each thread sees its own value, and so does each async task ([lesson 1.33](33-async-and-streaming.md)). A small filter copies it onto each record:

```python
request_id: ContextVar[str] = ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True
```

A filter can drop a record by returning `False`. Ours always returns `True` and only adds a field. We attach it to the **handler**, not to a logger. The reason is in section 6: a record from a child passes by the parent logger and visits only its handlers. A filter on the root *logger* would miss nearly everything.

### What never goes into a log

Logs are copied, kept for months and read by many people. So leave out passwords, keys, tokens and the whole `Authorization` header, complete request bodies, and personal data. In Spendlog the note is personal: `"pharmacy"` tells a story. Log the line number, not the line.

Error messages can carry such data too. Our `BadLine` contains the wrong text from the user's file. A filter that hides words like `password` is a useful second net. It finds only the names that you thought of.

## 8. Where it breaks

**The same error, five times.** A function catches an error, logs it and raises it again. The next one does the same. One failure now looks like five. Either handle an error *or* pass it on. Log it once, where you handle it.

**The error without its reason.** `logger.error("import failed")` hides the traceback. Inside an `except` block, use `logger.exception("import failed")`. It logs at level ERROR and adds the traceback. For other levels, add `exc_info=True`, as the lab does for a refused line.

**Too much.** Take a service with 200 requests a second, 3 lines per request and 400 bytes per line:

$$
200 \times 3 \times 400 = 240{,}000 \text{ bytes per second}, \qquad 240{,}000 \times 86{,}400 \approx 20.7 \text{ GB per day}
$$

You pay to store that, and you search through it. Log what you would want to know at three in the morning.

**A library that sets up logging.** If your package calls `basicConfig` when it is imported, it decides for every program that uses it. A library creates loggers and nothing more.

## 9. The lab: which import failed?

The script starts two imports at the same time in two threads. One of the files has a wrong amount. Both write to the same log.

> Run it yourself: `cd code && uv run --with pydantic-settings python settings_and_logs.py`

Look at these places, in this order:

1. **The printed settings.** Check that `workers` came from the environment, and that the key is not there.
2. **The refused settings.** Count the problems named in one message. Compare with the dict in `main`.
3. **The number of lines with two handlers.** If it is more than 1, one message was sent out twice. Explain it with the three steps of section 6.
4. **The note from a user.** Is it one line or two?
5. **The two imports.** Find the refused line. Which file was it, and which line? Now cover the `request_id` field and try again. If you can still tell, the two threads happened not to mix this time. Run it again, or give each import more amounts.

Then break things. Move `addFilter` from the handler to `logging.getLogger()`, and look at `request_id` again. If it shows only `-`, the filter was never asked, because the messages came from a child logger.

## Exercises

**1. Predict.** `log_level` is `INFO` by default. The file says `DEBUG`. The environment has no such variable. Which level is used? What if the environment has `SPENDLOG_LOG_LEVEL=` with nothing after the sign?

<details>
<summary>Answer</summary>

First `DEBUG`, because the file beats the default. In the second case the environment wins with empty text. That is not one of the five levels, so `from_env` refuses it. An empty value is a value.
</details>

**2. Change it.** Add a setting `currency_label`, which is text with the default `""` and at most 3 characters.

<details>
<summary>Answer</summary>

Add the field `currency_label: str = ""` at the end of the dataclass. In `from_env`:

```python
label = raw.get(PREFIX + "CURRENCY_LABEL", cls.currency_label)
if len(label) > 3:
    problems.append(f"{PREFIX}CURRENCY_LABEL must have at most 3 characters")
```

Then pass `label` as the last argument of `cls(...)`. Here empty text is a good value, so there is no check for it.
</details>

**3. Repair it.** Every line of this program appears twice. Why? Change it.

```python
# core.py
logger = logging.getLogger("spendlog.core")
logger.addHandler(logging.StreamHandler())

# cli.py
logging.basicConfig(level="INFO")
```

<details>
<summary>Answer</summary>

A record from `spendlog.core` meets its own handler, travels up, and meets the root's handler from `basicConfig`. Delete the `addHandler` line. Setting `logger.propagate = False` would also stop the double lines, but then the entry point no longer controls where these messages go.
</details>

**4. Work it out.** The root has the level ERROR and one handler with the level WARNING. `spendlog` has the level DEBUG. `spendlog.core` has none. Which of these are written: DEBUG, INFO, WARNING from `spendlog.core`, and WARNING from a logger named `other`?

<details>
<summary>Answer</summary>

For `spendlog.core`, the level found on the way up is DEBUG, so all three become records. The handler accepts 30 and above, so only WARNING is written. The root's own level is not asked.

For `other`, the first level on the way up is the root's: ERROR. 30 is below 40, so no record is made. Two warnings, two different fates.
</details>

**5. Write and decide.** Write `unknown_names(env, known)`, which returns all names that start with `SPENDLOG_` and are not known. Use it to catch `SPENDLOG_WORKER`. Should the program stop, or only warn?

<details>
<summary>Answer</summary>

```python
def unknown_names(env: Mapping[str, str], known: set[str]) -> list[str]:
    return sorted(name for name in env if name.startswith(PREFIX) and name not in known)
```

A warning is the safer choice. During an update, the environment may already hold a setting that only the new version knows, and stopping the old version would cause a failure without need. For a tool that only you use, stopping is fine. Log the name, not the value.
</details>

## Check yourself

<details>
<summary>Why check all settings at the start?</summary>

A wrong setting then stops the program while somebody is watching, and not hours later in the middle of the work.
</details>

<details>
<summary>What does a logger's level not do?</summary>

It does not stop records that come up from a child logger. Only the handler's own level and filters can do that.
</details>

<details>
<summary>A key was pushed to GitHub. What is the first step?</summary>

Cancel it and make a new one. Cleaning the history comes later, and it does not reach copies that others have.
</details>

## Summary

- Default, file, environment, command line: the source closest to this run wins.
- Read all settings once at the start, collect all problems, and never show values.
- Secrets stay out of code, git, the command line, printed objects and error messages.
- A message passes the level of its logger, and then visits all handlers up to the root. Attach handlers only there.
- JSON lines with a request id let you find one story among many.

**Next: [1.24 Project 3: Spendlog, the Package](24-project-spendlog-package.md).** You put these lessons together: the script becomes a package with tests, types, settings, logs and checks that run by themselves.

## Further reading

- [Logging HOWTO](https://docs.python.org/3/howto/logging.html): the official guide, with a drawing of the path of a message.
- [The twelve-factor app: logs](https://12factor.net/logs): why a service should write to its output and leave storage to others.
- [structlog](https://www.structlog.org/en/stable/): a library for structured logs, for when the formatter above becomes too small.
