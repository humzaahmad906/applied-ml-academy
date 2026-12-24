# Spendlog

Adds up spending per category from a text file. This is project 1.24 of the course. Its tests were run on Python 3.12. The workflow for GitHub has not been run yet.

```bash
uv sync --locked                                 # install (run `uv lock` first if there is no uv.lock)
uv run spendlog spending.csv                     # totals per category
uv run spendlog spending.csv --month 2026-03     # one month
uv run pytest                                    # tests
```

One purchase per line: `date,category,amount,note`. The note may be left out.

| Setting | Meaning | Default |
|---|---|---|
| `SPENDLOG_LIMITS` | monthly limits, such as `food=40.00,fun=20.00` | none |
| `SPENDLOG_LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` | `WARNING` |

The program does not read `.env` by itself. Use `uv run --env-file .env spendlog spending.csv`.

The exit code is 0 when it worked, 1 when the file or a setting is bad, and 2 when the command was typed wrongly.
Going over a limit is not a failure, so the exit code stays 0.
