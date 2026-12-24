# Spendlog

Adds up spending per category, as a command and as a web service. This is project 1.34 of the course.
Its tests and a server with two workers were tried on Python 3.13. The workflow for GitHub has not been run yet.

```bash
uv sync --locked                          # install (run `uv lock` first if there is no uv.lock)
uv run pytest                             # tests
uv run spendlog spending.csv              # the command, unchanged since 1.24
```

## Start the service

Make a key. The first word is the key, for the client. The second is its hash, for the server:

```bash
uv run python -c "import hashlib, secrets; k = secrets.token_urlsafe(32); print(k, hashlib.sha256(k.encode()).hexdigest())"
```

Copy `.env.example` to `.env`, put the hash in it, and create the folder `data`. Then:

```bash
uv run --env-file .env uvicorn --factory spendlog.service:app_from_env --workers 1 --no-access-log
```

With the file, run **one** process only. The lock and the remembered request keys live in its memory. After a restart the keys are forgotten, so a request that is repeated across a restart is stored twice.

## Use a database

Stop the service. Then move the entries into a new SQLite file:

```bash
uv run python -m spendlog.db_store data/spending.csv data/spendlog.db
```

It prints rows and cents of both sides. If they differ, it saves nothing and ends with 1. Set `SPENDLOG_STORE=sqlite` and `SPENDLOG_DATA_FILE=data/spendlog.db` in `.env` and start again. Now `--workers 2` is allowed, and the request keys survive a restart. The keys are never deleted. To go back, save `GET /export` as the new CSV file.

## Routes

| Route | What it does |
|---|---|
| `GET /health` | says that the process answers, nothing more |
| `GET /entries` | entries; `category`, `month`, `after`, `limit` |
| `POST /entries` | adds one entry; needs `X-API-Key`, accepts `Idempotency-Key` |
| `GET /totals` | totals; `month` also compares with the limits |
| `GET /export` | all entries as CSV |

The reading routes need no key. Do not make this service reachable from outside your machine as it is.
