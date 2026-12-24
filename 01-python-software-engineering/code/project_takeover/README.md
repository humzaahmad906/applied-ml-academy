# Take over Spendlog

The practice folders and the checks for [lesson 1.40](../../advanced/40-final-project-take-over-spendlog.md). All commands run from the course folder, and none needs an extra package.

| File | What it does |
|---|---|
| `make_takeover.py year FOLDER` | builds `spendlog.db` (365,000 purchases), `people.csv` and `service.env` |
| `make_takeover.py incident FOLDER` | builds the bad day of part D: `ledger.db`, `service.log`, `changes.txt`, `messages.txt` |
| `old_client.py ADDRESS` | the old app of 60 people. Do not change it |
| `check.py PART ...` | the checks. `check.py --help` names the parts, and the top of the file shows each command |
| `review/monthly-mail.patch` | a colleague's change, for part E |

The keys follow a pattern, so that you can test as any person: `practice-p017` belongs to `p017`, and the old app has `practice-shared`. In a real service such keys would be a hole.

`make_incident` in `make_takeover.py` contains the answer to part D. Read it afterwards.

All parts were tried on Python 3.12 and 3.13, on macOS, with a solution of our own that is not in this folder. Windows has not been tried.
