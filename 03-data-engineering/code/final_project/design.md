# Design: one business, two speeds

Fill in parts 1 to 11, and the "before" lines of part 12, before the first run. One or two pages are enough. Write numbers, and mark a guess as a guess. The form is the one of lesson 3.35.

Written on (date), before the first run:

## 1. The request, and what I would ask back
The request: "The owner wants last month by city. Dispatch wants to see this afternoon, now."

- Three questions I would ask, to whom, and the answer I assume until I hear one:
- Out of scope:

## 2. The decision behind each number
| | Owner's report | Dispatch board |
|---|---|---|
| Who decides | | |
| What they do with it (an action, not "watch") | | |
| How old may it be, and what breaks after that | | |
| How wrong may it be | | |
| What they do today without it | | |

## 3. Grain, keys and history
| Table | One row is | Key | Is an old value replaced or kept? |
|---|---|---|---|
| `fct_orders` | | | |
| `fct_scans` | | | |
| `dim_customer` | | | |
| `order_rows.json` | | | |

## 4. Source to target
Only the columns with a rule in them (city, value, hour of a scan): from where, by which rule.

## 5. Options
Each option must win somewhere. If you find no such case, say why it is in the table.

| Option | Age of the number | What must run all day | Cost a month (guess) | Wins when |
|---|---|---|---|---|
| Nightly only | | | | |
| Nightly, and a count every ten minutes | | | | |
| Nightly, and a stream | | | | |
| One bought tool | | | | |

- My choice:
- What would change my mind (a number, not a feeling):

## 6. Promises
Measured where the reader is, not at the job.

- By when, on how many of 100 days:
- How complete:
- How right, and compared with what:
- What the reader sees when a promise is broken:

## 7. Late, repeated, corrected and deleted rows
- A scan that arrives a day late:
- A scan that is sent twice:
- An order that is changed or deleted in the source:

## 8. Checks, and who is told
At most five alarms. They become `checks.py`.

| Rule | Which fault would it see? | Who is told, and what do they do first? |
|---|---|---|
| | | |

- A fault that none of my rules would see:

## 9. First load and private fields
- How far back do we load, and from what:
- Private fields, why we need them, and how long they stay:

## 10. Switch-off
- What tells us to stop the board:
- What must be removed, and who has to be asked:

## 11. The door that does not open again
- The choice in this design that is hardest to undo, and why I am sure enough:

## 12. Five objections
Two or three sentences for each answer. Fill in "before" now. Fill in "after" at the end, with a number from your own run or cost sheet, and leave "before" as it was.

**1. "Drop the stream and count every ten minutes."**
- Before:
- After:

**2. "One Postgres can do all of this."**
- Before:
- After:

**3. "Buy a finished tool."**
- Before:
- After:

**4. "Next year we have 50 times as many parcels. What breaks first?"**
- Before:
- After:

**5. "The courier changes the format on Monday. What happens on Tuesday?"**
- Before:
- After:

## 13. What changed
- The answer that changed most, and the number that changed it:
- What I would design differently now:
